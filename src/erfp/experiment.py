"""A/B test design: population baselines, sample sizes, durations, the test plan,
power and peeking simulations, and experiment analysis (plain and risk-adjusted)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Population statistics
# ---------------------------------------------------------------------------

def population_stats(df, predictions, seasonal, test_cfg, exp_cfg) -> dict:
    """Return weekly volume, baseline rate, mean booking value and the p_seasonal risk score for the
    test population (resort, baseline period). Weekly volume = population bookings / weeks."""
    cfg = load_config()
    hotel = exp_cfg["hotel"]
    sp = cfg["splits"]
    start = pd.Timestamp(sp["valid_end"]) + pd.Timedelta(days=1)
    end = pd.Timestamp(sp["test_end"])
    mask = ((df["hotel"].astype(str) == hotel)
            & (df["arrival_date"] > pd.Timestamp(sp["valid_end"]))
            & (df["arrival_date"] <= end))
    pop = df[mask].merge(predictions[["booking_id", "risk_band", "p_cal"]], on="booking_id", how="left")
    pop = pop.merge(seasonal[["booking_id", "p_seasonal"]], on="booking_id", how="left")
    weeks = (end - start).days / 7.0
    return {
        "hotel": hotel, "weeks": weeks, "n": int(len(pop)),
        "mean_value": float(pop["revenue"].mean()),
        "weekly_volume_all": len(pop) / weeks,
        "baseline_all": float(pop["is_canceled"].mean()),
        "frame": pop,
    }


# ---------------------------------------------------------------------------
# Sample sizes and duration
# ---------------------------------------------------------------------------

def sample_size_two_proportions(p1: float, rel_effect: float, alpha: float, power: float,
                                direction: str = "decrease") -> int:
    """Return n per arm for a two-sided two-proportion test (NormalIndPower, Cohen's h). The target
    rate is p1*(1+rel_effect) for an increase (e.g. a conversion lift) or p1*(1-rel_effect)."""
    p2 = p1 * (1 + rel_effect) if direction == "increase" else p1 * (1 - rel_effect)
    h = abs(proportion_effectsize(p1, p2))
    n = NormalIndPower().solve_power(effect_size=h, alpha=alpha, power=power,
                                     ratio=1.0, alternative="two-sided")
    return int(np.ceil(n))


def sample_size_noninferiority(p: float, margin: float, alpha: float, power: float) -> int:
    """Return n per arm for a one-sided non-inferiority test on a proportion (guardrails)."""
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    n = z ** 2 * (2 * p * (1 - p)) / (margin ** 2)
    return int(np.ceil(n))


def duration_weeks(n_per_arm: int, weekly_volume: float) -> float:
    """Return weeks needed to enrol 2 x n_per_arm units."""
    return float(2 * n_per_arm / weekly_volume) if weekly_volume > 0 else float("inf")


# ---------------------------------------------------------------------------
# Test plan
# ---------------------------------------------------------------------------

def test_plan(stats: dict, exp_cfg: dict, resale_share: float,
              channel_diff: float) -> pd.DataFrame:
    """One row per test x relative effect: unit, population, baseline, target rate, n per arm,
    weeks at 184 and 100 rooms, and money per week if the effect is real."""
    alpha, power = exp_cfg["alpha"], exp_cfg["power"]
    rooms, typical = 184, exp_cfg["typical_resort_rooms"]
    weeks, mean_value = stats["weeks"], stats["mean_value"]
    frame = stats["frame"]
    rows = []
    for name, t in exp_cfg["tests"].items():
        direction = t.get("direction", "decrease")
        for rel in t["relative_effects"]:
            if name == "direct_perk":
                baseline = t["baseline_conversion"]
                weekly_volume = t["visitors_per_week"]
                n = sample_size_two_proportions(baseline, rel, alpha, power, direction)
                extra_per_week = weekly_volume * baseline * rel
                money = extra_per_week * channel_diff
                pop_desc = "all website visitors"
            else:
                bands = t["population"]["risk_band"]
                sub = frame[frame["risk_band"].isin(bands)]
                baseline = float(sub["is_canceled"].mean())
                weekly_volume = len(sub) / weeks
                n = sample_size_two_proportions(baseline, rel, alpha, power, direction)
                money = weekly_volume * baseline * rel * (1 - resale_share) * mean_value
                pop_desc = f"risk band {'+'.join(bands)}"
            target = baseline * (1 + rel) if direction == "increase" else baseline * (1 - rel)
            # A power-targeted guardrail (non-inferiority) can be the binding constraint on duration.
            if "guardrail_baseline" in t and "guardrail_margin" in t:
                n_guard = sample_size_noninferiority(t["guardrail_baseline"], t["guardrail_margin"],
                                                     alpha, power)
            else:
                n_guard = None
            binding = "guardrail" if (n_guard is not None and n_guard > n) else "primary"
            n_binding = max(n, n_guard) if n_guard is not None else n
            rows.append({
                "test": name, "unit": t["unit"], "population": pop_desc,
                "primary": t["primary"], "guardrail": t["guardrail"],
                "direction": direction,
                "baseline": round(baseline, 4), "relative_effect": rel,
                "target_rate": round(target, 4),
                "n_per_arm": n,
                "n_guardrail": n_guard if n_guard is not None else np.nan,
                "binding": binding,
                "weeks_184": round(duration_weeks(n_binding, weekly_volume), 1),
                "weeks_100": round(duration_weeks(n_binding, weekly_volume * typical / rooms), 1),
                "money_per_week_eur": round(money, 0),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------

def _two_prop_pvalue(yc, yt) -> float:
    n0, n1 = len(yc), len(yt)
    p0, p1 = yc.mean(), yt.mean()
    pbar = (yc.sum() + yt.sum()) / (n0 + n1)
    se = np.sqrt(pbar * (1 - pbar) * (1 / n0 + 1 / n1))
    if se == 0:
        return 1.0
    z = (p1 - p0) / se
    return float(2 * (1 - norm.cdf(abs(z))))


def simulate_power(pool_p, n_per_arm: int, rel_effect: float, adjust: bool,
                   sims: int, seed: int) -> float:
    """Simulate trials drawing units from pool_p, applying the effect to the treated arm; test with a
    difference in proportions (adjust=False) or OLS with the risk score as a covariate (adjust=True)."""
    pool_p = np.asarray(pool_p, dtype=float)
    rng = np.random.default_rng(seed)
    alpha = load_config()["experiments"]["alpha"]
    rejects = 0
    for _ in range(sims):
        pc = rng.choice(pool_p, n_per_arm)
        pt = rng.choice(pool_p, n_per_arm) * (1 - rel_effect)
        yc = (rng.random(n_per_arm) < pc).astype(float)
        yt = (rng.random(n_per_arm) < pt).astype(float)
        if adjust:
            y = np.concatenate([yc, yt])
            T = np.concatenate([np.zeros(n_per_arm), np.ones(n_per_arm)])
            cov = np.concatenate([pc, pt / (1 - rel_effect)])   # the true underlying risk score
            X = sm.add_constant(np.column_stack([T, cov]))
            pval = sm.OLS(y, X).fit().pvalues[1]
        else:
            pval = _two_prop_pvalue(yc, yt)
        rejects += int(pval < alpha)
    return rejects / sims


def simulate_peeking(pool_p, n_per_arm: int, looks, sims: int, seed: int) -> pd.DataFrame:
    """A/A trials checked at equally spaced looks; return the share declaring significance at any look."""
    pool_p = np.asarray(pool_p, dtype=float)
    alpha = load_config()["experiments"]["alpha"]
    rows = []
    for n_looks in looks:
        rng = np.random.default_rng(seed + n_looks)
        fp = 0
        steps = np.linspace(n_per_arm / n_looks, n_per_arm, n_looks).astype(int)
        steps = np.clip(steps, 1, n_per_arm)
        for _ in range(sims):
            pc = rng.choice(pool_p, n_per_arm)
            pt = rng.choice(pool_p, n_per_arm)          # A/A: no effect
            yc = (rng.random(n_per_arm) < pc).astype(float)
            yt = (rng.random(n_per_arm) < pt).astype(float)
            flagged = any(_two_prop_pvalue(yc[:k], yt[:k]) < alpha for k in steps)
            fp += int(flagged)
        rows.append({"looks": n_looks, "false_positive_rate": fp / sims})
    return pd.DataFrame(rows)


def analyse_experiment(y, T, covariate=None) -> dict:
    """Return effect estimate, 95% CI and p-value: difference in proportions, or risk-adjusted (OLS)."""
    y = np.asarray(y, dtype=float)
    T = np.asarray(T, dtype=float)
    if covariate is None:
        yc, yt = y[T == 0], y[T == 1]
        eff = yt.mean() - yc.mean()
        se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
        p = _two_prop_pvalue(yc, yt)
        return {"effect": float(eff), "lo": float(eff - 1.96 * se),
                "hi": float(eff + 1.96 * se), "p_value": p, "adjusted": False}
    X = sm.add_constant(np.column_stack([T, np.asarray(covariate, dtype=float)]))
    res = sm.OLS(y, X).fit()
    ci = res.conf_int()[1]
    return {"effect": float(res.params[1]), "lo": float(ci[0]), "hi": float(ci[1]),
            "p_value": float(res.pvalues[1]), "adjusted": True}
