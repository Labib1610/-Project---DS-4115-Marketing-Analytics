"""Tests for the policy-tests stage (synthetic data / small samples; < 30s)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def cfg():
    from erfp.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def study_cfg(cfg):
    return cfg["causal"]["channel_study"]


# ---------------------------------------------------------------------------
# 1. causal_sample
# ---------------------------------------------------------------------------

def test_causal_sample_filters(study_cfg):
    from erfp.causal import causal_sample
    df = pd.DataFrame({
        "market_segment": ["Direct", "Online TA", "Groups", "Direct", "Online TA"],
        "deposit_type": ["No Deposit", "No Deposit", "No Deposit", "Non Refund", "No Deposit"],
        "is_canceled": [0, 1, 1, 1, 0],
        "is_duplicate_row": [0, 0, 0, 0, 1],      # last row is a duplicate
    })
    s = causal_sample(df, study_cfg)
    assert set(s["market_segment"]) <= {"Direct", "Online TA"}     # only treatment/control
    assert (s["deposit_type"] == "No Deposit").all()                # deposit filter
    assert len(s) == 2                                              # dup + Non-Refund + Groups dropped
    assert set(s["T"]) == {0, 1}


# ---------------------------------------------------------------------------
# 2. covariate_matrix excludes forbidden columns
# ---------------------------------------------------------------------------

def test_covariate_matrix_no_forbidden(cfg, study_cfg):
    from erfp.config import read_parquet, out_dir
    p = out_dir("processed") / "bookings_clean.parquet"
    if not p.exists():
        pytest.skip("bookings_clean.parquet missing")
    from erfp.causal import causal_sample, covariate_matrix
    s = causal_sample(read_parquet(p).sample(3000, random_state=0), study_cfg)
    X = covariate_matrix(s, study_cfg)
    forbidden = set(study_cfg["excluded_on_purpose"]) | set(cfg["columns"]["leakage"])
    for col in X.columns:
        for bad in forbidden:
            assert not (col == bad or col.startswith(bad + "_")), f"{col} derives from forbidden {bad}"


# ---------------------------------------------------------------------------
# 3 & 5. Synthetic confounded effect: matched ATT recovers -0.10; balance improves
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    N = 8000
    Z = rng.normal(0.0, 1.0, N)                                    # continuous confounder
    T = rng.binomial(1, 1 / (1 + np.exp(-1.5 * Z)))                # treatment depends on Z
    y = rng.binomial(1, np.clip(0.5 + 0.15 * Z - 0.10 * T, 0.02, 0.98))   # true effect -0.10
    X = pd.DataFrame({"Z": Z})
    return X, T, y


def test_matched_att_recovers_effect(synthetic):
    from erfp.causal import propensity_scores, match_nearest, att_matched
    X, T, y = synthetic
    raw = y[T == 1].mean() - y[T == 0].mean()
    ps = propensity_scores(X, T, {"C": 1.0, "max_iter": 1000})
    m = match_nearest(ps, T, 0.2)
    att = att_matched(y, m, 200, 0)["att"]
    assert raw > -0.07          # raw is biased upward by the confounder
    assert abs(att - (-0.10)) <= 0.03


def test_balance_improves(synthetic):
    from erfp.causal import propensity_scores, match_nearest, balance_table
    X, T, y = synthetic
    ps = propensity_scores(X, T, {"C": 1.0, "max_iter": 1000})
    m = match_nearest(ps, T, 0.2)
    bal = balance_table(X, T, m).set_index("covariate").loc["Z"]
    assert bal["abs_smd_after"] <= bal["abs_smd_before"]


# ---------------------------------------------------------------------------
# 4. match_nearest respects caliper and returns valid indices
# ---------------------------------------------------------------------------

def test_match_nearest_valid(synthetic):
    from erfp.causal import propensity_scores, match_nearest, _logit
    X, T, y = synthetic
    ps = propensity_scores(X, T, {"C": 1.0, "max_iter": 1000})
    caliper = 0.2 * _logit(ps).std()
    m = match_nearest(ps, T, 0.2)
    assert (m["distance"] <= caliper + 1e-9).all()
    assert T[m["treated_idx"].to_numpy()].min() == 1 and T[m["treated_idx"].to_numpy()].max() == 1
    assert (T[m["control_idx"].to_numpy()] == 0).all()


# ---------------------------------------------------------------------------
# 6. e_value
# ---------------------------------------------------------------------------

def test_e_value():
    from erfp.causal import e_value
    assert abs(e_value(0.63) - 2.55) <= 0.02
    assert e_value(1.0) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 7. channel_value hand calculation
# ---------------------------------------------------------------------------

def test_channel_value_hand():
    from erfp.causal import channel_value
    V = 100.0
    rates = {"control_rate": 0.30, "treated_rate": 0.15}
    comm = {"control": 0.18, "treated": 0.0}
    cv = channel_value(rates, V, comm, 0.30)
    control = (1 - 0.30) * 100 * 0.82 + 0.30 * 0.30 * 100 * 0.82
    treated = (1 - 0.15) * 100 * 1.0 + 0.15 * 0.30 * 100 * 1.0
    assert cv["control_net"] == pytest.approx(control)
    assert cv["treated_net"] == pytest.approx(treated)
    assert cv["diff_eur"] == pytest.approx(treated - control)


# ---------------------------------------------------------------------------
# 8 & 9. Sample size and duration
# ---------------------------------------------------------------------------

def test_sample_size_two_proportions():
    from erfp.experiment import sample_size_two_proportions
    n = sample_size_two_proportions(0.692, 0.10, 0.05, 0.8)
    assert abs(n - 738) <= 5


def test_duration_weeks():
    from erfp.experiment import duration_weeks
    assert abs(duration_weeks(738, 122) - 12.1) <= 0.1


def test_direction_increase_targets(cfg):
    """direct_perk (increase) targets baseline*(1+effect) = 0.022/0.024/0.026; others decrease."""
    from erfp.config import read_parquet, out_dir
    from erfp.experiment import population_stats, test_plan
    paths = [out_dir("processed") / f for f in
             ("bookings_clean.parquet", "predictions.parquet", "predictions_seasonal.parquet")]
    if not all(p.exists() for p in paths):
        pytest.skip("inputs missing")
    df, pred, seas = (read_parquet(p) for p in paths)
    stats = population_stats(df, pred, seas, cfg["splits"], cfg["experiments"])
    plan = test_plan(stats, cfg["experiments"], cfg["causal"]["value"]["resale_share"], 10.0)
    dp = plan[plan["test"] == "direct_perk"].sort_values("relative_effect")
    assert (dp["direction"] == "increase").all()
    assert list(dp["target_rate"]) == [0.022, 0.024, 0.026]
    assert (plan[plan["test"] == "reconfirmation"]["direction"] == "decrease").all()
    # advance_request at 20% is guardrail-bound (653 per arm), ~12 weeks at 184 rooms
    av = plan[(plan["test"] == "advance_request") & (plan["relative_effect"] == 0.20)].iloc[0]
    assert av["binding"] == "guardrail"
    assert abs(av["n_guardrail"] - 653) <= 5
    assert abs(av["weeks_184"] - 12) <= 1.5


# ---------------------------------------------------------------------------
# 10 & 11. Power and peeking simulations
# ---------------------------------------------------------------------------

def test_simulate_power_no_effect_is_alpha():
    from erfp.experiment import simulate_power
    pool = np.full(5000, 0.3)
    rate = simulate_power(pool, 800, 0.0, False, 1000, 0)
    assert abs(rate - 0.05) <= 0.03


def test_simulate_peeking_increases():
    from erfp.experiment import simulate_peeking
    pool = np.full(5000, 0.3)
    pk = simulate_peeking(pool, 1500, [1, 10], 400, 0).set_index("looks")
    assert pk.loc[10, "false_positive_rate"] > pk.loc[1, "false_positive_rate"]


# ---------------------------------------------------------------------------
# 12. Pool shift (reuse forecast.recalibrate)
# ---------------------------------------------------------------------------

def test_pool_shift_matches_baseline():
    from erfp.forecast import recalibrate
    rng = np.random.default_rng(0)
    pool_raw = rng.uniform(0.3, 0.8, 2000)
    baseline = 0.69
    pool = recalibrate(pool_raw, pd.Series(np.zeros(len(pool_raw))),
                       pd.Series({0.0: baseline}), 1.0)
    assert abs(pool.mean() - baseline) <= 1e-6


# ---------------------------------------------------------------------------
# 13. Adjusted CI is no wider when the covariate predicts y
# ---------------------------------------------------------------------------

def test_adjusted_ci_not_wider():
    from erfp.experiment import analyse_experiment
    rng = np.random.default_rng(0)
    n = 2000
    T = np.r_[np.zeros(n), np.ones(n)]
    cov = rng.uniform(0, 1, 2 * n)
    y = (rng.random(2 * n) < np.clip(0.2 + 0.6 * cov - 0.05 * T, 0, 1)).astype(float)
    plain = analyse_experiment(y, T)
    adj = analyse_experiment(y, T, cov)
    assert (adj["hi"] - adj["lo"]) <= (plain["hi"] - plain["lo"]) + 1e-9


# ---------------------------------------------------------------------------
# 14. --quick pilot writes only _quick files (DoWhy stubbed to stay fast)
# ---------------------------------------------------------------------------

def test_quick_writes_only_quick_files(cfg, monkeypatch):
    from erfp.config import out_dir
    import erfp.causal as C
    from erfp import pipeline
    for p in [out_dir("processed") / f for f in
              ("bookings_clean.parquet", "predictions.parquet", "predictions_seasonal.parquet")]:
        if not p.exists():
            pytest.skip("inputs missing — run prepare/model/forecast first")
    monkeypatch.setattr(C, "dowhy_refute",
                        lambda *a, **k: pd.DataFrame([{"refuter": "estimate",
                                                       "new_effect": -0.09, "p_value": np.nan}]))
    tables = out_dir("tables")
    full = tables / "pol_channel_sample.csv"
    before = full.read_bytes() if full.exists() else None
    pipeline.run_policy(figures=False, quick=True)
    assert (tables / "pol_channel_sample_quick.csv").exists()
    after = full.read_bytes() if full.exists() else None
    assert before == after        # the non-quick full-run file is untouched
