"""Observational causal effects: propensity scores, matching, IPW, AIPW, balance,
E-value sensitivity, DoWhy refutation, and the money value of the channel effect."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Sample and design matrix
# ---------------------------------------------------------------------------

def causal_sample(df: pd.DataFrame, study_cfg: dict) -> pd.DataFrame:
    """Return the analysis sample: de-duplicated, deposit-filtered, treatment vs control only, with T and y."""
    cfg = load_config()
    out = df
    if cfg["causal"]["sample"]["exclude_duplicates"]:
        out = out[out["is_duplicate_row"] == 0]
    if "deposit_types" in study_cfg:
        out = out[out["deposit_type"].astype(str).isin(study_cfg["deposit_types"])]
    tcol = study_cfg["treatment"]["column"]
    tval, cval = study_cfg["treatment"]["value"], study_cfg["control"]["value"]
    out = out[out[tcol].astype(str).isin([tval, cval])].copy()
    out["T"] = (out[tcol].astype(str) == tval).astype(int)
    out["y"] = out[study_cfg["outcome"]].astype(int)
    return out.reset_index(drop=True)


def covariate_matrix(sample: pd.DataFrame, study_cfg: dict) -> pd.DataFrame:
    """Return the design matrix: log-transformed numerics plus one-hot categoricals (drop_first)."""
    cfg = load_config()
    forbidden = set(study_cfg.get("excluded_on_purpose", [])) | set(cfg["columns"]["leakage"])
    log_cols = set(study_cfg.get("log_transform", []))

    parts = []
    for c in study_cfg["covariates_numeric"]:
        if c in forbidden:
            continue
        col = np.log1p(sample[c].astype(float)) if c in log_cols else sample[c].astype(float)
        parts.append(col.rename(f"log_{c}" if c in log_cols else c))
    num = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=sample.index)

    cat_cols = [c for c in study_cfg["covariates_categorical"] if c not in forbidden]
    cats = sample[cat_cols].astype(str)
    dummies = pd.get_dummies(cats, drop_first=True, dtype=float)
    X = pd.concat([num, dummies], axis=1)
    X.attrs["forbidden"] = forbidden
    return X


# ---------------------------------------------------------------------------
# Propensity and matching
# ---------------------------------------------------------------------------

def propensity_scores(X: pd.DataFrame, T, cfg: dict) -> np.ndarray:
    """Return P(T=1 | X) from a standardised logistic regression."""
    Xs = StandardScaler().fit_transform(X.to_numpy(dtype=float))
    lr = LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"])
    lr.fit(Xs, np.asarray(T))
    return lr.predict_proba(Xs)[:, 1]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def match_nearest(ps: np.ndarray, T, caliper_sd: float) -> pd.DataFrame:
    """1:1 nearest-neighbour matching on logit(ps) with replacement, within the caliper.

    Returns treated index, matched control index and the logit distance; unmatched treated
    units (nearest control outside the caliper) are dropped and logged.
    """
    T = np.asarray(T)
    lg = _logit(ps)
    caliper = caliper_sd * lg.std()
    treated_idx = np.where(T == 1)[0]
    control_idx = np.where(T == 0)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(lg[control_idx].reshape(-1, 1))
    dist, nbr = nn.kneighbors(lg[treated_idx].reshape(-1, 1))
    dist, nbr = dist.ravel(), nbr.ravel()
    keep = dist <= caliper
    matched = pd.DataFrame({
        "treated_idx": treated_idx[keep],
        "control_idx": control_idx[nbr[keep]],
        "distance": dist[keep],
    })
    _log.info("match_nearest: %d of %d treated matched (caliper=%.3f)",
              len(matched), len(treated_idx), caliper)
    return matched


def balance_table(X: pd.DataFrame, T, matched: pd.DataFrame) -> pd.DataFrame:
    """Return the standardised mean difference per covariate before and after matching."""
    T = np.asarray(T)
    Xv = X.to_numpy(dtype=float)
    t_all, c_all = Xv[T == 1], Xv[T == 0]
    pooled = np.sqrt((t_all.var(axis=0) + c_all.var(axis=0)) / 2) + 1e-12
    smd_before = (t_all.mean(axis=0) - c_all.mean(axis=0)) / pooled
    t_m = Xv[matched["treated_idx"].to_numpy()]
    c_m = Xv[matched["control_idx"].to_numpy()]
    smd_after = (t_m.mean(axis=0) - c_m.mean(axis=0)) / pooled
    return pd.DataFrame({
        "covariate": X.columns,
        "smd_before": smd_before, "smd_after": smd_after,
        "abs_smd_before": np.abs(smd_before), "abs_smd_after": np.abs(smd_after),
    }).sort_values("abs_smd_before", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Effect estimators
# ---------------------------------------------------------------------------

def att_matched(y, matched: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Return ATT (treated minus matched control rate), bootstrap 95% CI over pairs, and arm rates."""
    y = np.asarray(y, dtype=float)
    yt = y[matched["treated_idx"].to_numpy()]
    yc = y[matched["control_idx"].to_numpy()]
    diff = yt - yc
    att = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return {"att": att, "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)),
            "treated_rate": float(yt.mean()), "control_rate": float(yc.mean()), "n": n}


def att_ipw(y, T, ps, trim) -> dict:
    """Return the ATT with odds weights ps/(1-ps) for controls (treated weight 1), plus a bootstrap CI."""
    y = np.asarray(y, dtype=float)
    T = np.asarray(T)
    ps = np.clip(np.asarray(ps, dtype=float), trim[0], trim[1])

    def est(idx):
        yt = y[idx][T[idx] == 1]
        yc = y[idx][T[idx] == 0]
        w = ps[idx][T[idx] == 0] / (1 - ps[idx][T[idx] == 0])
        return yt.mean() - np.average(yc, weights=w)

    att = float(est(np.arange(len(y))))
    rng = np.random.default_rng(load_config()["project"]["seed"])
    boot = np.array([est(rng.integers(0, len(y), len(y))) for _ in range(200)])
    return {"att": att, "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


def ate_aipw(X: pd.DataFrame, y, T, ps, trim) -> dict:
    """Return the doubly robust ATE (logistic outcome model per arm) plus a bootstrap CI."""
    Xv = X.to_numpy(dtype=float)
    y = np.asarray(y, dtype=float)
    T = np.asarray(T)
    ps = np.clip(np.asarray(ps, dtype=float), trim[0], trim[1])

    def est(idx):
        Xi, yi, Ti, pi = Xv[idx], y[idx], T[idx], ps[idx]
        sc = StandardScaler().fit(Xi)
        Xi_s = sc.transform(Xi)
        mu = {}
        for arm in (0, 1):
            m = Ti == arm
            if yi[m].sum() in (0, m.sum()):      # degenerate outcome in an arm
                mu[arm] = np.full(len(yi), yi[m].mean())
            else:
                lr = LogisticRegression(max_iter=1000).fit(Xi_s[m], yi[m])
                mu[arm] = lr.predict_proba(Xi_s)[:, 1]
        psi = (mu[1] - mu[0]
               + Ti * (yi - mu[1]) / pi
               - (1 - Ti) * (yi - mu[0]) / (1 - pi))
        return psi.mean()

    ate = float(est(np.arange(len(y))))
    rng = np.random.default_rng(load_config()["project"]["seed"])
    boot = np.array([est(rng.integers(0, len(y), len(y))) for _ in range(200)])
    return {"ate": ate, "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))}


# ---------------------------------------------------------------------------
# Sensitivity, refutation, money
# ---------------------------------------------------------------------------

def e_value(rr: float) -> float:
    """Return the E-value for a risk ratio (invert it first if rr < 1)."""
    rr = float(rr)
    if rr <= 0:
        return float("nan")
    r = rr if rr >= 1 else 1.0 / rr
    return float(r + np.sqrt(r * (r - 1)))


def placebo_ipw(X: pd.DataFrame, y, T, ps_cfg: dict, trim, n_perm: int, seed: int) -> dict:
    """Re-estimate the IPW ATT under a randomly permuted treatment, re-fitting the propensity model
    each time so the weights match the fake treatment; return the mean and 95% range (≈ 0 if the
    estimate is not an artifact). Reusing the real propensity scores would leave the true treatment
    signal in the weights and is not a valid placebo."""
    y = np.asarray(y, dtype=float)
    T = np.asarray(T)
    rng = np.random.default_rng(seed)

    def att(tp):
        ps = np.clip(propensity_scores(X, tp, ps_cfg), trim[0], trim[1])
        yt = y[tp == 1]
        yc = y[tp == 0]
        w = ps[tp == 0] / (1 - ps[tp == 0])
        return yt.mean() - np.average(yc, weights=w)

    vals = np.array([att(rng.permutation(T)) for _ in range(n_perm)])
    return {"mean": float(vals.mean()), "lo": float(np.percentile(vals, 2.5)),
            "hi": float(np.percentile(vals, 97.5)), "n_perm": int(n_perm)}


def dowhy_refute(sample: pd.DataFrame, X: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Build a DoWhy CausalModel, estimate with the cfg estimator, run the refuters; return a results table."""
    from dowhy import CausalModel
    data = X.copy()
    data["T"] = sample["T"].to_numpy()
    data["y"] = sample["y"].to_numpy()
    common = list(X.columns)
    model = CausalModel(data=data, treatment="T", outcome="y", common_causes=common)
    # The weighting estimator's placebo refuter is biased (~+0.14 even with placebo_type="permute");
    # refute with a linear-regression estimate, which gives a clean placebo (~0).
    est_name = cfg.get("refute_estimator", cfg["estimator"])
    identified = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(identified, method_name=est_name,
                                     target_units="att")
    rows = [{"refuter": "estimate", "new_effect": float(estimate.value), "p_value": np.nan}]
    sims = cfg["simulations"]
    for ref in cfg["refuters"]:
        kwargs = {"num_simulations": sims}
        if "random_seed" in cfg:                       # seed so refutation is identical on every run
            kwargs["random_seed"] = cfg["random_seed"]
        if ref == "data_subset_refuter":
            kwargs["subset_fraction"] = cfg["subset_fraction"]
        if ref == "placebo_treatment_refuter":
            kwargs["placebo_type"] = cfg.get("placebo_type", "permute")
        try:
            r = model.refute_estimate(identified, estimate, method_name=ref, **kwargs)
            rows.append({"refuter": ref, "new_effect": float(r.new_effect),
                         "p_value": float(r.refutation_result["p_value"])
                         if getattr(r, "refutation_result", None) else np.nan})
        except Exception as exc:
            _log.warning("refuter %s failed: %s", ref, exc)
            rows.append({"refuter": ref, "new_effect": np.nan, "p_value": np.nan})
    out = pd.DataFrame(rows)
    out["estimate"] = float(estimate.value)
    return out


def channel_value(rates: dict, booking_value: float, commission: dict,
                  resale_share: float) -> dict:
    """Return expected net revenue per booking for control and treated and the difference
    (= the most a perk can cost per booking moved from the agent to direct)."""
    def net(cancel, comm):
        kept = (1 - cancel) * booking_value * (1 - comm)
        recovered = cancel * resale_share * booking_value * (1 - comm)
        return kept + recovered

    control_net = net(rates["control_rate"], commission["control"])
    treated_net = net(rates["treated_rate"], commission["treated"])
    diff = treated_net - control_net
    return {
        "control_net": control_net, "treated_net": treated_net,
        "diff_eur": diff, "diff_share_of_value": diff / booking_value if booking_value else np.nan,
        "booking_value": booking_value,
    }
