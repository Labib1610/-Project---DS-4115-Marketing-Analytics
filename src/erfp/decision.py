"""Turn cancellation probabilities into money: policy value, thresholds, bootstrap.

Kept independent of the model code so later stages (channel plan, app) can reuse it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


def threshold_grid() -> np.ndarray:
    """Return the probability threshold grid from config.decision.threshold_grid."""
    g = load_config()["decision"]["threshold_grid"]
    return np.round(np.arange(g["start"], g["stop"] + g["step"] / 2, g["step"]), 6)


def policy_value(p, y, value, threshold: float, recovery: float, friction: float) -> float:
    """Money value of acting on every booking with p >= threshold (doing nothing = 0)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    value = np.asarray(value, dtype=float)
    flagged = p >= threshold
    gain = y * recovery * value - (1.0 - y) * friction * value
    return float(np.sum(gain[flagged]))


def best_threshold(p, y, value, recovery: float, friction: float, grid) -> tuple[float, float]:
    """Return (threshold, value) maximising policy_value over the grid."""
    best_t, best_v = float(grid[0]), -np.inf
    for t in grid:
        v = policy_value(p, y, value, float(t), recovery, friction)
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t, best_v


def reference_values(y, value, recovery: float, friction: float) -> dict:
    """Return value of 'act on everyone', 'act on no one' and 'perfect foresight'."""
    y = np.asarray(y, dtype=float)
    value = np.asarray(value, dtype=float)
    act_all = float(np.sum(y * recovery * value - (1.0 - y) * friction * value))
    perfect = float(np.sum(y * recovery * value))
    return {
        "act_on_everyone": act_all,
        "act_on_no_one": 0.0,
        "perfect_foresight": perfect,
    }


def sensitivity_table(
    preds: dict[str, dict],
    y_valid, y_test, value_valid, value_test, grid,
) -> pd.DataFrame:
    """For every (recovery, friction) pair and model: pick the threshold on valid, report
    test value, share of perfect-foresight value captured, and the model's rank."""
    cfg = load_config()["decision"]["sensitivity"]
    rows = []
    for recovery in cfg["recovery"]:
        for friction in cfg["friction"]:
            perfect = reference_values(y_test, value_test, recovery, friction)["perfect_foresight"]
            act_all = reference_values(y_test, value_test, recovery, friction)["act_on_everyone"]
            cell = []
            for name, pr in preds.items():
                t, _ = best_threshold(pr["valid"], y_valid, value_valid, recovery, friction, grid)
                v = policy_value(pr["test"], y_test, value_test, t, recovery, friction)
                cell.append({
                    "recovery": recovery, "friction": friction, "model": name,
                    "threshold": round(t, 4), "test_value": v,
                    "share_of_perfect": v / perfect if perfect else np.nan,
                    "act_on_everyone": act_all,
                })
            cell_df = pd.DataFrame(cell)
            cell_df["rank"] = cell_df["test_value"].rank(ascending=False, method="min").astype(int)
            rows.append(cell_df)
    return pd.concat(rows, ignore_index=True)


def bootstrap_values(
    preds_test: dict[str, np.ndarray],
    y, value, thresholds: dict[str, float], n: int, seed: int,
    recovery: float | None = None, friction: float | None = None,
    final_model: str | None = None,
) -> pd.DataFrame:
    """Resample test bookings n times (thresholds fixed); return mean and 95% CI of value and
    AUC per model, plus value/AUC differences (with CI) of final_model vs the highest-AUC model."""
    dcfg = load_config()["decision"]
    recovery = dcfg["recovery"] if recovery is None else recovery
    friction = dcfg["friction"] if friction is None else friction

    y = np.asarray(y, dtype=float)
    value = np.asarray(value, dtype=float)
    models = list(preds_test.keys())
    n_rows = len(y)
    rng = np.random.default_rng(seed)

    val_samples = {m: np.empty(n) for m in models}
    auc_samples = {m: np.empty(n) for m in models}
    for b in range(n):
        idx = rng.integers(0, n_rows, size=n_rows)
        yb, vb = y[idx], value[idx]
        for m in models:
            pb = np.asarray(preds_test[m])[idx]
            val_samples[m][b] = policy_value(pb, yb, vb, thresholds[m], recovery, friction)
            auc_samples[m][b] = roc_auc_score(yb, pb) if len(np.unique(yb)) > 1 else np.nan

    full_auc = {m: roc_auc_score(y, np.asarray(preds_test[m])) for m in models}
    auc_model = max(full_auc, key=full_auc.get)
    if final_model is None:
        full_val = {m: policy_value(preds_test[m], y, value, thresholds[m], recovery, friction)
                    for m in models}
        final_model = max(full_val, key=full_val.get)

    def ci(a):
        a = a[~np.isnan(a)]
        return float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    rows = []
    for m in models:
        vmean, vlo, vhi = ci(val_samples[m])
        amean, alo, ahi = ci(auc_samples[m])
        rows.append({
            "model": m,
            "value_mean": vmean, "value_lo": vlo, "value_hi": vhi,
            "auc_mean": amean, "auc_lo": alo, "auc_hi": ahi,
            "is_final": m == final_model, "is_top_auc": m == auc_model,
        })
    out = pd.DataFrame(rows)

    # Paired differences: final model minus highest-AUC model
    dv = val_samples[final_model] - val_samples[auc_model]
    da = auc_samples[final_model] - auc_samples[auc_model]
    dvm, dvlo, dvhi = ci(dv)
    dam, dalo, dahi = ci(da)
    out.attrs["diff"] = {
        "final_model": final_model, "auc_model": auc_model,
        "value_diff_mean": dvm, "value_diff_lo": dvlo, "value_diff_hi": dvhi,
        "auc_diff_mean": dam, "auc_diff_lo": dalo, "auc_diff_hi": dahi,
    }
    return out


def risk_bands(p, t_medium: float, t_high: float) -> pd.Series:
    """Return ordered low/medium/high risk-band labels for probabilities p."""
    if t_high < t_medium:
        _log.warning("t_high (%.3f) < t_medium (%.3f); clamping t_high = t_medium",
                     t_high, t_medium)
        t_high = t_medium
    p = np.asarray(p, dtype=float)
    labels = np.where(p >= t_high, "high", np.where(p >= t_medium, "medium", "low"))
    return pd.Series(
        pd.Categorical(labels, categories=["low", "medium", "high"], ordered=True)
    )
