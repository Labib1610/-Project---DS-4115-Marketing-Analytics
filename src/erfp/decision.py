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


def _ci(a) -> tuple[float, float, float]:
    """Return (mean, 2.5th, 97.5th) percentiles, ignoring NaNs."""
    a = a[~np.isnan(a)]
    return float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def _bootstrap_samples(preds, y, value, thresholds, n, seed, recovery, friction):
    """Resample rows n times (thresholds fixed); return per-model arrays of value and AUC."""
    y = np.asarray(y, dtype=float)
    value = np.asarray(value, dtype=float)
    models = list(preds.keys())
    n_rows = len(y)
    rng = np.random.default_rng(seed)
    val_samples = {m: np.empty(n) for m in models}
    auc_samples = {m: np.empty(n) for m in models}
    for b in range(n):
        idx = rng.integers(0, n_rows, size=n_rows)
        yb, vb = y[idx], value[idx]
        for m in models:
            pb = np.asarray(preds[m])[idx]
            val_samples[m][b] = policy_value(pb, yb, vb, thresholds[m], recovery, friction)
            auc_samples[m][b] = roc_auc_score(yb, pb) if len(np.unique(yb)) > 1 else np.nan
    return models, val_samples, auc_samples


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

    models, val_samples, auc_samples = _bootstrap_samples(
        preds_test, y, value, thresholds, n, seed, recovery, friction)

    full_auc = {m: roc_auc_score(np.asarray(y), np.asarray(preds_test[m])) for m in models}
    auc_model = max(full_auc, key=full_auc.get)
    if final_model is None:
        full_val = {m: policy_value(preds_test[m], y, value, thresholds[m], recovery, friction)
                    for m in models}
        final_model = max(full_val, key=full_val.get)

    rows = []
    for m in models:
        vmean, vlo, vhi = _ci(val_samples[m])
        amean, alo, ahi = _ci(auc_samples[m])
        rows.append({
            "model": m,
            "value_mean": vmean, "value_lo": vlo, "value_hi": vhi,
            "auc_mean": amean, "auc_lo": alo, "auc_hi": ahi,
            "is_final": m == final_model, "is_top_auc": m == auc_model,
        })
    out = pd.DataFrame(rows)

    dvm, dvlo, dvhi = _ci(val_samples[final_model] - val_samples[auc_model])
    dam, dalo, dahi = _ci(auc_samples[final_model] - auc_samples[auc_model])
    out.attrs["diff"] = {
        "final_model": final_model, "auc_model": auc_model,
        "value_diff_mean": dvm, "value_diff_lo": dvlo, "value_diff_hi": dvhi,
        "auc_diff_mean": dam, "auc_diff_lo": dalo, "auc_diff_hi": dahi,
    }
    return out


def bootstrap_pairs(
    preds_test: dict[str, np.ndarray],
    y, value, thresholds: dict[str, float], n: int, seed: int,
    recovery: float | None = None, friction: float | None = None,
) -> pd.DataFrame:
    """Return paired value and AUC differences (mean + 95% CI) for every pair of models."""
    import itertools
    dcfg = load_config()["decision"]
    recovery = dcfg["recovery"] if recovery is None else recovery
    friction = dcfg["friction"] if friction is None else friction

    models, val_samples, auc_samples = _bootstrap_samples(
        preds_test, y, value, thresholds, n, seed, recovery, friction)

    rows = []
    for a, b in itertools.combinations(models, 2):
        vm, vlo, vhi = _ci(val_samples[a] - val_samples[b])
        am, alo, ahi = _ci(auc_samples[a] - auc_samples[b])
        rows.append({
            "model_a": a, "model_b": b,
            "value_diff_mean": vm, "value_diff_lo": vlo, "value_diff_hi": vhi,
            "value_ci_excludes_0": (vlo > 0) or (vhi < 0),
            "auc_diff_mean": am, "auc_diff_lo": alo, "auc_diff_hi": ahi,
            "auc_ci_excludes_0": (alo > 0) or (ahi < 0),
        })
    return pd.DataFrame(rows)


def bootstrap_choice(
    preds_valid: dict[str, np.ndarray],
    y, value, thresholds: dict[str, float], n: int, seed: int,
    recovery: float | None = None, friction: float | None = None,
) -> pd.DataFrame:
    """Resample the validation set; report how often each model is the value winner (choice certainty)."""
    dcfg = load_config()["decision"]
    recovery = dcfg["recovery"] if recovery is None else recovery
    friction = dcfg["friction"] if friction is None else friction

    models, val_samples, _ = _bootstrap_samples(
        preds_valid, y, value, thresholds, n, seed, recovery, friction)
    mat = np.vstack([val_samples[m] for m in models])        # (n_models, n)
    winners = np.argmax(mat, axis=0)
    rows = []
    for i, m in enumerate(models):
        vmean, vlo, vhi = _ci(val_samples[m])
        rows.append({
            "model": m, "p_best": float(np.mean(winners == i)),
            "valid_value_mean": vmean, "valid_value_lo": vlo, "valid_value_hi": vhi,
        })
    return pd.DataFrame(rows).sort_values("p_best", ascending=False).reset_index(drop=True)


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
