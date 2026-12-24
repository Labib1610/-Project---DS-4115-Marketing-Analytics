"""Cancellation models: data, tuning, calibration, evaluation, leakage audit, explanations."""

from __future__ import annotations

import datetime
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder

from erfp.config import get_logger, load_config, out_dir, read_parquet
from erfp.features import build_preprocessor, feature_sets, time_split

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_model_data(quick: bool = False) -> pd.DataFrame:
    """Return clean bookings merged with segment_id (category; -1 for complimentary) and split labels."""
    processed = out_dir("processed")
    clean_path = processed / "bookings_clean.parquet"
    seg_path = processed / "segments.parquet"
    if not clean_path.exists():
        raise FileNotFoundError(
            "bookings_clean.parquet is missing — run `python -m erfp prepare` first."
        )
    if not seg_path.exists():
        raise FileNotFoundError(
            "segments.parquet is missing — run `python -m erfp segment` first."
        )

    df = read_parquet(clean_path)
    seg = read_parquet(seg_path)[["booking_id", "segment_id"]]
    df = df.merge(seg, on="booking_id", how="left")
    df["segment_id"] = df["segment_id"].fillna(-1).astype(int).astype("category")

    masks = time_split(df)
    split = np.full(len(df), "none", dtype=object)
    split[masks["train"].to_numpy()] = "train"
    split[masks["valid"].to_numpy()] = "valid"
    split[masks["test"].to_numpy()] = "test"
    df["split"] = split
    _log.info("load_model_data: %d rows (quick=%s)", len(df), quick)
    return df


def split_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return train/valid/test boolean arrays (wraps features.time_split)."""
    masks = time_split(df)
    return {k: v.to_numpy() for k, v in masks.items()}


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def _target() -> str:
    return load_config()["columns"]["target"]


def _seed() -> int:
    return load_config()["project"]["seed"]


def _model_cfg() -> dict:
    return load_config()["model"]


def _model_kind(name: str) -> str:
    return "linear" if name == "logreg" else "tree"


def feature_columns() -> list[str]:
    """Return the original model feature columns (honest set plus segment_id if enabled)."""
    cfg = _model_cfg()
    fs = feature_sets()[cfg["feature_set"]]
    cols = list(fs["numeric"]) + list(fs["categorical"]) + list(fs["high_cardinality"].keys())
    if cfg["add_segment_feature"]:
        cols.append("segment_id")
    return cols


def _preprocessor(name: str) -> ColumnTransformer:
    cfg = _model_cfg()
    extra = ["segment_id"] if cfg["add_segment_feature"] else None
    ct = build_preprocessor(cfg["feature_set"], _model_kind(name), extra_categorical=extra)
    if _model_kind(name) == "tree":
        # numpy output: avoids LightGBM's special-character feature-name errors
        ct.set_output(transform="default")
    return ct


def _bare_estimator(name: str, params: dict, imbalance: str = "none"):
    seed = _seed()
    cw = "balanced" if imbalance == "class_weight" else None
    if name == "logreg":
        return LogisticRegression(C=params["C"], max_iter=2000, class_weight=cw, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight=cw, n_jobs=-1, random_state=seed,
        )
    if name == "lightgbm":
        return LGBMClassifier(
            num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"],
            learning_rate=params["learning_rate"],
            n_estimators=params["n_estimators"],
            class_weight=cw, n_jobs=-1, random_state=seed, verbose=-1,
        )
    raise ValueError(f"Unknown estimator: {name}")


def make_estimator(name: str, params: dict, imbalance: str = "none") -> SkPipeline:
    """Return an unfitted pipeline: preprocessor + estimator (SMOTE after preprocessing if requested)."""
    prep = _preprocessor(name)
    est = _bare_estimator(name, params, imbalance)
    if imbalance == "smote":
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=_seed())), ("clf", est)])
    return SkPipeline([("prep", prep), ("clf", est)])


# ---------------------------------------------------------------------------
# Rate-table baseline
# ---------------------------------------------------------------------------

def rate_table_predict(train_df: pd.DataFrame, other_df: pd.DataFrame) -> np.ndarray:
    """Baseline: train cancel rate per rate_table_keys cell; unseen cells get the overall train rate."""
    keys = _model_cfg()["rate_table_keys"]
    target = _target()
    rates = train_df.groupby(keys, observed=True)[target].mean().rename("rate").reset_index()
    overall = float(train_df[target].mean())
    merged = other_df[keys].merge(rates, on=keys, how="left")
    return merged["rate"].fillna(overall).to_numpy()


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def _expand_grid(name: str, grid: dict) -> list[dict]:
    if name == "logreg":
        return [{"C": c} for c in grid["C"]]
    if name == "random_forest":
        combos = []
        for ne, ml, mf in itertools.product(
            grid["n_estimators"], grid["min_samples_leaf"], grid["max_features"]
        ):
            combos.append({"n_estimators": ne, "min_samples_leaf": ml, "max_features": mf})
        return combos
    if name == "lightgbm":
        combos = []
        for nl, mc in itertools.product(grid["num_leaves"], grid["min_child_samples"]):
            combos.append({
                "num_leaves": nl, "min_child_samples": mc,
                "learning_rate": grid["learning_rate"],
                "n_estimators": grid["n_estimators_max"],
            })
        return combos
    raise ValueError(f"Unknown estimator: {name}")


def tune(name: str, df: pd.DataFrame, masks: dict, grid: dict) -> tuple[SkPipeline, pd.DataFrame]:
    """Fit every grid point on train, score ROC AUC on valid; return best fitted pipeline + tuning table."""
    target = _target()
    prep = _preprocessor(name)
    tr, va = masks["train"], masks["valid"]
    Xtr_raw, ytr = df.loc[tr], df.loc[tr, target].to_numpy()
    Xva_raw, yva = df.loc[va], df.loc[va, target].to_numpy()

    prep.fit(Xtr_raw, ytr)
    Xtr = prep.transform(Xtr_raw)
    Xva = prep.transform(Xva_raw)

    rows, best = [], (None, -np.inf, None)
    for combo in _expand_grid(name, grid):
        est = _bare_estimator(name, combo, "none")
        if name == "lightgbm":
            est.fit(
                Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
                callbacks=[early_stopping(grid["early_stopping_rounds"]), log_evaluation(0)],
            )
            best_iter = int(est.best_iteration_ or combo["n_estimators"])
        else:
            est.fit(Xtr, ytr)
            best_iter = None
        pva = est.predict_proba(Xva)[:, 1]
        auc = float(roc_auc_score(yva, pva))
        row = dict(combo); row["model"] = name; row["valid_auc"] = round(auc, 5)
        row["best_iteration"] = best_iter
        rows.append(row)
        if auc > best[1]:
            best = (est, auc, best_iter)
        _log.info("tune %s %s -> valid AUC %.5f", name, combo, auc)

    fitted = SkPipeline([("prep", prep), ("clf", best[0])])
    return fitted, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(fitted, df_valid: pd.DataFrame, y_valid, method: str):
    """Return a CalibratedClassifierCV (FrozenEstimator) fitted on valid only."""
    cal = CalibratedClassifierCV(FrozenEstimator(fitted), method=method)
    cal.fit(df_valid, np.asarray(y_valid))
    return cal


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def reliability_table(y, p, bins: int) -> pd.DataFrame:
    """Return mean predicted vs observed rate per equal-frequency bin."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    d["bin"] = pd.qcut(d["p"], q=bins, labels=False, duplicates="drop")
    g = (
        d.groupby("bin", observed=True)
        .agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
        .reset_index(drop=True)
    )
    return g


def _ece(y, p, bins: int) -> float:
    g = reliability_table(y, p, bins)
    w = g["n"] / g["n"].sum()
    return float((w * (g["mean_pred"] - g["observed"]).abs()).sum())


def evaluate(y, p, value, thresholds: dict) -> dict:
    """Return roc_auc, pr_auc, brier, log_loss, ece and precision/recall/F1 at each threshold."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    bins = _model_cfg()["calibration_bins"]
    out = {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "ece": _ece(y, p, bins),
    }
    for tname, t in thresholds.items():
        pred = (p >= t).astype(int)
        out[f"precision@{tname}"] = float(precision_score(y, pred, zero_division=0))
        out[f"recall@{tname}"] = float(recall_score(y, pred, zero_division=0))
        out[f"f1@{tname}"] = float(f1_score(y, pred, zero_division=0))
    return out


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------

def _tree_ct(numeric, categorical, high_card) -> ColumnTransformer:
    transformers = [("num", "passthrough", list(numeric))]
    if categorical:
        transformers.append((
            "cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical),
        ))
    for col, cap in high_card.items():
        transformers.append((
            f"hc_{col}",
            OneHotEncoder(max_categories=cap, handle_unknown="infrequent_if_exist", sparse_output=False),
            [col],
        ))
    ct = ColumnTransformer(transformers, remainder="drop")
    return ct  # numpy output (default): avoids LightGBM special-char feature names


def _scenario_columns(scenario: str) -> tuple[list, list, dict]:
    """Return (numeric, categorical, high_card) feature lists for a leakage-audit scenario."""
    cfg = load_config()
    mcfg = cfg["model"]
    fs = feature_sets()
    core = fs["core"]
    numeric = list(core["numeric"])
    categorical = list(core["categorical"])
    if mcfg["add_segment_feature"]:
        categorical = categorical + ["segment_id"]
    high_card = dict(core["high_cardinality"])

    if scenario == "late_features":
        numeric = numeric + list(cfg["columns"]["late"])
    elif scenario == "with_country":
        high_card = {**high_card, "country": fs["full"]["high_cardinality"]["country"]}
    elif scenario == "full":
        numeric = list(fs["full"]["numeric"])
        categorical = list(fs["full"]["categorical"])
        if mcfg["add_segment_feature"]:
            categorical = categorical + ["segment_id"]
        high_card = dict(fs["full"]["high_cardinality"])
    elif scenario == "target_leak":
        categorical = categorical + [mcfg["leakage_audit"]["target_leak_column"]]
    return numeric, categorical, high_card


def leakage_audit(df: pd.DataFrame, masks: dict, lgb_params: dict) -> pd.DataFrame:
    """Run every leakage_audit scenario with identical LightGBM settings; return test metrics + inflation."""
    cfg = load_config()
    mcfg = cfg["model"]
    target = _target()
    seed = _seed()
    scenarios = mcfg["leakage_audit"]["scenarios"]
    test_share = mcfg["leakage_audit"]["random_split_test_share"]

    def _fit_eval(train_df, test_df, numeric, categorical, high_card):
        ct = _tree_ct(numeric, categorical, high_card)
        clf = LGBMClassifier(**lgb_params, n_jobs=-1, random_state=seed, verbose=-1)
        pipe = SkPipeline([("prep", ct), ("clf", clf)])
        pipe.fit(train_df, train_df[target].to_numpy())
        p = pipe.predict_proba(test_df)[:, 1]
        yt = test_df[target].to_numpy()
        return {
            "test_auc": float(roc_auc_score(yt, p)),
            "pr_auc": float(average_precision_score(yt, p)),
            "brier": float(brier_score_loss(yt, p)),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
        }

    tr, te = masks["train"], masks["test"]
    rows = []
    for sc in scenarios:
        numeric, categorical, high_card = _scenario_columns(sc)
        if sc in ("random_split", "random_split_dedup"):
            pool = df
            if sc == "random_split_dedup":
                pool = df[df["is_duplicate_row"] == 0]
            rng = np.random.default_rng(seed)
            idx = rng.permutation(len(pool))
            n_test = int(len(pool) * test_share)
            test_df = pool.iloc[idx[:n_test]]
            train_df = pool.iloc[idx[n_test:]]
        else:
            train_df, test_df = df.loc[tr], df.loc[te]
        res = _fit_eval(train_df, test_df, numeric, categorical, high_card)
        res["scenario"] = sc
        rows.append(res)
        _log.info("leakage_audit %s: test AUC %.4f (n_train=%d)", sc, res["test_auc"], res["n_train"])

    out = pd.DataFrame(rows)
    honest = float(out.loc[out["scenario"] == "honest", "test_auc"].iloc[0])
    out["inflation_vs_honest"] = (out["test_auc"] - honest).round(4)
    cols = ["scenario", "test_auc", "pr_auc", "brier", "n_train", "n_test", "inflation_vs_honest"]
    return out[cols]


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------

def map_to_original(transformed_col: str, originals: list[str]) -> str:
    """Map a transformer output name to the longest original column name it contains."""
    candidates = [c for c in originals if c in transformed_col]
    return max(candidates, key=len) if candidates else transformed_col


def _unwrap(model):
    if isinstance(model, CalibratedClassifierCV):
        est = model.calibrated_classifiers_[0].estimator
        if isinstance(est, FrozenEstimator):
            est = est.estimator
        return est
    return model


def explain(model, X_sample: pd.DataFrame, raw_sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (global importance per original column, per-row SHAP values per original column)."""
    import shap

    pipe = _unwrap(model)
    prep = pipe[:-1]
    clf = pipe[-1]
    Xt = prep.transform(X_sample)
    if not isinstance(Xt, pd.DataFrame):
        names = prep.get_feature_names_out()
        Xt = pd.DataFrame(Xt, columns=list(names), index=X_sample.index)
    originals = feature_columns()

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, Xt)
        sv = explainer.shap_values(Xt)
    else:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(Xt)
    sv = np.asarray(sv)
    if sv.ndim == 3:            # (n, features, classes) -> positive class
        sv = sv[:, :, 1]

    shap_df = pd.DataFrame(sv, columns=list(Xt.columns), index=raw_sample.index)
    mapping = {c: map_to_original(c, originals) for c in Xt.columns}
    per_row = shap_df.T.groupby(mapping).sum().T           # columns = original cols
    per_row = per_row.reindex(columns=[c for c in originals if c in per_row.columns])

    global_imp = (
        per_row.abs().mean().sort_values(ascending=False)
        .rename("mean_abs_shap").reset_index()
        .rename(columns={"index": "feature"})
    )
    return global_imp, per_row


def reason_text(shap_row: pd.Series, raw_row: pd.Series, n: int) -> list[str]:
    """Return the n strongest risk-raising reasons as plain text using config reason_labels."""
    labels = load_config()["reason_labels"]
    positive = shap_row[shap_row > 0].sort_values(ascending=False)
    out = []
    for col in positive.index[:n]:
        template = labels.get(col, labels["_default"])
        value = raw_row[col] if col in raw_row.index else ""
        try:
            text = template.format(value=value, column=col)
        except (ValueError, TypeError):
            text = f"{col}: {value}"
        out.append(text)
    return out


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(model, meta: dict, path: Path) -> None:
    """Save the model with joblib and its metadata as JSON next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    meta = dict(meta)
    meta.setdefault("saved_utc", datetime.datetime.now(datetime.timezone.utc).isoformat())
    meta_path = path.with_name(path.stem + "_meta.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    _log.info("Saved model %s and meta %s", path, meta_path)
