"""Feature engineering: derived columns, feature sets, preprocessor, time split."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered feature columns; return augmented DataFrame."""
    cfg = load_config()
    out = df.copy()

    out["total_nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["total_guests"] = out["adults"] + out["children"] + out["babies"]
    out["weekend_share"] = np.where(
        out["total_nights"] > 0,
        out["stays_in_weekend_nights"] / out["total_nights"],
        0.0,
    )
    out["revenue"] = out["adr"] * out["total_nights"]
    out["revenue_realized"] = np.where(out["is_canceled"] == 0, out["revenue"], 0.0)
    out["revenue_lost"] = np.where(out["is_canceled"] == 1, out["revenue"], 0.0)

    out["is_family"] = ((out["children"] > 0) | (out["babies"] > 0)).astype(int)
    none_label = cfg["cleaning"]["none_label"]
    out["has_agent"] = (out["agent"] != none_label).astype(int)
    out["has_company"] = (out["company"] != none_label).astype(int)

    total_prev = out["previous_cancellations"] + out["previous_bookings_not_canceled"]
    out["prior_cancel_rate"] = np.where(
        total_prev > 0,
        out["previous_cancellations"] / total_prev,
        0.0,
    )
    out["has_history"] = (total_prev > 0).astype(int)

    seasons_cfg = cfg["engineered"]["seasons"]
    month = out["arrival_month"]
    season_map: dict[int, str] = {}
    for s, months in seasons_cfg.items():
        for m in months:
            season_map[m] = s
    out["season"] = month.map(season_map).astype(str).astype("category")

    lead_bins = cfg["engineered"]["lead_bins"]
    lead_labels = cfg["engineered"]["lead_labels"]
    out["lead_bucket"] = pd.cut(
        out["lead_time"],
        bins=lead_bins,
        labels=lead_labels,
        right=True,
    )

    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)

    out["year"] = out["arrival_date"].dt.year
    out["year_month"] = out["arrival_date"].dt.to_period("M").astype(str)
    out["arrival_week_start"] = out["arrival_date"] - pd.to_timedelta(
        out["arrival_date"].dt.day_of_week, unit="D"
    )

    out["is_complimentary"] = (out["adr"] == 0).astype(int)
    out["is_day_use"] = (out["total_nights"] == 0).astype(int)

    _log.info("add_features: %d rows, %d columns", *out.shape)
    return out


def assert_no_leakage(columns: list[str]) -> None:
    """Raise ValueError if any leakage column or target is in columns."""
    cfg = load_config()
    forbidden = set(cfg["columns"]["leakage"]) | {cfg["columns"]["target"]}
    bad = set(columns) & forbidden
    if bad:
        raise ValueError(f"Leakage columns found in feature set: {bad}")


def feature_sets() -> dict:
    """Return core and full feature set definitions."""
    cfg = load_config()
    f = cfg["features"]

    numeric_full = list(f["numeric"])
    categorical_full = list(f["categorical"])
    high_card = dict(f["high_cardinality"])
    core_exclude = set(cfg["features"]["core_exclude"])

    full = {
        "numeric": numeric_full,
        "categorical": categorical_full,
        "high_cardinality": high_card,
    }
    core = {
        "numeric": [c for c in numeric_full if c not in core_exclude],
        "categorical": [c for c in categorical_full if c not in core_exclude],
        "high_cardinality": {k: v for k, v in high_card.items() if k not in core_exclude},
    }

    all_full = (
        full["numeric"] + full["categorical"] + list(full["high_cardinality"].keys())
    )
    all_core = (
        core["numeric"] + core["categorical"] + list(core["high_cardinality"].keys())
    )
    assert_no_leakage(all_full)
    assert_no_leakage(all_core)

    return {"core": core, "full": full}


def build_preprocessor(
    feature_set: str = "core", model_kind: str = "tree"
) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for the given feature set and model kind."""
    fs = feature_sets()[feature_set]
    numeric_cols = fs["numeric"]
    categorical_cols = fs["categorical"]
    high_card = fs["high_cardinality"]

    cfg = load_config()
    log1p_cols = [c for c in cfg["features"].get("log1p", []) if c in numeric_cols]

    transformers: list = []

    if model_kind == "linear":
        if log1p_cols:
            remaining_numeric = [c for c in numeric_cols if c not in log1p_cols]
            log1p_step = Pipeline([
                ("log1p", FunctionTransformer(np.log1p, validate=False)),
                ("scale", StandardScaler()),
            ])
            transformers.append(("num_log1p", log1p_step, log1p_cols))
            if remaining_numeric:
                transformers.append(("num_rest", StandardScaler(), remaining_numeric))
        else:
            transformers.append(("num", StandardScaler(), numeric_cols))
    else:
        transformers.append(("num", "passthrough", numeric_cols))

    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ))

    for col, max_cat in high_card.items():
        transformers.append((
            f"hc_{col}",
            OneHotEncoder(
                max_categories=max_cat,
                handle_unknown="infrequent_if_exist",
                sparse_output=False,
            ),
            [col],
        ))

    ct = ColumnTransformer(transformers, remainder="drop")
    ct.set_output(transform="pandas")
    return ct


def time_split(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return boolean mask Series for train/valid/test splits by arrival_date."""
    cfg = load_config()
    sp = cfg["splits"]
    dates = df["arrival_date"]

    train_end = pd.Timestamp(sp["train_end"])
    valid_end = pd.Timestamp(sp["valid_end"])
    test_end = pd.Timestamp(sp["test_end"])

    train = dates <= train_end
    valid = (dates > train_end) & (dates <= valid_end)
    test = (dates > valid_end) & (dates <= test_end)

    _log.info(
        "Split sizes — train: %d, valid: %d, test: %d",
        train.sum(), valid.sum(), test.sum(),
    )
    return {"train": train, "valid": valid, "test": test}
