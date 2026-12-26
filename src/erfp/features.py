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


_WEEKDAY_INDEX = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
                  "Friday": 4, "Saturday": 5, "Sunday": 6}

# Our arrival dates are correct (1 Jul 2015 is a Wednesday). The source data,
# however, counts the Sunday and Monday nights of the recorded dates as its
# "weekend nights" (stays_in_weekend_nights). We keep that Sun/Mon rule ONLY for
# reproducing weekend_share from the dataset; template inputs use the Bangladesh
# weekend (lite.template_weekend_nights, i.e. Thursday and Friday nights).
_DATASET_WEEKEND_WEEKDAYS = (6, 0)


def _weekend_share_from_dates(arrival, nights: np.ndarray, weekdays) -> np.ndarray:
    """Return weekend-night share per stay from arrival dates, night counts and weekend weekdays."""
    w0 = pd.DatetimeIndex(arrival).day_of_week.to_numpy()
    nights = nights.astype(int)
    safe = np.where(nights > 0, nights, 1)
    days = np.arange(7)
    weekday = (w0[:, None] + days[None, :]) % 7
    n_weekend = len(weekdays)
    in_weekend = np.isin(weekday, tuple(weekdays))
    within = days[None, :] < (safe % 7)[:, None]
    remainder = (in_weekend & within).sum(axis=1)
    count = n_weekend * (safe // 7) + remainder
    return np.where(nights > 0, count / safe, 0.0)


def _template_weekend_weekdays() -> tuple:
    """Return the weekend weekday indices for template inputs from lite.template_weekend_nights."""
    names = load_config()["lite"].get("template_weekend_nights", ["Thursday", "Friday"])
    return tuple(_WEEKDAY_INDEX[n] for n in names)


def lite_frame(df: pd.DataFrame, from_template: bool = False) -> pd.DataFrame:
    """Return the lite feature matrix from the clean dataset or a filled booking-log template."""
    cfg = load_config()
    lite_cfg = cfg["lite"]
    channel_map = lite_cfg["channel_map"]
    channel_other = lite_cfg["channel_other"]
    channel_levels = list(dict.fromkeys(channel_map.values())) + [channel_other]

    out = pd.DataFrame(index=df.index)

    if from_template:
        arrival = pd.to_datetime(df["arrival_date"])
        booking = pd.to_datetime(df["booking_date"])
        nights = df["nights"].to_numpy()
        out["lead_time"] = (arrival - booking).dt.days.to_numpy()
        out["nights"] = nights
        out["weekend_share"] = _weekend_share_from_dates(
            arrival, nights, _template_weekend_weekdays())
        out["adults"] = df["adults"].to_numpy()
        out["children"] = df["children"].to_numpy()
        room_rate = df["room_rate"].to_numpy(dtype=float)
        typical = lite_cfg.get("typical_rate")
        typical = float(typical) if typical else float(np.median(room_rate))
        out["rate_index"] = room_rate / typical if typical else 0.0
        month = arrival.dt.month.to_numpy()
        out["month_sin"] = np.sin(2 * np.pi * month / 12)
        out["month_cos"] = np.cos(2 * np.pi * month / 12)
        out["resort"] = int(str(lite_cfg["property_type_default"]).lower() == "resort")
        channel = df["channel"].astype(str).to_numpy()
    else:
        out["lead_time"] = df["lead_time"].to_numpy()
        out["nights"] = df["total_nights"].to_numpy()
        out["weekend_share"] = df["weekend_share"].to_numpy()
        out["adults"] = df["adults"].to_numpy()
        out["children"] = (df["children"] + df["babies"]).to_numpy()
        # Typical rate = train-period median ADR of the same hotel (no leakage: train only).
        sp = cfg["splits"]
        train = df["arrival_date"] <= pd.Timestamp(sp["train_end"])
        if not train.any():
            raise ValueError(
                "lite_frame: no train-period rows (arrival_date <= splits.train_end) to compute "
                "the typical rate from; cannot build rate_index from the dataset."
            )
        hotel_str = df["hotel"].astype(str)
        med = df.loc[train].groupby(hotel_str[train])["adr"].median()
        typical = hotel_str.map(med).to_numpy(dtype=float)
        adr = df["adr"].to_numpy(dtype=float)
        out["rate_index"] = np.where(typical > 0, adr / typical, 0.0)
        out["month_sin"] = df["month_sin"].to_numpy()
        out["month_cos"] = df["month_cos"].to_numpy()
        out["resort"] = (df["hotel"].astype(str) == "Resort Hotel").astype(int).to_numpy()
        channel = df["market_segment"].astype(str).map(channel_map).fillna(channel_other).to_numpy()

    channel = np.where(np.isin(channel, channel_levels), channel, channel_other)
    for level in channel_levels:
        out[f"channel_{level}"] = (channel == level).astype(int)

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
    feature_set: str = "core",
    model_kind: str = "tree",
    extra_categorical: list[str] | None = None,
) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for the given feature set and model kind.

    extra_categorical adds columns (e.g. segment_id) to the categorical block
    without editing features.categorical in config.
    """
    fs = feature_sets()[feature_set]
    numeric_cols = fs["numeric"]
    categorical_cols = list(fs["categorical"])
    if extra_categorical:
        categorical_cols = categorical_cols + list(extra_categorical)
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
