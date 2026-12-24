"""Tests for the prepare stage."""

from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def cfg():
    from erfp.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def raw_df(cfg):
    """Load raw CSV, downloading if needed."""
    from erfp.data import download_raw, load_raw
    download_raw(force=False)
    return load_raw()


@pytest.fixture(scope="session")
def clean_df(raw_df):
    from erfp.clean import clean
    df, _ = clean(raw_df)
    return df


@pytest.fixture(scope="session")
def feat_df(clean_df):
    from erfp.features import add_features
    return add_features(clean_df)


@pytest.fixture(scope="session")
def cleaning_log(raw_df):
    from erfp.clean import clean
    _, log = clean(raw_df)
    return log


@pytest.fixture(scope="session")
def outputs_dir():
    from erfp.config import ROOT
    return ROOT / "outputs"


def _csv_or_skip(path: Path) -> pd.DataFrame:
    if not path.exists():
        pytest.skip(f"Output not found (run python -m erfp prepare first): {path}")
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Test 1 — Raw file shape, columns, SHA
# ---------------------------------------------------------------------------

def test_raw_shape_and_columns(raw_df, cfg):
    assert raw_df.shape == (119390, 32), f"Expected (119390, 32), got {raw_df.shape}"
    from erfp.data import EXPECTED_COLUMNS
    assert list(raw_df.columns) == EXPECTED_COLUMNS


def test_raw_sha(cfg):
    from erfp.data import sha256
    from erfp.config import resolve
    import json
    manifest_path = resolve(cfg["data"]["manifest"])
    if manifest_path.exists():
        with open(manifest_path) as fh:
            manifest = json.load(fh)
        raw_path = resolve(cfg["data"]["raw_file"])
        actual = sha256(raw_path)
        if manifest["sha_matches_config"]:
            assert actual == cfg["data"]["expected_sha256"]
        else:
            # Shape and columns must still be correct
            assert manifest["rows"] == cfg["data"]["expected_rows"]
            assert manifest["columns"] == cfg["data"]["expected_cols"]


def test_config_no_bool_keys_or_list_items(cfg):
    """No dict key or list item anywhere in the config is a bool (YAML guard)."""
    from erfp.config import _assert_no_bool
    _assert_no_bool(cfg)  # raises on violation


# ---------------------------------------------------------------------------
# Test 2 — Cleaning log row counts
# ---------------------------------------------------------------------------

def test_cleaning_drop_zero_guests(cleaning_log):
    row = cleaning_log[cleaning_log["rule"] == "drop_zero_guests"].iloc[0]
    assert row["rows_dropped"] == 180, f"Expected 180 zero-guest drops, got {row['rows_dropped']}"


def test_cleaning_drop_adr(cleaning_log):
    row = cleaning_log[cleaning_log["rule"] == "drop_adr_out_of_range"].iloc[0]
    assert row["rows_dropped"] == 2, f"Expected 2 ADR drops, got {row['rows_dropped']}"


def test_clean_total_rows(feat_df):
    assert len(feat_df) == 119208, f"Expected 119208, got {len(feat_df)}"


def test_clean_hotel_counts(feat_df):
    resort = int((feat_df["hotel"] == "Resort Hotel").sum())
    city = int((feat_df["hotel"] == "City Hotel").sum())
    assert resort == 40046, f"Resort: expected 40046, got {resort}"
    assert city == 79162, f"City: expected 79162, got {city}"


# ---------------------------------------------------------------------------
# Test 3 — No missing in key columns, no Undefined meal
# ---------------------------------------------------------------------------

def test_no_missing_children(feat_df):
    assert feat_df["children"].isna().sum() == 0


def test_no_missing_agent(feat_df):
    assert feat_df["agent"].isna().sum() == 0


def test_no_missing_company(feat_df):
    assert feat_df["company"].isna().sum() == 0


def test_no_missing_country(feat_df):
    assert feat_df["country"].isna().sum() == 0


def test_no_undefined_meal(feat_df):
    meals = feat_df["meal"].astype(str).unique()
    assert "Undefined" not in meals, f"Undefined found in meal values: {meals}"


# ---------------------------------------------------------------------------
# Test 3b — Season mapping (guards the unquoted-`off` YAML bug)
# ---------------------------------------------------------------------------

def test_season_values_exact(feat_df):
    """Season takes exactly the three expected labels, with no missing values."""
    assert feat_df["season"].isna().sum() == 0
    values = set(feat_df["season"].astype(str).unique())
    assert values == {"peak", "shoulder", "off"}, \
        f"Unexpected season values: {values}"


def test_season_each_month_one_label(cfg):
    """Every month 1-12 maps to exactly one season in the config."""
    seasons_cfg = cfg["engineered"]["seasons"]
    month_to_seasons: dict[int, list[str]] = {m: [] for m in range(1, 13)}
    for season, months in seasons_cfg.items():
        assert isinstance(season, str), f"Season key {season!r} is not a string"
        for m in months:
            month_to_seasons[m].append(season)
    for m in range(1, 13):
        assert len(month_to_seasons[m]) == 1, \
            f"Month {m} maps to {month_to_seasons[m]}, expected exactly one season"


# ---------------------------------------------------------------------------
# Test 4 — Cancellation rates
# ---------------------------------------------------------------------------

def test_cancel_rate_resort(feat_df):
    cr = feat_df[feat_df["hotel"] == "Resort Hotel"]["is_canceled"].mean()
    assert abs(cr - 0.2777) < 0.001, f"Resort cancel rate {cr:.4f} != 0.2777 ± 0.001"


def test_cancel_rate_city(feat_df):
    cr = feat_df[feat_df["hotel"] == "City Hotel"]["is_canceled"].mean()
    assert abs(cr - 0.4179) < 0.001, f"City cancel rate {cr:.4f} != 0.4179 ± 0.001"


# ---------------------------------------------------------------------------
# Test 5 — Feature sets
# ---------------------------------------------------------------------------

def test_feature_sets_no_leakage(cfg):
    from erfp.features import feature_sets, assert_no_leakage
    fs = feature_sets()
    for name, fset in fs.items():
        all_cols = (
            fset["numeric"] + fset["categorical"] + list(fset["high_cardinality"].keys())
        )
        assert_no_leakage(all_cols)  # must not raise


def test_core_excludes_late(cfg):
    from erfp.features import feature_sets
    fs = feature_sets()
    core_excl = set(cfg["features"]["core_exclude"])
    core_all = set(
        fs["core"]["numeric"]
        + fs["core"]["categorical"]
        + list(fs["core"]["high_cardinality"].keys())
    )
    for col in core_excl:
        assert col not in core_all, f"{col} should be excluded from core"


def test_features_exist_in_df(feat_df, cfg):
    from erfp.features import feature_sets
    fs = feature_sets()
    all_full = (
        fs["full"]["numeric"]
        + fs["full"]["categorical"]
        + list(fs["full"]["high_cardinality"].keys())
    )
    for col in all_full:
        assert col in feat_df.columns, f"Feature {col} not in clean DataFrame"


# ---------------------------------------------------------------------------
# Test 6 — Preprocessors fit/transform without NaN
# ---------------------------------------------------------------------------

def test_preprocessor_no_nan(feat_df):
    from erfp.features import feature_sets, build_preprocessor, time_split
    fs = feature_sets()
    splits = time_split(feat_df)
    for fs_name in ["core", "full"]:
        for mk in ["tree", "linear"]:
            fset = fs[fs_name]
            feat_cols = (
                fset["numeric"] + fset["categorical"] + list(fset["high_cardinality"].keys())
            )
            X_tr = feat_df.loc[splits["train"], feat_cols]
            X_vl = feat_df.loc[splits["valid"], feat_cols]
            pp = build_preprocessor(fs_name, mk)
            pp.fit(X_tr)
            X_vl_t = pp.transform(X_vl)
            assert not pd.DataFrame(X_vl_t).isna().any().any(), \
                f"NaN in valid transform for {fs_name}/{mk}"


# ---------------------------------------------------------------------------
# Test 7 — Time split disjoint, covers all rows, ordered
# ---------------------------------------------------------------------------

def test_time_split_covers_all(feat_df):
    from erfp.features import time_split
    splits = time_split(feat_df)
    total = splits["train"].sum() + splits["valid"].sum() + splits["test"].sum()
    assert total == len(feat_df), f"Splits don't cover all rows: {total} != {len(feat_df)}"


def test_time_split_disjoint(feat_df):
    from erfp.features import time_split
    splits = time_split(feat_df)
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = (splits[names[i]] & splits[names[j]]).sum()
            assert overlap == 0, f"Overlap between {names[i]} and {names[j]}: {overlap}"


def test_time_split_ordered(feat_df):
    from erfp.features import time_split
    splits = time_split(feat_df)
    max_train = feat_df.loc[splits["train"], "arrival_date"].max()
    min_valid = feat_df.loc[splits["valid"], "arrival_date"].min()
    min_test = feat_df.loc[splits["test"], "arrival_date"].min()
    assert max_train < min_valid, "max(train) >= min(valid)"
    assert min_valid < min_test, "min(valid) >= min(test)"


# ---------------------------------------------------------------------------
# Test 8 — Occupancy: stayed ≤ booked; capacity within range
# ---------------------------------------------------------------------------

def test_occupancy_stayed_lte_booked(outputs_dir):
    occ_path = outputs_dir.parent / "data" / "processed" / "occupancy_nightly.parquet"
    if not occ_path.exists():
        pytest.skip("occupancy_nightly.parquet not found")
    occ = pd.read_parquet(occ_path)
    assert (occ["rooms_stayed"] <= occ["rooms_booked"]).all(), \
        "rooms_stayed > rooms_booked on some nights"


def test_capacity_resort(outputs_dir):
    cap_path = outputs_dir / "sheets" / "capacity.csv"
    cap = _csv_or_skip(cap_path)
    resort_cap = cap[cap["hotel"] == "Resort Hotel"]["est_rooms"].iloc[0]
    assert 180 <= resort_cap <= 190, f"Resort capacity {resort_cap} not in [180, 190]"


def test_capacity_city(outputs_dir):
    cap_path = outputs_dir / "sheets" / "capacity.csv"
    cap = _csv_or_skip(cap_path)
    city_cap = cap[cap["hotel"] == "City Hotel"]["est_rooms"].iloc[0]
    assert 218 <= city_cap <= 230, f"City capacity {city_cap} not in [218, 230]"


# ---------------------------------------------------------------------------
# Test 9 — KPI tables
# ---------------------------------------------------------------------------

def test_kpi_monthly_total_bookings(outputs_dir, feat_df):
    kpi_path = outputs_dir / "sheets" / "kpi_monthly.csv"
    kpi = _csv_or_skip(kpi_path)
    assert kpi["bookings"].sum() == len(feat_df), \
        f"kpi_monthly bookings sum {kpi['bookings'].sum()} != {len(feat_df)}"


def test_kpi_check_has_17_rows(outputs_dir):
    kc_path = outputs_dir / "sheets" / "kpi_check.csv"
    kc = _csv_or_skip(kc_path)
    assert len(kc) == 17, f"kpi_check.csv has {len(kc)} rows, expected 17"


def test_kpi_check_labels_order(outputs_dir):
    kc_path = outputs_dir / "sheets" / "kpi_check.csv"
    kc = _csv_or_skip(kc_path)
    expected_labels = [
        "Bookings", "Cancellations", "Cancellation rate", "Room-nights lost",
        "Revenue lost", "Revenue realized", "Room-nights realized", "ADR realized",
        "Avg lead time (days)", "Direct share", "Repeat-guest rate",
        "Net revenue after commission", "Est. rooms (capacity)",
        "Room-nights sold (stay dates)", "Available room-nights",
        "Occupancy", "RevPAR",
    ]
    assert list(kc["kpi"]) == expected_labels


def test_kpi_check_reproducible(outputs_dir):
    """Recompute all 17 KPIs from the four Sheets CSVs and check relative error ≤ 1e-6."""
    kc_path = outputs_dir / "sheets" / "kpi_check.csv"
    km_path = outputs_dir / "sheets" / "kpi_monthly.csv"
    om_path = outputs_dir / "sheets" / "occupancy_monthly.csv"
    ca_path = outputs_dir / "sheets" / "channel_assumptions.csv"
    cap_path = outputs_dir / "sheets" / "capacity.csv"

    for p in [kc_path, km_path, om_path, ca_path, cap_path]:
        if not p.exists():
            pytest.skip(f"Missing: {p}")

    kc_saved = pd.read_csv(kc_path)
    km = pd.read_csv(km_path)
    om = pd.read_csv(om_path)
    ca = pd.read_csv(ca_path)
    cap = pd.read_csv(cap_path)

    from erfp.kpis import kpi_check
    kc_recomp = kpi_check(km, om, ca, cap)

    for _, row in kc_saved.iterrows():
        label = row["kpi"]
        for hotel in ["Resort Hotel", "City Hotel"]:
            saved_val = row[hotel]
            recomp_row = kc_recomp[kc_recomp["kpi"] == label]
            assert len(recomp_row) == 1
            recomp_val = recomp_row.iloc[0][hotel]
            if saved_val != 0:
                rel_err = abs(recomp_val - saved_val) / abs(saved_val)
                assert rel_err <= 1e-6, \
                    f"KPI '{label}' {hotel}: saved={saved_val}, recomp={recomp_val}, rel_err={rel_err}"
            else:
                assert abs(recomp_val - saved_val) <= 1e-9


# ---------------------------------------------------------------------------
# Test 10 — Sheets CSV column orders (B4)
# ---------------------------------------------------------------------------

def test_kpi_monthly_columns(outputs_dir):
    kpi = _csv_or_skip(outputs_dir / "sheets" / "kpi_monthly.csv")
    expected = ["hotel", "year", "year_month", "market_segment", "bookings",
                "cancellations", "room_nights_booked", "room_nights_lost",
                "revenue_booked", "revenue_realized", "revenue_lost",
                "lead_time_sum", "repeat_guests"]
    assert list(kpi.columns) == expected, f"kpi_monthly columns: {list(kpi.columns)}"


def test_occupancy_monthly_columns(outputs_dir):
    om = _csv_or_skip(outputs_dir / "sheets" / "occupancy_monthly.csv")
    expected = ["hotel", "year", "year_month", "rooms_sold", "room_revenue", "days_in_window"]
    assert list(om.columns) == expected, f"occupancy_monthly columns: {list(om.columns)}"


def test_channel_assumptions_columns(outputs_dir):
    ca = _csv_or_skip(outputs_dir / "sheets" / "channel_assumptions.csv")
    expected = ["market_segment", "commission_rate"]
    assert list(ca.columns) == expected


def test_capacity_columns(outputs_dir):
    cap = _csv_or_skip(outputs_dir / "sheets" / "capacity.csv")
    expected = ["hotel", "est_rooms", "quantile", "max_rooms"]
    assert list(cap.columns) == expected


def test_kpi_check_columns(outputs_dir):
    kc = _csv_or_skip(outputs_dir / "sheets" / "kpi_check.csv")
    expected = ["kpi", "Resort Hotel", "City Hotel"]
    assert list(kc.columns) == expected
