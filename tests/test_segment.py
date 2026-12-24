"""Tests for the segment stage."""

from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Fixtures — skip gracefully if outputs are missing
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def cfg():
    from erfp.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def segments(cfg):
    path = Path(cfg["paths"]["processed"]) / "segments.parquet"
    if not path.exists():
        pytest.skip("segments.parquet not found — run `python -m erfp segment` first")
    from erfp.config import read_parquet
    return read_parquet(path)


@pytest.fixture(scope="session")
def model(cfg):
    import joblib
    path = Path(cfg["paths"]["models"]) / "segmenter.joblib"
    if not path.exists():
        pytest.skip("segmenter.joblib not found — run `python -m erfp segment` first")
    return joblib.load(path)


@pytest.fixture(scope="session")
def clean_df(cfg):
    path = Path(cfg["paths"]["processed"]) / "bookings_clean.parquet"
    if not path.exists():
        pytest.skip("bookings_clean.parquet not found — run `python -m erfp prepare` first")
    from erfp.config import read_parquet
    return read_parquet(path)


@pytest.fixture(scope="session")
def k_sel(cfg):
    path = Path(cfg["paths"]["tables"]) / "seg_k_selection.csv"
    if not path.exists():
        pytest.skip("seg_k_selection.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def packages(cfg):
    path = Path(cfg["paths"]["tables"]) / "packages.csv"
    if not path.exists():
        pytest.skip("packages.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def package_segments(cfg):
    path = Path(cfg["paths"]["tables"]) / "package_segments.csv"
    if not path.exists():
        pytest.skip("package_segments.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def profiles(cfg):
    path = Path(cfg["paths"]["tables"]) / "segment_profiles.csv"
    if not path.exists():
        pytest.skip("segment_profiles.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def stab(cfg):
    path = Path(cfg["paths"]["tables"]) / "segment_stability.csv"
    if not path.exists():
        pytest.skip("segment_stability.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def upsell(cfg):
    path = Path(cfg["paths"]["tables"]) / "rules_upsell.csv"
    if not path.exists():
        pytest.skip("rules_upsell.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def rules_sweep(cfg):
    path = Path(cfg["paths"]["tables"]) / "rules_sweep.csv"
    if not path.exists():
        pytest.skip("rules_sweep.csv not found")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def summary_text(cfg):
    path = Path(cfg["paths"]["summary"])
    if not path.exists():
        pytest.skip("summary.md not found")
    return path.read_text()


# ---------------------------------------------------------------------------
# 1. segments.parquet shape and integrity
# ---------------------------------------------------------------------------

def test_segments_one_row_per_booking(segments, clean_df):
    """segments.parquet must have exactly one row per clean booking."""
    assert len(segments) == len(clean_df)
    assert segments["booking_id"].nunique() == len(segments)
    assert segments["booking_id"].isna().sum() == 0


def test_segments_no_missing(segments):
    """No NaN values in segments.parquet."""
    assert segments.isna().sum().sum() == 0


# ---------------------------------------------------------------------------
# 2. Complimentary = -1
# ---------------------------------------------------------------------------

def test_complimentary_segment_id(segments, clean_df):
    """Every complimentary booking gets segment_id == -1; no non-complimentary gets -1."""
    merged = segments.merge(
        clean_df[["booking_id", "is_complimentary"]], on="booking_id", how="left"
    )
    comp_mask = merged["is_complimentary"] == 1
    assert (merged.loc[comp_mask, "segment_id"] == -1).all(), \
        "Some complimentary bookings do not have segment_id == -1"
    assert not (merged.loc[~comp_mask, "segment_id"] == -1).any(), \
        "Some non-complimentary bookings have segment_id == -1"


# ---------------------------------------------------------------------------
# 3. Model metadata
# ---------------------------------------------------------------------------

def test_model_fit_max_arrival(model, cfg):
    """fit_max_arrival must not exceed the train_end date."""
    train_end = pd.Timestamp(cfg["splits"]["train_end"])
    assert model["fit_max_arrival"] <= train_end


def test_model_n_fit_rows(model, clean_df, cfg):
    """n_fit_rows must equal the count from fit_mask."""
    from erfp.segment import fit_mask
    mask = fit_mask(clean_df)
    assert model["n_fit_rows"] == int(mask.sum())


# ---------------------------------------------------------------------------
# 4. No leakage in cluster features
# ---------------------------------------------------------------------------

def test_cluster_features_no_leakage(model, cfg):
    """Cluster feature list must not contain leakage columns or the target."""
    leakage = set(cfg["columns"]["leakage"])
    target = cfg["columns"]["target"]
    for feat in model["features"]:
        assert feat not in leakage, f"Leakage column in cluster features: {feat}"
        assert feat != target, f"Target in cluster features: {feat}"


# ---------------------------------------------------------------------------
# 5. chosen_k within range; all segments meet min share
# ---------------------------------------------------------------------------

def test_chosen_k_in_range(cfg):
    """chosen_k must be within k_range."""
    k = cfg["segmentation"]["chosen_k"]
    lo, hi = cfg["segmentation"]["k_range"]
    assert lo <= k <= hi


def test_all_segments_meet_min_share(segments, cfg):
    """Every non-complimentary segment must hold >= min_segment_share of fit rows."""
    from erfp.segment import fit_mask
    from erfp.config import read_parquet
    clean_path = Path(cfg["paths"]["processed"]) / "bookings_clean.parquet"
    clean_df = read_parquet(clean_path)

    mask = fit_mask(clean_df)
    fit_booking_ids = clean_df.loc[mask, "booking_id"].values
    fit_segs = segments[segments["booking_id"].isin(fit_booking_ids)]
    fit_segs = fit_segs[fit_segs["segment_id"] != -1]
    n_fit = len(fit_segs)
    min_share = cfg["segmentation"]["min_segment_share"]
    counts = fit_segs["segment_id"].value_counts()
    for sid, cnt in counts.items():
        share = cnt / n_fit
        assert share >= min_share, \
            f"Segment {sid} has share {share:.4f} < min_segment_share {min_share}"


# ---------------------------------------------------------------------------
# 6. Segment IDs ordered by descending fit-row size
# ---------------------------------------------------------------------------

def test_segment_ids_ordered_by_size(segments, cfg):
    """Segment 0 must be largest, segment 1 next, etc. (non-complimentary only)."""
    from erfp.segment import fit_mask
    from erfp.config import read_parquet
    clean_path = Path(cfg["paths"]["processed"]) / "bookings_clean.parquet"
    clean_df = read_parquet(clean_path)

    mask = fit_mask(clean_df)
    fit_booking_ids = clean_df.loc[mask, "booking_id"].values
    fit_segs = segments[segments["booking_id"].isin(fit_booking_ids)]
    fit_segs = fit_segs[fit_segs["segment_id"] != -1]
    counts = fit_segs["segment_id"].value_counts().sort_index()
    sizes = counts.values
    assert all(sizes[i] >= sizes[i + 1] for i in range(len(sizes) - 1)), \
        f"Segment sizes are not in descending order: {sizes.tolist()}"


# ---------------------------------------------------------------------------
# 7. k_selection table covers all k values; inertia decreases
# ---------------------------------------------------------------------------

def test_k_selection_covers_all_k(k_sel, cfg):
    """k_selection table must have one row per k in k_range."""
    lo, hi = cfg["segmentation"]["k_range"]
    expected_ks = set(range(lo, hi + 1))
    actual_ks = set(k_sel["k"].tolist())
    assert expected_ks == actual_ks


def test_k_selection_inertia_decreasing(k_sel):
    """Inertia must decrease as k increases."""
    ordered = k_sel.sort_values("k")
    inertias = ordered["inertia"].values
    assert all(inertias[i] > inertias[i + 1] for i in range(len(inertias) - 1)), \
        "Inertia is not strictly decreasing with k"


# ---------------------------------------------------------------------------
# 7b. Per-hotel revenue shares sum to 1
# ---------------------------------------------------------------------------

def test_revenue_share_sums_to_one_per_table(profiles):
    """revenue_share must sum to 1 (±0.001) within each hotel scope (and 'All')."""
    for hotel, grp in profiles.groupby("hotel"):
        total = grp["revenue_share"].sum()
        assert abs(total - 1.0) <= 0.001, \
            f"revenue_share for '{hotel}' sums to {total:.4f}, expected 1.0"


# ---------------------------------------------------------------------------
# 8. Stability mean ARI >= 0.7
# ---------------------------------------------------------------------------

def test_stability_mean_ari(stab):
    """Mean ARI across seeds must be >= 0.7."""
    seed_rows = stab[stab["comparison"] != "agglomerative_ward"]
    mean_ari = seed_rows["ari"].mean()
    assert mean_ari >= 0.7, f"Mean stability ARI {mean_ari:.4f} < 0.7"


# ---------------------------------------------------------------------------
# 9. RFM validity
# ---------------------------------------------------------------------------

def test_rfm_ranges(segments, cfg):
    """R, F, M must be within their expected ranges; rfm_total = R + F + M."""
    r_bins = cfg["rfm"]["r_bins"]
    m_bins = cfg["rfm"]["m_bins"]
    assert segments["R"].between(1, r_bins).all()
    assert segments["F"].between(1, 3).all()
    assert segments["M"].between(1, m_bins).all()
    assert (segments["rfm_total"] == segments["R"] + segments["F"] + segments["M"]).all()


def test_rfm_lead_time_spearman(segments, clean_df):
    """Spearman correlation between lead_time and R must be negative."""
    merged = segments[["booking_id", "R"]].merge(
        clean_df[["booking_id", "lead_time"]], on="booking_id", how="left"
    )
    rho, _ = spearmanr(merged["lead_time"], merged["R"])
    assert rho < 0, f"Spearman(lead_time, R) = {rho:.4f}; expected negative"


# ---------------------------------------------------------------------------
# 10. Rules: Apriori == FP-Growth; upsell constraints; no same-group rules
# ---------------------------------------------------------------------------

def test_apriori_equals_fpgrowth(rules_sweep):
    """Itemset counts from Apriori and FP-Growth must agree at every support level."""
    for _, row in rules_sweep.iterrows():
        assert row["n_itemsets_apriori"] == row["n_itemsets_fpgrowth"], \
            f"Mismatch at support={row['min_support']}: " \
            f"Apriori={row['n_itemsets_apriori']} FP-Growth={row['n_itemsets_fpgrowth']}"


def test_upsell_rules_constraints(upsell, cfg):
    """Every upsell rule must meet min_confidence, min_lift, and have a single upsell consequent."""
    upsell_items = set(cfg["rules"]["upsell_items"])
    min_conf = cfg["rules"]["upsell"]["min_confidence"]
    min_lift = cfg["rules"]["upsell"]["min_lift"]
    assert (upsell["confidence"] >= min_conf).all()
    assert (upsell["lift"] >= min_lift).all()
    for _, row in upsell.iterrows():
        cons = str(row["consequents"]).strip("{} '\"")
        assert cons in upsell_items, f"Upsell consequent '{cons}' not in upsell_items"


def test_no_same_group_rules(upsell):
    """No upsell rule may have antecedent and consequent sharing an item group."""
    from erfp.rules import ITEM_GROUPS
    for _, row in upsell.iterrows():
        ant_str = str(row["antecedents"]).strip("{} '\"")
        ant_items = {a.strip("' ") for a in ant_str.split(",")}
        cons = str(row["consequents"]).strip("{} '\"")
        cons_group = ITEM_GROUPS.get(cons)
        for item in ant_items:
            if item and ITEM_GROUPS.get(item) == cons_group:
                raise AssertionError(
                    f"Same-group rule: {ant_str} → {cons} (group {cons_group})"
                )


# ---------------------------------------------------------------------------
# 10b. Basket integrity — a broken group must raise
# ---------------------------------------------------------------------------

def test_broken_basket_group_raises(clean_df):
    """A broken mutually-exclusive group must make build_baskets raise."""
    from erfp.rules import build_baskets
    df = clean_df.copy()
    df["meal"] = df["meal"].astype(str)
    # Give one stayed, non-day-use row an unrecognised meal so none of
    # BB/HB/FB/SC match and the 'meal' group sums to 0 for that row.
    mask = (df["is_canceled"] == 0) & (df["total_nights"] > 0)
    idx = df.index[mask][0]
    df.loc[idx, "meal"] = "XX"
    with pytest.raises(ValueError):
        build_baskets(df)


# ---------------------------------------------------------------------------
# 11. Packages
# ---------------------------------------------------------------------------

def test_packages_count(packages, cfg):
    """packages.csv must have exactly n_packages rows."""
    assert len(packages) == cfg["rules"]["n_packages"]


def test_packages_support(packages, cfg):
    """Every package must meet min_support."""
    min_sup = cfg["rules"]["min_support"]
    assert (packages["support"] >= min_sup).all()


def test_packages_unique_add_ons(packages):
    """Each package must sell a distinct add-on item (at most one per add-on)."""
    adds = packages["adds"].tolist()
    assert len(adds) == len(set(adds)), f"Duplicate add-on items in packages: {adds}"


# ---------------------------------------------------------------------------
# 11b. Package segments
# ---------------------------------------------------------------------------

def test_package_segments_columns(package_segments, segments):
    """package_segments must have one column per (non-complimentary) segment plus
    package_name, adds and top_segment."""
    seg_names = set(
        segments.loc[segments["segment_id"] != -1, "segment_name"].unique()
    )
    cols = set(package_segments.columns)
    assert {"package_name", "adds", "top_segment"} <= cols
    assert seg_names <= cols, f"Missing segment columns: {seg_names - cols}"
    # The per-segment share columns are exactly the segment names
    share_cols = cols - {"package_name", "adds", "top_segment"}
    assert share_cols == seg_names
    # top_segment values must be one of the segment names
    assert set(package_segments["top_segment"]) <= seg_names


# ---------------------------------------------------------------------------
# 12. Summary sections
# ---------------------------------------------------------------------------

def test_summary_segment_section_exists(summary_text):
    """The segment section must exist in summary.md."""
    assert "<!-- stage:segment -->" in summary_text
    assert "<!-- /stage:segment -->" in summary_text


def test_summary_prepare_section_unchanged(summary_text):
    """The prepare section must still exist in summary.md."""
    assert "<!-- stage:prepare -->" in summary_text
    assert "<!-- /stage:prepare -->" in summary_text
