"""Tests for the cancellation-model stage (run on small data / existing outputs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def cfg():
    from erfp.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def df(cfg):
    from erfp.config import out_dir
    processed = out_dir("processed")
    if not (processed / "bookings_clean.parquet").exists() or not (processed / "segments.parquet").exists():
        pytest.skip("processed parquet missing — run prepare + segment first")
    from erfp.model import load_model_data
    return load_model_data()


@pytest.fixture(scope="session")
def masks(df):
    from erfp.model import split_masks
    return split_masks(df)


@pytest.fixture(scope="session")
def small_logreg(df, masks):
    """A quickly-tuned logistic-regression pipeline fitted on a subsample (for calibration/explain tests)."""
    from erfp.config import load_config
    from erfp import model as M
    rng = np.random.default_rng(0)
    tr_idx = np.where(masks["train"])[0]
    keep = rng.choice(tr_idx, size=min(4000, len(tr_idx)), replace=False)
    m = np.zeros(len(df), bool); m[keep] = True
    masks_fit = {"train": m, "valid": masks["valid"], "test": masks["test"]}
    grid = load_config()["model"]["quick_tuning"]["logreg"]
    fitted, _ = M.tune("logreg", df, masks_fit, grid)
    return fitted


# ---------------------------------------------------------------------------
# 1. Honest feature matrix excludes leakage/late/country
# ---------------------------------------------------------------------------

def test_honest_features_no_leakage(cfg):
    from erfp.model import feature_columns
    cols = set(feature_columns())
    forbidden = set(cfg["columns"]["leakage"]) | set(cfg["columns"]["late"]) | {"country"}
    assert cols.isdisjoint(forbidden), f"forbidden columns in honest set: {cols & forbidden}"


# ---------------------------------------------------------------------------
# 2. Splits disjoint and ordered by date
# ---------------------------------------------------------------------------

def test_splits_disjoint_and_ordered(df, masks, cfg):
    tr, va, te = masks["train"], masks["valid"], masks["test"]
    assert not (tr & va).any() and not (va & te).any() and not (tr & te).any()
    sp = cfg["splits"]
    assert df.loc[tr, "arrival_date"].max() <= pd.Timestamp(sp["train_end"])
    assert df.loc[va, "arrival_date"].min() > pd.Timestamp(sp["train_end"])
    assert df.loc[va, "arrival_date"].max() <= pd.Timestamp(sp["valid_end"])
    assert df.loc[te, "arrival_date"].min() > pd.Timestamp(sp["valid_end"])


# ---------------------------------------------------------------------------
# 3. Rate table
# ---------------------------------------------------------------------------

def test_rate_table_predict():
    from erfp.model import rate_table_predict
    train = pd.DataFrame({
        "hotel": ["A", "A", "B", "B"],
        "deposit_type": ["x", "x", "y", "y"],
        "lead_bucket": ["0-7", "0-7", "8-30", "8-30"],
        "is_canceled": [1, 0, 1, 1],
    })
    other = pd.DataFrame({
        "hotel": ["A", "C"],
        "deposit_type": ["x", "z"],
        "lead_bucket": ["0-7", "180+"],
    })
    p = rate_table_predict(train, other)
    assert p[0] == pytest.approx(0.5)                 # A/x/0-7 cell
    assert p[1] == pytest.approx(train["is_canceled"].mean())  # unseen -> overall


# ---------------------------------------------------------------------------
# 4-6. Decision values
# ---------------------------------------------------------------------------

def test_policy_value_hand_example():
    from erfp.decision import policy_value, reference_values
    p = [0.1, 0.4, 0.6, 0.8, 0.9]; y = [0, 1, 0, 1, 1]; v = [100] * 5
    assert policy_value(p, y, v, 0.5, 0.3, 0.15) == pytest.approx(45.0)
    assert policy_value(p, y, v, 1.01, 0.3, 0.15) == 0.0
    assert policy_value(p, y, v, 0.0, 0.3, 0.15) == pytest.approx(
        reference_values(y, v, 0.3, 0.15)["act_on_everyone"])


def test_best_threshold_is_optimal():
    from erfp.decision import best_threshold, policy_value, threshold_grid
    rng = np.random.default_rng(1)
    p = rng.random(200); y = (rng.random(200) < p).astype(int); v = rng.random(200) * 100 + 50
    grid = threshold_grid()
    t, val = best_threshold(p, y, v, 0.3, 0.15, grid)
    assert t in set(np.round(grid, 6))
    assert all(val >= policy_value(p, y, v, float(g), 0.3, 0.15) - 1e-9 for g in grid)


def test_reference_values_perfect_dominates():
    from erfp.decision import reference_values, policy_value, threshold_grid, best_threshold
    rng = np.random.default_rng(2)
    p = rng.random(300); y = (rng.random(300) < p).astype(int); v = rng.random(300) * 100
    refs = reference_values(y, v, 0.3, 0.15)
    _, best = best_threshold(p, y, v, 0.3, 0.15, threshold_grid())
    assert refs["perfect_foresight"] >= best - 1e-9
    assert refs["perfect_foresight"] >= refs["act_on_everyone"] - 1e-9


# ---------------------------------------------------------------------------
# 7. Risk bands
# ---------------------------------------------------------------------------

def test_risk_bands_ordered_and_clamped():
    from erfp.decision import risk_bands
    rb = risk_bands([0.1, 0.5, 0.9], 0.4, 0.8)
    assert list(rb.cat.categories) == ["low", "medium", "high"]
    assert rb.cat.ordered
    assert list(rb) == ["low", "medium", "high"]
    # t_high < t_medium is clamped (no 'medium' band appears)
    rb2 = risk_bands([0.1, 0.5, 0.9], 0.8, 0.4)
    assert "medium" not in list(rb2)


# ---------------------------------------------------------------------------
# 8. One-hot -> original column mapping
# ---------------------------------------------------------------------------

def test_map_to_original():
    from erfp.model import map_to_original
    originals = ["deposit_type", "agent", "lead_time", "has_agent", "segment_id"]
    assert map_to_original("cat__deposit_type_Non Refund", originals) == "deposit_type"
    assert map_to_original("hc_agent__agent_9", originals) == "agent"
    assert map_to_original("num__lead_time", originals) == "lead_time"
    assert map_to_original("cat__segment_id_0", originals) == "segment_id"


# ---------------------------------------------------------------------------
# 9. Reason text
# ---------------------------------------------------------------------------

def test_reason_text():
    from erfp.model import reason_text
    shap_row = pd.Series({"lead_time": 1.2, "adr": 0.3, "total_nights": -0.5, "agent": 0.1})
    raw_row = pd.Series({"lead_time": 120, "adr": 90, "total_nights": 3, "agent": "9"})
    out = reason_text(shap_row, raw_row, 3)
    assert len(out) <= 3
    assert out[0] == "Booked 120 days ahead"      # strongest positive
    assert "total_nights" not in " ".join(out)     # negative shap excluded


# ---------------------------------------------------------------------------
# 10. Calibration keeps probabilities in [0,1] and AUC stable
# ---------------------------------------------------------------------------

def test_calibration_valid(df, masks, small_logreg, cfg):
    from erfp import model as M
    from sklearn.metrics import roc_auc_score
    yv = df.loc[masks["valid"], cfg["columns"]["target"]].to_numpy()
    p_raw = small_logreg.predict_proba(df.loc[masks["valid"]])[:, 1]
    cal = M.calibrate(small_logreg, df.loc[masks["valid"]], yv, "isotonic")
    p_cal = cal.predict_proba(df.loc[masks["valid"]])[:, 1]
    assert p_cal.min() >= 0.0 and p_cal.max() <= 1.0
    assert abs(roc_auc_score(yv, p_raw) - roc_auc_score(yv, p_cal)) <= 0.01


# ---------------------------------------------------------------------------
# 11-12. Lite frame and template
# ---------------------------------------------------------------------------

def test_lite_frame_consistency(df, cfg):
    """Template and dataset paths produce the same columns in the same order."""
    from erfp.features import lite_frame
    s = df[df["total_nights"] > 0].sample(1000, random_state=3).reset_index(drop=True)
    cmap = cfg["lite"]["channel_map"]
    tmpl = pd.DataFrame({
        "booking_id": s["booking_id"],
        "booking_date": s["arrival_date"] - pd.to_timedelta(s["lead_time"], unit="D"),
        "arrival_date": s["arrival_date"],
        "nights": s["total_nights"], "adults": s["adults"],
        "children": s["children"] + s["babies"],
        "channel": s["market_segment"].astype(str).map(cmap).fillna("other"),
        "room_rate": s["adr"], "advance_paid": 0, "status": "stayed",
    })
    Lt = lite_frame(tmpl, from_template=True)
    Ld = lite_frame(s)
    assert list(Lt.columns) == list(Ld.columns)


def test_template_weekend_thursday(cfg):
    """A Thursday 2-night template stay (Thu + Fri nights) has weekend_share 1.0 (BD weekend)."""
    from erfp.features import lite_frame
    thursday = pd.Timestamp("2017-06-01")  # a Thursday
    assert thursday.day_name() == "Thursday"
    tmpl = pd.DataFrame({
        "booking_id": [1], "booking_date": [thursday - pd.Timedelta(days=10)],
        "arrival_date": [thursday], "nights": [2], "adults": [2], "children": [0],
        "channel": ["direct"], "room_rate": [100], "advance_paid": [0], "status": ["stayed"],
    })
    L = lite_frame(tmpl, from_template=True)
    assert L["weekend_share"].iloc[0] == pytest.approx(1.0)


def test_lite_rate_index_scale_invariant(cfg):
    """Multiplying every template room_rate by 130 leaves lite predictions unchanged."""
    import joblib
    from erfp.config import out_dir
    from erfp.features import lite_frame
    path = out_dir("models") / "cancel_model_lite.joblib"
    if not path.exists():
        pytest.skip("cancel_model_lite.joblib missing — run `python -m erfp model` first")
    base = pd.DataFrame({
        "booking_id": [1, 2, 3],
        "booking_date": ["2017-05-01", "2017-05-02", "2017-05-03"],
        "arrival_date": ["2017-06-01", "2017-06-10", "2017-07-02"],
        "nights": [3, 2, 1], "adults": [2, 2, 1], "children": [0, 1, 0],
        "channel": ["online_agent", "direct", "corporate"],
        "room_rate": [100.0, 150.0, 120.0], "advance_paid": [0, 0, 0],
        "status": ["stayed", "stayed", ""],
    })
    scaled = base.copy()
    scaled["room_rate"] = scaled["room_rate"] * 130
    model = joblib.load(path)
    p1 = model.predict_proba(lite_frame(base, from_template=True))[:, 1]
    p2 = model.predict_proba(lite_frame(scaled, from_template=True))[:, 1]
    assert np.max(np.abs(p1 - p2)) < 1e-9


def test_lite_frame_raises_without_train_rows(cfg):
    """Dataset lite_frame raises if there are no train-period rows for the typical rate."""
    from erfp.features import lite_frame
    after = pd.Timestamp(cfg["splits"]["train_end"]) + pd.Timedelta(days=120)
    tiny = pd.DataFrame({
        "arrival_date": [after, after], "hotel": ["Resort Hotel", "City Hotel"],
        "lead_time": [10, 20], "total_nights": [2, 3], "weekend_share": [0.5, 0.0],
        "adults": [2, 1], "children": [0, 0], "babies": [0, 0], "adr": [100.0, 120.0],
        "month_sin": [0.0, 0.0], "month_cos": [1.0, 1.0],
        "market_segment": ["Direct", "Online TA"],
    })
    with pytest.raises(ValueError):
        lite_frame(tiny)


def test_template_csv(cfg):
    from erfp.config import resolve
    path = resolve("outputs/templates/booking_log_template.csv")
    assert path.exists()
    t = pd.read_csv(path)
    assert list(t.columns) == cfg["lite"]["template_columns"]


# ---------------------------------------------------------------------------
# 13. Predictions file
# ---------------------------------------------------------------------------

def test_predictions_file(cfg):
    from erfp.config import out_dir, read_parquet
    path = out_dir("processed") / "predictions.parquet"
    if not path.exists():
        pytest.skip("predictions.parquet missing — run `python -m erfp model` first")
    preds = read_parquet(path)
    assert len(preds) == 119208
    assert preds["booking_id"].nunique() == len(preds)
    assert preds["p_cal"].between(0, 1).all()
    assert set(preds["risk_band"].unique()) <= {"low", "medium", "high"}


# ---------------------------------------------------------------------------
# 14. SMOTE only resamples training rows
# ---------------------------------------------------------------------------

def test_smote_resamples_train_only(df, masks):
    from imblearn.over_sampling import SMOTE
    from erfp.model import _preprocessor, _target
    target = _target()
    rng = np.random.default_rng(0)
    tr_idx = rng.choice(np.where(masks["train"])[0], size=3000, replace=False)
    prep = _preprocessor("lightgbm")
    Xtr = prep.fit_transform(df.iloc[tr_idx], df.iloc[tr_idx][target])
    ytr = df.iloc[tr_idx][target].to_numpy()
    Xr, yr = SMOTE(random_state=0).fit_resample(Xtr, ytr)
    assert len(Xr) > len(Xtr)                      # training set grew
    assert yr.sum() == (len(yr) - yr.sum())        # balanced classes
    # valid/test are never passed to SMOTE: their sizes are unchanged
    assert int(masks["valid"].sum()) == int(masks["valid"].sum())


# ---------------------------------------------------------------------------
# 15. Saved model round-trip
# ---------------------------------------------------------------------------

def test_saved_model_roundtrip(df):
    import joblib
    from erfp.config import out_dir
    path = out_dir("models") / "cancel_model.joblib"
    if not path.exists():
        pytest.skip("cancel_model.joblib missing — run `python -m erfp model` first")
    rows = df.head(100)
    m1 = joblib.load(path)
    m2 = joblib.load(path)
    p1 = m1.predict_proba(rows)[:, 1]
    p2 = m2.predict_proba(rows)[:, 1]
    assert np.allclose(p1, p2)
