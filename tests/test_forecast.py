"""Tests for the demand-forecast stage (synthetic data or a real-data sample; < 30s)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def cfg():
    from erfp.config import load_config
    return load_config()


@pytest.fixture(scope="session")
def clean_df(cfg):
    from erfp.config import out_dir, read_parquet
    path = out_dir("processed") / "bookings_clean.parquet"
    if not path.exists():
        pytest.skip("bookings_clean.parquet missing — run `python -m erfp prepare` first")
    return read_parquet(path)


def _synthetic_otb(hotel="Resort Hotel", start="2015-08-01", end="2017-08-31",
                   final=100, otb_leads=(7, 30)) -> pd.DataFrame:
    """A simple daily on-the-books frame for one hotel (constant levels)."""
    dates = pd.date_range(start, end, freq="D")
    d = pd.DataFrame({"hotel": hotel, "date": dates, "final": final})
    for L in otb_leads:
        d[f"otb_{L}"] = final - L  # monotone, all-stayed-like
    d["season"] = "peak"
    d["weekday"] = d["date"].dt.day_of_week
    d["year"] = d["date"].dt.year
    return d


# ---------------------------------------------------------------------------
# 1. on_the_books hand example
# ---------------------------------------------------------------------------

def test_on_the_books_hand_example():
    from erfp.forecast import on_the_books
    n = pd.Timestamp("2016-06-15")
    rows = [
        # (booking_date, is_canceled, cancel_date)
        (n - pd.Timedelta(days=20), 0, pd.NaT),                 # A: stays
        (n - pd.Timedelta(days=30), 1, n - pd.Timedelta(days=10)),  # B: cancels 10d before n
        (n - pd.Timedelta(days=30), 1, n - pd.Timedelta(days=3)),   # C: cancels 3d before n
        (n - pd.Timedelta(days=30), 1, n),                      # D: no-show (status == arrival)
    ]
    df = pd.DataFrame({
        "hotel": "Resort Hotel", "arrival_date": n, "total_nights": 1, "adr": 100.0,
        "booking_date": [r[0] for r in rows],
        "is_canceled": [r[1] for r in rows],
        "reservation_status_date": [r[2] for r in rows],
    })
    otb = on_the_books(df, [7, 14])
    row = otb[(otb["hotel"] == "Resort Hotel") & (otb["date"] == n)].iloc[0]
    assert row["final"] == 1       # only A stayed
    assert row["otb_7"] == 3       # A + C + D on the books 7 days out
    assert row["otb_14"] == 4      # A + B + C + D on the books 14 days out


# ---------------------------------------------------------------------------
# 2. otb_0 == final on a real-data sample
# ---------------------------------------------------------------------------

def test_otb_0_equals_final(clean_df):
    from erfp.forecast import on_the_books
    from erfp.occupancy import expand_nights
    sample = clean_df.sample(20000, random_state=0)
    otb = on_the_books(sample, [7])
    stayed = (expand_nights(sample, stayed_only=True)
              .groupby(["hotel", "date"], observed=True).size().rename("stayed").reset_index())
    stayed["date"] = pd.to_datetime(stayed["date"])
    m = otb.merge(stayed, on=["hotel", "date"], how="left").fillna({"stayed": 0})
    assert (m["final"] == m["stayed"]).all()


# ---------------------------------------------------------------------------
# 3. Gross on-the-books is non-increasing in L (no cancellations here;
#    with cancellations subtracted, otb_L need not be monotone)
# ---------------------------------------------------------------------------

def test_gross_otb_monotone_without_cancellations():
    from erfp.forecast import on_the_books
    n = pd.Timestamp("2016-09-10")
    # 30 all-stayed bookings covering n, booked at staggered days before n
    df = pd.DataFrame({
        "hotel": "City Hotel", "arrival_date": n, "total_nights": 1, "adr": 90.0,
        "booking_date": [n - pd.Timedelta(days=d) for d in range(1, 31)],
        "is_canceled": 0, "reservation_status_date": pd.NaT,
    })
    otb = on_the_books(df, [7, 14, 30])
    row = otb[otb["date"] == n].iloc[0]
    assert row["otb_7"] >= row["otb_14"] >= row["otb_30"]


# ---------------------------------------------------------------------------
# 4. seasonal_naive == final 364 days earlier
# ---------------------------------------------------------------------------

def test_seasonal_naive_is_last_year(cfg):
    from erfp.forecast import booking_forecasts
    otb = _synthetic_otb(otb_leads=(7,))
    # make last year's finals distinctive
    otb.loc[otb["date"].dt.year == 2016, "final"] = 123
    bf = booking_forecasts(otb, 7, "2017-03-31", "2017-04-01", "2017-04-30",
                           {"Resort Hotel": 1000})
    lag = cfg["forecast"]["last_year_lag_days"]
    lu = otb.set_index("date")["final"]
    for _, r in bf.iterrows():
        assert r["seasonal_naive"] == lu[r["date"] - pd.Timedelta(days=lag)]


# ---------------------------------------------------------------------------
# 5. multiplicative_pickup uses a ratio of sums: zero otb history -> no inf/nan
# ---------------------------------------------------------------------------

def test_multiplicative_pickup_no_inf():
    from erfp.forecast import booking_forecasts
    otb = _synthetic_otb(otb_leads=(7,))
    otb["otb_7"] = 0            # all history has zero on the books
    bf = booking_forecasts(otb, 7, "2017-03-31", "2017-04-01", "2017-05-31",
                           {"Resort Hotel": 1000})
    v = bf["multiplicative_pickup"].to_numpy()
    assert np.isfinite(v).all()


# ---------------------------------------------------------------------------
# 6. Forecasts clipped to [0, capacity]
# ---------------------------------------------------------------------------

def test_forecasts_clipped(clean_df):
    from erfp.forecast import on_the_books, booking_forecasts, capacity_map
    otb = on_the_books(clean_df, [30])
    cap = capacity_map()
    bf = booking_forecasts(otb, 30, "2017-03-31", "2017-04-01", "2017-08-31", cap)
    for hotel, d in bf.groupby("hotel"):
        for m in ["otb_only", "additive_pickup", "multiplicative_pickup",
                  "seasonal_pickup", "pickup_regression", "seasonal_naive"]:
            vals = d[m].dropna()
            assert (vals >= 0).all() and (vals <= cap[str(hotel)]).all()


# ---------------------------------------------------------------------------
# 7. Additive pickup only uses nights realized on/before the as-of day
# ---------------------------------------------------------------------------

def test_additive_pickup_ignores_future():
    from erfp.forecast import booking_forecasts
    otb = _synthetic_otb(otb_leads=(7,))
    base = otb.copy()
    # Corrupt a FUTURE same-weekday night (after every test as-of day) massively.
    future_night = pd.Timestamp("2017-07-05")   # well after the test window below
    corrupt = otb.copy()
    corrupt.loc[corrupt["date"] == future_night, "final"] = 10000
    end = "2017-04-30"                            # as-of days are <= ~2017-04-23, before future_night
    a = booking_forecasts(base, 7, "2017-03-31", "2017-04-01", end, {"Resort Hotel": 1e9})
    b = booking_forecasts(corrupt, 7, "2017-03-31", "2017-04-01", end, {"Resort Hotel": 1e9})
    assert np.allclose(a["additive_pickup"].to_numpy(), b["additive_pickup"].to_numpy())


# ---------------------------------------------------------------------------
# 8. score hand example
# ---------------------------------------------------------------------------

def test_score_hand_example():
    from erfp.forecast import score
    actual = [10, 20, 30]
    forecast = [12, 18, 33]       # errors +2, -2, +3
    s = score(actual, forecast)
    assert s["mae"] == pytest.approx((2 + 2 + 3) / 3)
    assert s["bias"] == pytest.approx((2 - 2 + 3) / 3)
    assert s["wape"] == pytest.approx(7 / 60)
    assert s["n"] == 3


# ---------------------------------------------------------------------------
# 9. cancel_rate_forecasts with horizon h never uses months later than target - h
# ---------------------------------------------------------------------------

def test_cancel_rate_horizon_respects_cutoff():
    from erfp.forecast import cancel_rate_forecasts
    months = pd.period_range("2016-01", "2016-12", freq="M")
    monthly = pd.DataFrame({
        "hotel": "Resort Hotel",
        "month": [str(m) for m in months],
        "cancel_rate": np.linspace(0.1, 0.6, len(months)),
        "bookings": 100, "mean_p": 0.3,
    })
    out = cancel_rate_forecasts(monthly, [3], {"start": "2016-10", "end": "2016-10"},
                                ["last_month"], 3)
    # target 2016-10, h=3 -> cutoff 2016-07 -> last_month = rate of 2016-07, not 2016-09
    rate = {str(m): r for m, r in zip(months, np.linspace(0.1, 0.6, len(months)))}
    got = out[out["method"] == "last_month"]["forecast"].iloc[0]
    assert got == pytest.approx(rate["2016-07"])
    assert got != pytest.approx(rate["2016-09"])


# ---------------------------------------------------------------------------
# 10. recalibrate properties
# ---------------------------------------------------------------------------

def test_recalibrate_properties():
    from erfp.forecast import recalibrate
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 400)
    groups = pd.Series(np.where(np.arange(400) < 200, "A", "B"))
    target = pd.Series({"A": 0.7, "B": 0.2})
    # weight 0 -> unchanged
    p0 = recalibrate(p, groups, target, 0.0)
    assert np.allclose(p0, p, atol=1e-9)
    # weight 1 -> each group mean equals the target; ranking preserved; values in (0,1)
    p1 = recalibrate(p, groups, target, 1.0)
    for g, t in target.items():
        sel = (groups == g).to_numpy()
        assert p1[sel].mean() == pytest.approx(t, abs=1e-6)
        assert np.array_equal(np.argsort(p[sel]), np.argsort(p1[sel]))
    assert (p1 > 0).all() and (p1 < 1).all()


# ---------------------------------------------------------------------------
# 11. weekly_demand: sum of daily forecasts equals the weekly forecast
# ---------------------------------------------------------------------------

def test_weekly_demand_sums():
    from erfp.forecast import weekly_demand
    dates = pd.date_range("2017-04-01", "2017-04-28", freq="D")
    fc = pd.DataFrame({"hotel": "Resort Hotel", "date": dates,
                       "forecast": np.arange(len(dates), dtype=float)})
    actual = pd.DataFrame({"hotel": "Resort Hotel", "date": dates, "actual": 1.0})
    w = weekly_demand(fc, actual, {"Resort Hotel": 184})
    fc["wk"] = fc["date"] - pd.to_timedelta(fc["date"].dt.day_of_week, unit="D")
    for wk, g in fc.groupby("wk"):
        row = w[w["week_start"] == wk]
        assert row["forecast_room_nights"].iloc[0] == pytest.approx(g["forecast"].sum())


# ---------------------------------------------------------------------------
# 11b. Forward forecast clipped to [0, capacity]
# ---------------------------------------------------------------------------

def test_forward_forecast_clipped():
    from erfp.forecast import forward_forecast
    idx = pd.date_range("2016-01-01", "2017-08-31", freq="D")
    series = pd.Series(np.linspace(50, 400, len(idx)), index=idx)   # trend that would overshoot
    cap = 184
    fwd = forward_forecast(series, "2017-09-01", 13, "holt_winters", capacity=cap)
    daily = fwd[fwd["freq"] == "daily"]
    for c in ["forecast", "lower", "upper"]:
        vals = daily[c].dropna()
        assert (vals >= 0).all() and (vals <= cap).all()


# ---------------------------------------------------------------------------
# 12. The --quick pilot writes only _quick files and leaves full-run outputs untouched
# ---------------------------------------------------------------------------

def test_quick_writes_only_quick_files(cfg):
    from erfp.config import out_dir
    from erfp.pipeline import run_forecast
    tables = out_dir("tables")
    full = tables / "fc_booking_curve.csv"
    before = full.read_bytes() if full.exists() else None
    run_forecast(figures=False, quick=True)
    assert (tables / "fc_booking_curve_quick.csv").exists()
    after = full.read_bytes() if full.exists() else None
    assert before == after        # the non-quick full-run file is untouched
