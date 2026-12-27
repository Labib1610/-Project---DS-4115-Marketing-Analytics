"""Tests for the pricing stage (synthetic data / small samples; < 30s)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from erfp import pricing as PR


@pytest.fixture(scope="session")
def cfg():
    from erfp.config import load_config
    return load_config()


# ---------------------------------------------------------------------------
# 1. pricing_sample filters and the week's season
# ---------------------------------------------------------------------------

def test_pricing_sample_filters(cfg):
    df = pd.DataFrame({
        "hotel": ["Resort Hotel"] * 5,
        "arrival_date": pd.to_datetime(["2016-07-06"] * 5),   # a Wednesday (week Monday 2016-07-04)
        "adr": [100.0, 100.0, 0.0, 100.0, 100.0],
        "total_nights": [3, 3, 3, 0, 3],
        "is_duplicate_row": [0, 0, 0, 0, 1],
        "deposit_type": ["No Deposit", "Non Refund", "No Deposit", "No Deposit", "No Deposit"],
    })
    s = PR.pricing_sample(df, cfg)
    assert len(s) == 1                                        # dup, Non-Refund, ADR 0 and 0-night dropped
    monday = s["week"].iloc[0]
    assert monday.dayofweek == 0                             # week starts Monday
    smap = {int(m): season for season, months in cfg["engineered"]["seasons"].items() for m in months}
    assert s["season"].iloc[0] == smap[monday.month]         # season = season of the week's Monday


# ---------------------------------------------------------------------------
# 2. demand_panel sums room-nights, averages ADR, drops small cells
# ---------------------------------------------------------------------------

def test_demand_panel():
    df = pd.DataFrame({
        "hotel": ["H"] * 5,
        "reserved_room_type": ["A", "A", "A", "B", "B"],
        "week": pd.to_datetime(["2016-01-04"] * 5),
        "total_nights": [1, 2, 3, 4, 5],
        "adr": [100.0, 200.0, 300.0, 50.0, 70.0],
    })
    panel = PR.demand_panel(df, ["hotel", "reserved_room_type", "week"], min_cell=3)
    assert set(panel["reserved_room_type"]) == {"A"}          # B has n=2 < 3, dropped
    a = panel.iloc[0]
    assert a["Q"] == 6 and a["n"] == 3 and a["P"] == pytest.approx(200.0)
    assert a["lq"] == pytest.approx(np.log(6)) and a["lp"] == pytest.approx(np.log(200.0))


# ---------------------------------------------------------------------------
# 3. panel_elasticity recovers a known within-week elasticity
# ---------------------------------------------------------------------------

def test_panel_recovers_elasticity():
    rng = np.random.default_rng(0)
    n_wk, n_rt = 40, 6
    weeks = pd.date_range("2016-01-04", periods=n_wk, freq="7D")
    wfe, rfe = rng.normal(0, 1, n_wk), rng.normal(0, 1, n_rt)
    rows = []
    for w in range(n_wk):
        for r in range(n_rt):
            eps = rng.normal(0, 0.3)
            lp = wfe[w] + rfe[r] + eps
            lq = -0.8 * lp + 1.5 * wfe[w] + 0.7 * rfe[r] + rng.normal(0, 0.05)
            rows.append({"hotel": "H", "week": weeks[w], "dimension": f"rt{r}",
                         "season": "peak", "lp": lp, "lq": lq})
    panel = pd.DataFrame(rows)
    out = PR.panel_elasticity(panel, by_hotel=False, by_season=False)
    assert abs(out.loc[out["scope"] == "overall", "elasticity"].iloc[0] - (-0.8)) <= 0.1


# ---------------------------------------------------------------------------
# 4. Naive positive, within-week panel negative, when price follows demand
# ---------------------------------------------------------------------------

def test_naive_positive_panel_negative():
    rng = np.random.default_rng(1)
    n_wk, n_rt = 50, 5
    weeks = pd.date_range("2016-01-04", periods=n_wk, freq="7D")
    u = rng.normal(0, 1, n_wk)                                # weekly demand shock
    pw = 4 + 0.6 * u                                          # price follows demand
    rows = []
    for w in range(n_wk):
        for r in range(n_rt):
            eps = rng.normal(0, 0.1)
            lp = pw[w] + 0.15 * r + eps
            lq = 2.0 * u[w] - 0.8 * (0.15 * r + eps) + rng.normal(0, 0.05) + 5
            rows.append({"hotel": "H", "week": weeks[w], "dimension": f"rt{r}",
                         "season": "peak", "lp": lp, "lq": lq, "P": np.exp(lp), "Q": np.exp(lq)})
    cells = pd.DataFrame(rows)
    hw = (cells.groupby("week").agg(Q=("Q", "sum"), P=("P", "mean")).reset_index())
    hw["hotel"] = "H"
    hw["lq"], hw["lp"] = np.log(hw["Q"]), np.log(hw["P"])
    naive = PR.naive_elasticities(hw, [{"name": "pooled", "formula": "lq ~ lp"}])
    panel = PR.panel_elasticity(cells, by_hotel=False, by_season=False)
    assert naive["elasticity"].iloc[0] > 0
    assert panel.loc[panel["scope"] == "overall", "elasticity"].iloc[0] < 0


# ---------------------------------------------------------------------------
# 5. break-even elasticity
# ---------------------------------------------------------------------------

def test_break_even():
    assert abs(PR.break_even_elasticity(0.10, 0.25) - (-1.36)) <= 0.01
    assert abs(PR.break_even_elasticity(0.20, 0.25) - (-1.39)) <= 0.01


# ---------------------------------------------------------------------------
# 6. discount_scenarios respects capacity; e=0 => revenue falls by exactly d
# ---------------------------------------------------------------------------

def test_discount_scenarios():
    weekly = pd.DataFrame([{"hotel": "H", "season": "peak", "Q": 100.0, "adr": 120.0}])
    cap = {"H": 200}                                          # 200*7 = 1400 room-nights/week >> 100
    ds = PR.discount_scenarios(weekly, cap, [0.1, 0.2], [("e0", 0.0)], cost_share=0.25)
    assert (ds["room_nights_after"] <= cap["H"] * 7 + 1e-9).all()
    for d in (0.1, 0.2):
        chg = ds.loc[ds["discount"] == d, "revenue_change_pct"].iloc[0]
        assert chg == pytest.approx(-d, abs=1e-9)


# ---------------------------------------------------------------------------
# 7. package beats discount at any elasticity when cost_share_of_value < 1
# ---------------------------------------------------------------------------

def test_package_beats_discount():
    for e in (-0.3, -0.8, -1.5, -2.0):
        pvd = PR.package_vs_discount(0.10, 0.40, 0.25, e).set_index("option")
        assert pvd.loc["package", "profit_per_rn"] > pvd.loc["discount", "profit_per_rn"]


# ---------------------------------------------------------------------------
# 8. pricing_rules: binding capacity -> Hold; positive elasticity -> not identified
# ---------------------------------------------------------------------------

def test_pricing_rules(cfg):
    slack = pd.DataFrame([
        {"hotel": "H", "season": "peak", "median_occupancy": 0.95, "p90_occupancy": 0.99,
         "share_weeks_at_cap": 0.8, "binds": True},
        {"hotel": "H", "season": "off", "median_occupancy": 0.5, "p90_occupancy": 0.7,
         "share_weeks_at_cap": 0.0, "binds": False},
    ])
    estimates = pd.DataFrame([
        {"scope": "H / peak", "hotel": "H", "season": "peak", "elasticity": -0.5,
         "se": 0.2, "lo": -0.9, "hi": -0.1, "n_cells": 50, "n_weeks": 20},
        {"scope": "H / off", "hotel": "H", "season": "off", "elasticity": 0.3,
         "se": 0.2, "lo": -0.1, "hi": 0.7, "n_cells": 50, "n_weeks": 20},
    ])
    econ = cfg["pricing"]["economics"]
    be = pd.DataFrame([{"discount": d, "cost_share": 0.25,
                        "break_even": PR.break_even_elasticity(d, 0.25)} for d in econ["discounts"]])
    rules = PR.pricing_rules(slack, estimates, be, cfg).set_index("season")
    assert rules.loc["peak", "rule"].startswith("Hold price")
    assert "No evidence" in rules.loc["off", "rule"]


def test_pricing_rules_ci_branches(cfg):
    """With spare capacity: inelastic CI end beyond break-even -> can pay; only elastic end -> uncertain;
    neither -> do not cut."""
    econ = cfg["pricing"]["economics"]
    be = pd.DataFrame([{"discount": d, "cost_share": 0.25,
                        "break_even": PR.break_even_elasticity(d, 0.25)} for d in econ["discounts"]])
    seasons = {
        "canpay": (-1.75, -2.0, -1.5),    # inelastic (hi) end -1.5 beyond break-even -> can pay
        "uncertain": (-0.74, -1.70, 0.23),  # only elastic (lo) end crosses; CI includes 0 -> uncertain
        "nocut": (-0.5, -0.9, -0.1),      # neither end crosses -> do not cut
    }
    slack = pd.DataFrame([{"hotel": "H", "season": s, "median_occupancy": 0.5, "p90_occupancy": 0.7,
                           "share_weeks_at_cap": 0.0, "binds": False} for s in seasons])
    estimates = pd.DataFrame([{"scope": f"H / {s}", "hotel": "H", "season": s, "elasticity": e,
                               "se": 0.2, "lo": lo, "hi": hi, "n_cells": 50, "n_weeks": 20}
                              for s, (e, lo, hi) in seasons.items()])
    rules = PR.pricing_rules(slack, estimates, be, cfg).set_index("season")
    assert rules.loc["canpay", "rule"].startswith("A discount up to")
    assert rules.loc["uncertain", "rule"].startswith("Uncertain")
    assert "includes 0" in rules.loc["uncertain", "reason"]
    assert rules.loc["nocut", "rule"].startswith("Do not cut price")


# ---------------------------------------------------------------------------
# 9. price_cancel_effect recovers a known coefficient
# ---------------------------------------------------------------------------

def test_price_cancel_recovers_coef(cfg):
    rng = np.random.default_rng(2)
    rows = []
    for c in range(40):
        seg, cust = rng.choice(["A", "B"]), rng.choice(["X", "Y"])
        wk = pd.Timestamp("2016-01-04") + pd.Timedelta(weeks=c % 20)
        cm = rng.normal(4.0, 0.3)
        for _ in range(10):
            la = cm + rng.normal(0, 0.25)
            rows.append({"hotel": "H", "week": wk, "reserved_room_type": ["A", "B", "C"][c % 3],
                         "adr": float(np.exp(la)), "lead_time": rng.integers(0, 100),
                         "total_nights": rng.integers(1, 5), "adults": 2, "children": 0,
                         "market_segment": seg, "customer_type": cust})
    d = pd.DataFrame(rows)
    d["_rel"] = (np.log(d["adr"])
                 - np.log(d["adr"]).groupby(d["hotel"].astype(str) + "|" + d["week"].astype(str)
                                            + "|" + d["reserved_room_type"]).transform("mean"))
    d["is_canceled"] = 0.3 + 0.3 * d["_rel"] + rng.normal(0, 0.002, len(d))
    out = PR.price_cancel_effect(d.drop(columns="_rel"), cfg)
    assert abs(out["coef"] - 0.3) <= 0.01


# ---------------------------------------------------------------------------
# 10. --quick pilot writes only _quick files
# ---------------------------------------------------------------------------

def test_quick_writes_only_quick_files():
    from erfp.config import out_dir
    from erfp import pipeline
    for f in ("bookings_clean.parquet", "occupancy_nightly.parquet"):
        if not (out_dir("processed") / f).exists():
            pytest.skip("inputs missing — run prepare first")
    tables = out_dir("tables")
    full = tables / "pr_sample.csv"
    before = full.read_bytes() if full.exists() else None
    pipeline.run_pricing(figures=False, quick=True)
    assert (tables / "pr_sample_quick.csv").exists()
    assert (full.read_bytes() if full.exists() else None) == before     # non-quick file untouched
