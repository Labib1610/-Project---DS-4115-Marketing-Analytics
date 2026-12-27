"""Price response: demand panels, naive vs within-week fixed-effects elasticities, robustness,
the price-cancellation link, break-even elasticity, capacity slack, discount scenarios,
value-add packages and a pricing rule per hotel x season."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _month_season_map(cfg: dict) -> dict[int, str]:
    """Return month -> season from config.engineered.seasons."""
    out: dict[int, str] = {}
    for season, months in cfg["engineered"]["seasons"].items():
        for m in months:
            out[int(m)] = str(season)
    return out


def _fit_fe(panel: pd.DataFrame, lhs: str = "lq", rhs: str = "lp") -> dict:
    """Fit lhs ~ rhs | hotel_week + hotel_dimension clustered by hotel_week; return the slope, SE, CI,
    cell count and week count."""
    import pyfixest as pf
    d = panel.copy()
    d["hotel_week"] = d["hotel"].astype(str) + "|" + d["week"].astype(str)
    d["hotel_dimension"] = d["hotel"].astype(str) + "|" + d["dimension"].astype(str)
    m = pf.feols(f"{lhs} ~ {rhs} | hotel_week + hotel_dimension", data=d,
                 vcov={"CRV1": "hotel_week"})
    ci = m.confint().loc[rhs]
    return {"elasticity": float(m.coef()[rhs]), "se": float(m.se()[rhs]),
            "lo": float(ci.iloc[0]), "hi": float(ci.iloc[1]),
            "n_cells": int(len(d)), "n_weeks": int(d["week"].nunique())}


def _dimension_panel(sample: pd.DataFrame, dim_col: str, min_cell: int) -> pd.DataFrame:
    """Hotel x dimension x week demand panel with a 'dimension' column and the week's season."""
    panel = demand_panel(sample, ["hotel", dim_col, "week"], min_cell)
    panel = panel.rename(columns={dim_col: "dimension"})
    season = sample.drop_duplicates("week").set_index("week")["season"]
    panel["season"] = panel["week"].map(season).astype(str)
    return panel


# ---------------------------------------------------------------------------
# Sample and panels
# ---------------------------------------------------------------------------

def pricing_sample(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return bookings after the sample filters, with week (Monday start), week_of_year, month, year
    and the season of the week's Monday."""
    p = cfg["pricing"]["sample"]
    out = df
    if p["exclude_duplicates"]:
        out = out[out["is_duplicate_row"] == 0]
    out = out[~out["deposit_type"].astype(str).isin(p["exclude_deposit_types"])]
    out = out[out["adr"] >= p["min_adr"]]
    out = out[out["total_nights"] >= p["min_nights"]].copy()
    week = out["arrival_date"].dt.to_period(cfg["pricing"]["week"]["freq"]).dt.start_time
    out["week"] = week
    out["week_of_year"] = week.dt.isocalendar()["week"].astype(int).to_numpy()
    out["month"] = week.dt.month.astype(int)
    out["year"] = week.dt.year.astype(int)
    out["season"] = out["month"].map(_month_season_map(cfg)).astype(str)
    _log.info("pricing_sample: %d bookings after filters", len(out))
    return out.reset_index(drop=True)


def demand_panel(sample: pd.DataFrame, keys: list[str], min_cell: int) -> pd.DataFrame:
    """Aggregate to cells: Q = room-nights, P = mean ADR, n = bookings; keep cells with n >= min_cell;
    add lq = log Q and lp = log P."""
    panel = (sample.groupby(keys, observed=True)
             .agg(Q=("total_nights", "sum"), P=("adr", "mean"), n=("adr", "size"))
             .reset_index())
    panel = panel[panel["n"] >= min_cell].copy()
    panel["lq"] = np.log(panel["Q"])
    panel["lp"] = np.log(panel["P"])
    return panel


# ---------------------------------------------------------------------------
# Elasticities
# ---------------------------------------------------------------------------

def naive_elasticities(panel_hw: pd.DataFrame, models: list[dict]) -> pd.DataFrame:
    """Fit each naive formula on the hotel x week panel (statsmodels OLS, HC1 SEs); return name,
    elasticity, SE, CI and n."""
    rows = []
    for m in models:
        res = smf.ols(m["formula"], data=panel_hw).fit(cov_type="HC1")
        ci = res.conf_int().loc["lp"]
        rows.append({"name": m["name"], "elasticity": float(res.params["lp"]),
                     "se": float(res.bse["lp"]), "lo": float(ci[0]), "hi": float(ci[1]),
                     "n": int(res.nobs)})
    return pd.DataFrame(rows)


def panel_elasticity(panel: pd.DataFrame, by_hotel: bool, by_season: bool) -> pd.DataFrame:
    """lq ~ lp | hotel_week + hotel_dimension, clustered by hotel_week; overall, per hotel and per
    hotel x season. Return scope, hotel, season, elasticity, SE, CI, n cells and n weeks."""
    rows = []

    def add(scope, hotel, season, sub):
        if sub["week"].nunique() < 2 or sub["dimension"].nunique() < 2:
            return
        try:
            r = _fit_fe(sub)
            r.update({"scope": scope, "hotel": hotel, "season": season})
            rows.append(r)
        except Exception as exc:                 # noqa: BLE001 - report, do not crash the stage
            _log.warning("panel_elasticity failed for %s: %s", scope, exc)

    add("overall", None, None, panel)
    if by_hotel:
        for h in sorted(panel["hotel"].unique()):
            add(h, h, None, panel[panel["hotel"] == h])
    if by_season:
        for h in sorted(panel["hotel"].unique()):
            for s in sorted(panel["season"].unique()):
                add(f"{h} / {s}", h, s, panel[(panel["hotel"] == h) & (panel["season"] == s)])
    cols = ["scope", "hotel", "season", "elasticity", "se", "lo", "hi", "n_cells", "n_weeks"]
    return pd.DataFrame(rows)[cols]


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

def _placebo_next_week(panel: pd.DataFrame) -> dict:
    """Elasticity of this week's bookings on next week's own price (same hotel x dimension)."""
    nxt = (panel[["hotel", "dimension", "week", "lp"]]
           .assign(week=lambda d: d["week"] - pd.Timedelta(days=7))
           .rename(columns={"lp": "lp_next"}))
    d = panel.merge(nxt, on=["hotel", "dimension", "week"], how="inner")
    return _fit_fe(d, lhs="lq", rhs="lp_next")


def robustness(sample: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Resort and City: elasticity for each min_cell in the grid; a placebo with next week's own
    price (should be ~0); and the market-segment panel. Report failures as NaN rows."""
    rp, pc = cfg["pricing"]["robustness"], cfg["pricing"]["panel"]
    hotels = ["Resort Hotel", "City Hotel"]
    rows = []

    def slim(r):
        return {"elasticity": r["elasticity"], "se": r["se"], "lo": r["lo"], "hi": r["hi"],
                "n_cells": r["n_cells"], "n_weeks": r["n_weeks"]}

    for h in hotels:
        hs = sample[sample["hotel"] == h]
        for mc in rp["min_cell_grid"]:
            try:
                rows.append({"check": "min_cell", "hotel": h, "param": mc,
                             **slim(_fit_fe(_dimension_panel(hs, pc["dimension"], mc)))})
            except Exception as exc:              # noqa: BLE001
                _log.warning("robustness min_cell=%s %s failed: %s", mc, h, exc)
                rows.append({"check": "min_cell", "hotel": h, "param": mc})
        if rp["placebo_next_week_price"]:
            try:
                rows.append({"check": "placebo_next_week", "hotel": h, "param": np.nan,
                             **slim(_placebo_next_week(
                                 _dimension_panel(hs, pc["dimension"], pc["min_cell_bookings"])))})
            except Exception as exc:              # noqa: BLE001
                _log.warning("placebo %s failed: %s", h, exc)
                rows.append({"check": "placebo_next_week", "hotel": h, "param": np.nan})
        if rp["market_segment_panel"]:
            try:
                rows.append({"check": "market_segment", "hotel": h, "param": np.nan,
                             **slim(_fit_fe(_dimension_panel(hs, "market_segment",
                                                             pc["min_cell_bookings"])))})
            except Exception as exc:              # noqa: BLE001
                _log.warning("market_segment %s failed: %s", h, exc)
                rows.append({"check": "market_segment", "hotel": h, "param": np.nan})
    if rp["market_segment_panel"]:                # pooled across hotels (prices still follow demand)
        try:
            rows.append({"check": "market_segment", "hotel": "overall", "param": np.nan,
                         **slim(_fit_fe(_dimension_panel(sample, "market_segment",
                                                         pc["min_cell_bookings"])))})
        except Exception as exc:                  # noqa: BLE001
            _log.warning("market_segment overall failed: %s", exc)
            rows.append({"check": "market_segment", "hotel": "overall", "param": np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Price and cancellation
# ---------------------------------------------------------------------------

def price_cancel_effect(sample: pd.DataFrame, cfg: dict) -> dict:
    """Linear probability model is_canceled ~ rel_price + controls | FE, clustered by cell, where
    rel_price = log ADR minus the mean log ADR of the hotel x week x room-type cell. Return the
    coefficient, SE, the effect of paying report_price_change above the going rate, and binned means."""
    import pyfixest as pf
    pcc = cfg["pricing"]["price_cancel"]
    d = sample.copy()
    d["log_adr"] = np.log(d["adr"])
    d["cell"] = (d["hotel"].astype(str) + "|" + d["week"].astype(str) + "|"
                 + d["reserved_room_type"].astype(str))
    d["rel_price"] = d["log_adr"] - d.groupby("cell", observed=True)["log_adr"].transform("mean")
    d["log_lead_time"] = np.log1p(d["lead_time"])
    fe = " + ".join(["cell" if f == "cell" else f for f in pcc["fixed_effects"]])
    controls = " + ".join(c for c in pcc["controls"])
    m = pf.feols(f"is_canceled ~ rel_price + {controls} | {fe}", data=d, vcov={"CRV1": "cell"})
    coef, se = float(m.coef()["rel_price"]), float(m.se()["rel_price"])
    change = pcc["report_price_change"]
    effect_points = coef * np.log1p(change) * 100
    edges = np.linspace(-0.5, 0.5, 11)
    grp = d.groupby(pd.cut(d["rel_price"], bins=edges), observed=True)["is_canceled"].agg(
        mean_cancel="mean", n="size")
    binned = pd.DataFrame({"rel_price_mid": [float(iv.mid) for iv in grp.index],
                           "mean_cancel": grp["mean_cancel"].to_numpy(),
                           "n": grp["n"].to_numpy()})
    return {"coef": coef, "se": se, "effect_points": float(effect_points),
            "report_price_change": change, "binned": binned}


# ---------------------------------------------------------------------------
# Economics
# ---------------------------------------------------------------------------

def break_even_elasticity(discount: float, cost_share: float) -> float:
    """Elasticity at which a discount leaves profit unchanged with constant elasticity:
    (1-d)^e * ((1-d) - c) = 1 - c  =>  e* = ln((1-c)/((1-d)-c)) / ln(1-d)."""
    d, c = float(discount), float(cost_share)
    return float(np.log((1 - c) / ((1 - d) - c)) / np.log(1 - d))


def weekly_occupancy(occ_nightly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Aggregate the nightly occupancy table to weekly mean occupied rooms per hotel, with season."""
    d = occ_nightly.copy()
    d["week"] = d["date"].dt.to_period(cfg["pricing"]["week"]["freq"]).dt.start_time
    wk = (d.groupby(["hotel", "week"], observed=True)["rooms_stayed"].mean()
          .reset_index().rename(columns={"rooms_stayed": "rooms"}))
    wk["season"] = wk["week"].dt.month.map(_month_season_map(cfg)).astype(str)
    return wk


def capacity_slack(occupancy_weekly: pd.DataFrame, capacity: dict, threshold: float) -> pd.DataFrame:
    """Per hotel x season: median and 90th-percentile weekly occupancy, share of weeks at or above
    threshold, and whether capacity binds (median at or above threshold)."""
    d = occupancy_weekly.copy()
    d["occupancy"] = d["rooms"] / d["hotel"].astype(str).map(capacity)
    rows = []
    for (h, s), g in d.groupby(["hotel", "season"], observed=True):
        rows.append({"hotel": h, "season": s,
                     "median_occupancy": float(g["occupancy"].median()),
                     "p90_occupancy": float(g["occupancy"].quantile(0.9)),
                     "share_weeks_at_cap": float((g["occupancy"] >= threshold).mean()),
                     "binds": bool(g["occupancy"].median() >= threshold)})
    return pd.DataFrame(rows)


def baseline_weekly(sample: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per hotel x season: mean weekly room-nights (Q) and mean ADR in the baseline year."""
    year = cfg["pricing"]["economics"]["baseline_year"]
    s = sample[sample["year"] == year]
    cell = (s.groupby(["hotel", "season", "week"], observed=True)
            .agg(Q=("total_nights", "sum"), adr=("adr", "mean")).reset_index())
    return (cell.groupby(["hotel", "season"], observed=True)
            .agg(Q=("Q", "mean"), adr=("adr", "mean")).reset_index())


def discount_scenarios(weekly: pd.DataFrame, capacity: dict, discounts, elasticities,
                       cost_share: float) -> pd.DataFrame:
    """Per hotel x season x discount x elasticity: room-nights after = min(Q (1-d)^e, capacity
    room-nights); revenue and profit change vs no discount (profit per room-night = ADR(1-d) - c ADR0).

    `elasticities` is either a flat list of (label, value) applied to every hotel, or a dict mapping
    each hotel to its own list (so each hotel uses its own within-week estimate and CI)."""
    rows = []
    for _, w in weekly.iterrows():
        h = str(w["hotel"])
        cap_rn = capacity[h] * 7
        q0, adr0 = float(w["Q"]), float(w["adr"])
        rev0, prof0 = q0 * adr0, q0 * adr0 * (1 - cost_share)
        hotel_els = elasticities[h] if isinstance(elasticities, dict) else elasticities
        for d in discounts:
            for label, e in hotel_els:
                q_raw = q0 * (1 - d) ** e
                q = min(q_raw, cap_rn)
                rev = q * adr0 * (1 - d)
                prof = q * (adr0 * (1 - d) - cost_share * adr0)
                rows.append({
                    "hotel": h, "season": w["season"], "discount": d,
                    "elasticity_label": label, "elasticity": e,
                    "room_nights_after": q, "at_capacity": bool(q_raw > cap_rn),
                    "revenue_change_pct": rev / rev0 - 1 if rev0 else np.nan,
                    "profit_change_pct": prof / prof0 - 1 if prof0 else np.nan})
    return pd.DataFrame(rows)


def package_vs_discount(value_share: float, cost_share_of_value: float, cost_share: float,
                        elasticity: float) -> pd.DataFrame:
    """Same perceived value to the guest, so the same demand response is assumed. Compare profit per
    baseline room-night (in units of baseline ADR): no action vs a price cut of value_share vs a
    package that costs the hotel cost_share_of_value x value_share."""
    m = (1 - value_share) ** elasticity
    rows = [
        {"option": "no_action", "demand_multiplier": 1.0,
         "profit_per_rn": 1 - cost_share, "elasticity": elasticity},
        {"option": "discount", "demand_multiplier": m,
         "profit_per_rn": m * ((1 - value_share) - cost_share), "elasticity": elasticity},
        {"option": "package", "demand_multiplier": m,
         "profit_per_rn": m * (1 - cost_share - cost_share_of_value * value_share),
         "elasticity": elasticity},
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pricing rules
# ---------------------------------------------------------------------------

def pricing_rules(slack: pd.DataFrame, estimates: pd.DataFrame, break_even: pd.DataFrame,
                  cfg: dict) -> pd.DataFrame:
    """One row per hotel x season with a rule and a reason (capacity binds / not identified /
    a discount up to X% can pay / sell packages instead)."""
    econ = cfg["pricing"]["economics"]
    cs = econ["cost_share_of_adr"]
    be = {d: break_even_elasticity(d, cs) for d in econ["discounts"]}
    rows = []
    for _, sl in slack.iterrows():
        h, s = sl["hotel"], sl["season"]
        est = estimates[(estimates["hotel"] == h) & (estimates["season"] == s)]
        e = float(est["elasticity"].iloc[0]) if len(est) else np.nan
        lo = float(est["lo"].iloc[0]) if len(est) else np.nan
        hi = float(est["hi"].iloc[0]) if len(est) else np.nan
        ci_note = (" (its CI includes 0)" if (not np.isnan(lo) and not np.isnan(hi)
                                              and lo < 0 < hi) else "")
        if sl["binds"]:
            rule = "Hold price: no spare rooms; never discount"
            reason = (f"median weekly occupancy {sl['median_occupancy']:.0%} is at or above the "
                      f"binding threshold; a discount cannot sell extra rooms")
        elif not len(est) or np.isnan(e) or e >= 0:
            rule = "No evidence a discount fills rooms; use packages; test with an A/B test first"
            reason = "the within-week elasticity is not identified (>= 0 or not estimable)"
        else:
            # Conservative: only claim a discount pays if even the least-responsive (inelastic, CI
            # upper) end clears break-even. If only the elastic (CI lower) end clears it, it is
            # merely possible, not established.
            hi_payers = [d for d in econ["discounts"] if hi <= be[d]]
            lo_payers = [d for d in econ["discounts"] if lo <= be[d]]
            if hi_payers:
                x = max(hi_payers)
                rule = f"A discount up to {x:.0%} can pay; test it first"
                reason = (f"even the least-responsive end of the CI ({hi:.2f}) is beyond the "
                          f"break-even elasticity ({be[x]:.2f}) for a {x:.0%} cut")
            elif lo_payers:
                rule = ("Uncertain: keep the price and sell packages by default; A/B test a small "
                        "(10%) off-season discount against a package before any wider discount")
                reason = (f"only the elastic end of the CI ({lo:.2f}) is beyond break-even "
                          f"({be[max(lo_payers)]:.2f}); the estimate{ci_note} is too uncertain to act on")
            else:
                rule = "Do not cut price; sell value-add packages instead"
                reason = (f"even the elastic end of the CI ({lo:.2f}) is short of the break-even "
                          f"elasticity (about {be[econ['discounts'][0]]:.2f}){ci_note}")
        rows.append({"hotel": h, "season": s, "elasticity": e, "lo": lo, "hi": hi,
                     "binds": bool(sl["binds"]), "rule": rule, "reason": reason})
    return pd.DataFrame(rows)
