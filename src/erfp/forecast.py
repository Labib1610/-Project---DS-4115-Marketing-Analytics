"""Demand forecasting: on-the-books, booking curves, pickup and time-series methods,
monthly cancel-rate forecasts, seasonal recalibration, weekly and forward forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _season_map() -> dict[int, str]:
    """Return arrival-month -> season from config.engineered.seasons."""
    out: dict[int, str] = {}
    for season, months in load_config()["engineered"]["seasons"].items():
        for m in months:
            out[int(m)] = str(season)
    return out


def capacity_map() -> dict[str, int]:
    """Return {hotel: capacity rooms} from the prepare stage's capacity sheet."""
    from erfp.config import resolve
    cfg = load_config()
    cap = pd.read_csv(resolve(cfg["paths"]["sheets"]) / "capacity.csv")
    return {str(r["hotel"]): int(r["est_rooms"]) for _, r in cap.iterrows()}


# ---------------------------------------------------------------------------
# On the books
# ---------------------------------------------------------------------------

def on_the_books(df: pd.DataFrame, leads: list[int]) -> pd.DataFrame:
    """Return one row per hotel x night in the occupancy window with final and otb_<L> per lead.

    For night n and lead L the as-of day is n - L. A booking covering night n is on the books
    at the as-of day if it was made by then (booking_date <= n-L) and had not been cancelled by
    then. reservation_status_date is the cancellation date; it is banned as a *model feature*
    (columns.leakage) but is used correctly here to reconstruct what the hotel knew on each past
    day — we count only cancellations dated on or before the as-of day. final(n) = otb_0(n) =
    stayed rooms (a no-show or a booking cancelled on/before the night is not counted).
    """
    from erfp.occupancy import expand_nights
    cfg = load_config()
    win_start = np.datetime64(pd.Timestamp(cfg["occupancy"]["window_start"]), "D")
    win_end = np.datetime64(pd.Timestamp(cfg["occupancy"]["window_end"]), "D")

    src = df[df["total_nights"] > 0].copy()
    src["cancel_date"] = src["reservation_status_date"].where(src["is_canceled"] == 1)
    exp = expand_nights(src, stayed_only=False, extra_cols=["booking_date", "cancel_date"])

    night = exp["date"].to_numpy("datetime64[D]")
    in_win = (night >= win_start) & (night <= win_end)
    exp, night = exp.loc[in_win], night[in_win]
    bdate = exp["booking_date"].to_numpy("datetime64[D]")
    cdate = exp["cancel_date"].to_numpy("datetime64[D]")      # NaT where the booking stayed
    cancelled = ~np.isnat(cdate)

    agg = pd.DataFrame({"hotel": exp["hotel"].to_numpy(), "night": night})
    for L in [0] + list(leads):
        asof = night - np.timedelta64(L, "D")
        on_books = (bdate <= asof) & ~(cancelled & (cdate <= asof))
        agg["final" if L == 0 else f"otb_{L}"] = on_books.astype(int)

    g = agg.groupby(["hotel", "night"], observed=True).sum().reset_index()

    # Complete hotel x night grid so empty nights are explicit zeros
    hotels = sorted(g["hotel"].unique())
    all_nights = pd.date_range(pd.Timestamp(win_start), pd.Timestamp(win_end), freq="D")
    grid = pd.MultiIndex.from_product([hotels, all_nights], names=["hotel", "night"]).to_frame(index=False)
    out = grid.merge(g, on=["hotel", "night"], how="left").fillna(0)

    count_cols = ["final"] + [f"otb_{L}" for L in leads]
    out[count_cols] = out[count_cols].astype(int)
    out = out.rename(columns={"night": "date"})
    smap = _season_map()
    out["season"] = out["date"].dt.month.map(smap).astype(str)
    out["weekday"] = out["date"].dt.day_of_week
    out["year"] = out["date"].dt.year
    _log.info("on_the_books: %d hotel-night rows, leads=%s", len(out), leads)
    return out


def booking_curve(otb: pd.DataFrame, leads: list[int], by: list[str]) -> pd.DataFrame:
    """Return mean otb_L / final (and mean pickup) per lead and group (e.g. hotel, season)."""
    rows = []
    for L in leads:
        d = otb[otb["final"] > 0].copy()
        d["lead"] = L
        d["share"] = d[f"otb_{L}"] / d["final"]
        d["pickup"] = d["final"] - d[f"otb_{L}"]
        rows.append(d[by + ["lead", "share", "pickup"]])
    long = pd.concat(rows, ignore_index=True)
    out = (long.groupby(by + ["lead"], observed=True)
           .agg(mean_share=("share", "mean"), mean_pickup=("pickup", "mean"),
                n=("share", "size"))
           .reset_index())
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(actual, forecast) -> dict:
    """Return MAE, RMSE, WAPE (sum|e|/sum actual), bias (mean e) and n, ignoring missing forecasts."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    ok = ~np.isnan(a) & ~np.isnan(f)
    a, f = a[ok], f[ok]
    if len(a) == 0:
        return {"mae": np.nan, "rmse": np.nan, "wape": np.nan, "bias": np.nan, "n": 0}
    e = f - a
    denom = np.abs(a).sum()
    return {
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "wape": float(np.abs(e).sum() / denom) if denom > 0 else np.nan,
        "bias": float(e.mean()),
        "n": int(len(a)),
    }
