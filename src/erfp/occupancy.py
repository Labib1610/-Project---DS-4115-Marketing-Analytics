"""Nightly occupancy expansion and capacity estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from erfp.config import get_logger, load_config

_log = get_logger(__name__)


def expand_nights(
    df: pd.DataFrame, stayed_only: bool = False, extra_cols: list[str] | None = None
) -> pd.DataFrame:
    """Expand each booking into one row per night; vectorised via np.repeat.

    extra_cols carries additional per-booking columns through to each night row.
    """
    extra_cols = extra_cols or []
    if stayed_only:
        src = df[df["is_canceled"] == 0].copy()
    else:
        src = df.copy()

    src = src[src["total_nights"] > 0].reset_index(drop=True)
    if len(src) == 0:
        return pd.DataFrame(columns=["hotel", "date", "adr", "is_canceled"] + list(extra_cols))

    nights = src["total_nights"].to_numpy()
    total = int(nights.sum())

    idx_rep = np.repeat(src.index.to_numpy(), nights)
    starts = np.concatenate([[0], nights[:-1].cumsum()])
    offsets = np.arange(total) - np.repeat(starts, nights)

    base_dates = src["arrival_date"].to_numpy(dtype="datetime64[D]")
    dates = base_dates[idx_rep] + offsets.astype("timedelta64[D]")

    data = {
        "hotel": src["hotel"].to_numpy()[idx_rep],
        "date": dates,
        "adr": src["adr"].to_numpy()[idx_rep],
        "is_canceled": src["is_canceled"].to_numpy()[idx_rep],
    }
    for col in extra_cols:
        data[col] = src[col].to_numpy()[idx_rep]
    result = pd.DataFrame(data)
    _log.info("expand_nights: %d booking-nights (stayed_only=%s)", len(result), stayed_only)
    return result


def nightly_occupancy(df: pd.DataFrame) -> pd.DataFrame:
    """Return rooms_booked, rooms_stayed, revenue_stayed per hotel per date."""
    cfg = load_config()
    occ_cfg = cfg["occupancy"]
    win_start = pd.Timestamp(occ_cfg["window_start"])
    win_end = pd.Timestamp(occ_cfg["window_end"])

    # Build complete date range per hotel
    all_dates = pd.date_range(win_start, win_end, freq="D")
    hotels = df["hotel"].cat.categories.tolist() if hasattr(df["hotel"], "cat") else df["hotel"].unique().tolist()

    full_index = pd.MultiIndex.from_product([hotels, all_dates], names=["hotel", "date"])
    base = pd.DataFrame(index=full_index).reset_index()

    # Booked nights (all bookings)
    exp_all = expand_nights(df, stayed_only=False)
    exp_all = exp_all[
        (exp_all["date"] >= win_start) & (exp_all["date"] <= win_end)
    ]
    booked = (
        exp_all.groupby(["hotel", "date"], observed=True)
        .size()
        .rename("rooms_booked")
        .reset_index()
    )

    # Stayed nights (non-cancelled)
    exp_stayed = expand_nights(df, stayed_only=True)
    exp_stayed = exp_stayed[
        (exp_stayed["date"] >= win_start) & (exp_stayed["date"] <= win_end)
    ]
    stayed_grp = exp_stayed.groupby(["hotel", "date"], observed=True)
    stayed = stayed_grp.agg(
        rooms_stayed=("adr", "count"),
        revenue_stayed=("adr", "sum"),
    ).reset_index()

    result = (
        base
        .merge(booked, on=["hotel", "date"], how="left")
        .merge(stayed, on=["hotel", "date"], how="left")
        .fillna({"rooms_booked": 0, "rooms_stayed": 0, "revenue_stayed": 0.0})
    )
    result["rooms_booked"] = result["rooms_booked"].astype(int)
    result["rooms_stayed"] = result["rooms_stayed"].astype(int)
    result["date"] = pd.to_datetime(result["date"])

    _log.info("nightly_occupancy: %d hotel-day rows", len(result))
    return result


def estimate_capacity(occ: pd.DataFrame) -> pd.DataFrame:
    """Estimate room capacity per hotel as a high quantile of rooms_stayed."""
    cfg = load_config()
    q = cfg["occupancy"]["capacity_quantile"]
    rows = []
    for hotel, grp in occ.groupby("hotel", observed=True):
        est = int(round(grp["rooms_stayed"].quantile(q)))
        rows.append({
            "hotel": hotel,
            "est_rooms": est,
            "quantile": q,
            "max_rooms": int(grp["rooms_stayed"].max()),
        })
    cap = pd.DataFrame(rows)
    _log.info("Capacity estimates:\n%s", cap.to_string(index=False))
    return cap


def monthly_occupancy(occ: pd.DataFrame) -> pd.DataFrame:
    """Aggregate nightly occupancy to monthly; Sheets format (B4)."""
    occ = occ.copy()
    occ["year"] = occ["date"].dt.year
    occ["year_month"] = occ["date"].dt.to_period("M").astype(str)

    monthly = (
        occ.groupby(["hotel", "year", "year_month"], observed=True)
        .agg(
            rooms_sold=("rooms_stayed", "sum"),
            room_revenue=("revenue_stayed", "sum"),
            days_in_window=("date", "count"),
        )
        .reset_index()
        .sort_values(["hotel", "year_month"])
    )
    return monthly
