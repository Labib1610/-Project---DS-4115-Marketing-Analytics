"""KPI computation and Google Sheets CSV exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from erfp.config import get_logger, load_config, out_dir, save_csv

_log = get_logger(__name__)


def monthly_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to hotel × year_month × market_segment; Sheets format."""
    grp = (
        df.groupby(["hotel", "year", "year_month", "market_segment"], observed=True)
        .agg(
            bookings=("is_canceled", "count"),
            cancellations=("is_canceled", "sum"),
            room_nights_booked=("total_nights", "sum"),
            room_nights_lost=("revenue_lost", lambda x: (df.loc[x.index, "total_nights"] * df.loc[x.index, "is_canceled"]).sum()),
            revenue_booked=("revenue", "sum"),
            revenue_realized=("revenue_realized", "sum"),
            revenue_lost=("revenue_lost", "sum"),
            lead_time_sum=("lead_time", "sum"),
            repeat_guests=("is_repeated_guest", "sum"),
        )
        .reset_index()
        .sort_values(["hotel", "year_month", "market_segment"])
    )
    return grp


def _monthly_kpis_correct(df: pd.DataFrame) -> pd.DataFrame:
    """Correct monthly KPIs using vectorised per-row computation."""
    df = df.copy()
    df["room_nights_lost"] = df["total_nights"] * df["is_canceled"]

    grp = (
        df.groupby(["hotel", "year", "year_month", "market_segment"], observed=True)
        .agg(
            bookings=("is_canceled", "count"),
            cancellations=("is_canceled", "sum"),
            room_nights_booked=("total_nights", "sum"),
            room_nights_lost=("room_nights_lost", "sum"),
            revenue_booked=("revenue", "sum"),
            revenue_realized=("revenue_realized", "sum"),
            revenue_lost=("revenue_lost", "sum"),
            lead_time_sum=("lead_time", "sum"),
            repeat_guests=("is_repeated_guest", "sum"),
        )
        .reset_index()
        .sort_values(["hotel", "year_month", "market_segment"])
        .reset_index(drop=True)
    )
    return grp


# Use correct version
monthly_kpis = _monthly_kpis_correct


def channel_assumptions() -> pd.DataFrame:
    """Return market_segment → commission_rate from config."""
    cfg = load_config()
    comm = cfg["kpi"]["commission"]
    return pd.DataFrame([
        {"market_segment": seg, "commission_rate": rate}
        for seg, rate in comm.items()
    ])


def kpi_check(
    kpi_monthly: pd.DataFrame,
    occ_monthly: pd.DataFrame,
    channel_assump: pd.DataFrame,
    capacity: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the 17-row KPI answer key from the four Sheets tables (after rounding)."""
    cfg = load_config()
    check_year = cfg["kpi"]["check_year"]

    kpi_y = kpi_monthly[kpi_monthly["year"] == check_year].copy()
    occ_y = occ_monthly[occ_monthly["year"] == check_year].copy()

    # Round sheets values to 6 decimals (as exported)
    for col in ["revenue_booked", "revenue_realized", "revenue_lost",
                "lead_time_sum", "room_nights_booked", "room_nights_lost"]:
        kpi_y[col] = kpi_y[col].round(6)
    for col in ["rooms_sold", "room_revenue"]:
        occ_y[col] = occ_y[col].round(6)

    # Join commission rates
    kpi_y = kpi_y.merge(channel_assump, on="market_segment", how="left")
    kpi_y["commission_rate"] = kpi_y["commission_rate"].fillna(0.0)

    cap_dict = dict(zip(capacity["hotel"], capacity["est_rooms"]))

    hotels = ["Resort Hotel", "City Hotel"]
    results: dict[str, dict] = {h: {} for h in hotels}

    for h in hotels:
        ky = kpi_y[kpi_y["hotel"] == h]
        oy = occ_y[occ_y["hotel"] == h]
        est_rooms = cap_dict.get(h, 0)

        bookings = ky["bookings"].sum()
        cancellations = ky["cancellations"].sum()
        room_nights_lost = ky["room_nights_lost"].sum()
        revenue_lost = ky["revenue_lost"].sum()
        revenue_realized = ky["revenue_realized"].sum()
        room_nights_booked = ky["room_nights_booked"].sum()
        lead_time_sum = ky["lead_time_sum"].sum()
        repeat_guests = ky["repeat_guests"].sum()

        direct_bookings = ky[ky["market_segment"] == "Direct"]["bookings"].sum()
        cancel_rate = cancellations / bookings if bookings > 0 else 0.0
        room_nights_realized = room_nights_booked - room_nights_lost
        adr_realized = revenue_realized / room_nights_realized if room_nights_realized > 0 else 0.0
        avg_lead = lead_time_sum / bookings if bookings > 0 else 0.0
        direct_share = direct_bookings / bookings if bookings > 0 else 0.0
        repeat_rate = repeat_guests / bookings if bookings > 0 else 0.0

        # Net revenue after commission
        net_rev = (ky["revenue_realized"] * (1 - ky["commission_rate"])).sum()

        # Occupancy KPIs from stay dates
        days_total = oy["days_in_window"].sum()
        rooms_sold_total = oy["rooms_sold"].sum()
        room_revenue_total = oy["room_revenue"].sum()
        avail = est_rooms * days_total
        occupancy = rooms_sold_total / avail if avail > 0 else 0.0
        revpar = room_revenue_total / avail if avail > 0 else 0.0

        results[h] = {
            "Bookings": round(bookings, 6),
            "Cancellations": round(cancellations, 6),
            "Cancellation rate": round(cancel_rate, 6),
            "Room-nights lost": round(room_nights_lost, 6),
            "Revenue lost": round(revenue_lost, 6),
            "Revenue realized": round(revenue_realized, 6),
            "Room-nights realized": round(room_nights_realized, 6),
            "ADR realized": round(adr_realized, 6),
            "Avg lead time (days)": round(avg_lead, 6),
            "Direct share": round(direct_share, 6),
            "Repeat-guest rate": round(repeat_rate, 6),
            "Net revenue after commission": round(net_rev, 6),
            "Est. rooms (capacity)": est_rooms,
            "Room-nights sold (stay dates)": round(rooms_sold_total, 6),
            "Available room-nights": round(avail, 6),
            "Occupancy": round(occupancy, 6),
            "RevPAR": round(revpar, 6),
        }

    kpi_labels = list(results[hotels[0]].keys())
    rows = [
        {
            "kpi": label,
            "Resort Hotel": results["Resort Hotel"][label],
            "City Hotel": results["City Hotel"][label],
        }
        for label in kpi_labels
    ]
    return pd.DataFrame(rows)


def cancel_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return long-format cancellation rates by dimension."""
    dimensions = [
        "lead_bucket", "deposit_type", "market_segment",
        "distribution_channel", "customer_type", "season",
        "is_repeated_guest", "meal",
    ]
    # Top 15 countries by bookings
    top_countries = (
        df.groupby("country", observed=True).size()
        .nlargest(15).index.tolist()
    )

    rows = []

    def _add_rows(dim: str, sub: pd.DataFrame, hotel_label: str) -> None:
        grp = (
            sub.groupby(dim, observed=True)
            .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
            .reset_index()
        )
        grp["cancel_rate"] = grp["cancellations"] / grp["bookings"]
        grp["dimension"] = dim
        grp["hotel"] = hotel_label
        grp = grp.rename(columns={dim: "level"})
        grp["level"] = grp["level"].astype(str)
        rows.append(grp[["dimension", "level", "hotel", "bookings", "cancellations", "cancel_rate"]])

    hotels = df["hotel"].cat.categories.tolist() if hasattr(df["hotel"], "cat") else df["hotel"].unique().tolist()

    for dim in dimensions:
        _add_rows(dim, df, "All")
        for h in hotels:
            _add_rows(dim, df[df["hotel"] == h], h)

    # Country (top 15 only)
    country_df = df[df["country"].isin(top_countries)]
    _add_rows("country", country_df, "All")
    for h in hotels:
        _add_rows("country", country_df[country_df["hotel"] == h], h)

    return pd.concat(rows, ignore_index=True)


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return IQR and z-score outlier stats for key numeric columns."""
    cols = ["adr", "lead_time", "total_nights", "total_guests", "days_in_waiting_list"]
    rows = []
    for col in cols:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        zmean, zstd = s.mean(), s.std()
        rows.append({
            "variable": col,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "iqr_valid": iqr > 0,
            "lower": lower,
            "upper": upper,
            "n_below": int((s < lower).sum()),
            "n_above": int((s > upper).sum()),
            "n_abs_z_gt_3": int((((s - zmean) / zstd).abs() > 3).sum()) if zstd > 0 else 0,
            "max": s.max(),
        })
    return pd.DataFrame(rows)


def export_sheets(
    kpi_monthly: pd.DataFrame,
    occ_monthly: pd.DataFrame,
    channel_assump: pd.DataFrame,
    capacity: pd.DataFrame,
    kpi_chk: pd.DataFrame,
) -> list[Path]:
    """Write the five Sheets CSVs with exact column orders; return paths."""
    sheets = out_dir("sheets")
    paths = []

    # kpi_monthly.csv
    km = kpi_monthly[["hotel", "year", "year_month", "market_segment",
                       "bookings", "cancellations", "room_nights_booked",
                       "room_nights_lost", "revenue_booked", "revenue_realized",
                       "revenue_lost", "lead_time_sum", "repeat_guests"]].copy()
    for col in ["revenue_booked", "revenue_realized", "revenue_lost"]:
        km[col] = km[col].round(2)
    for col in ["bookings", "cancellations", "room_nights_booked",
                "room_nights_lost", "lead_time_sum", "repeat_guests"]:
        km[col] = km[col].round(6)
    p = sheets / "kpi_monthly.csv"
    save_csv(km, p)
    paths.append(p)

    # occupancy_monthly.csv
    om = occ_monthly[["hotel", "year", "year_month", "rooms_sold",
                       "room_revenue", "days_in_window"]].copy()
    om["room_revenue"] = om["room_revenue"].round(2)
    p = sheets / "occupancy_monthly.csv"
    save_csv(om, p)
    paths.append(p)

    # channel_assumptions.csv
    p = sheets / "channel_assumptions.csv"
    save_csv(channel_assump[["market_segment", "commission_rate"]], p)
    paths.append(p)

    # capacity.csv
    p = sheets / "capacity.csv"
    save_csv(capacity[["hotel", "est_rooms", "quantile", "max_rooms"]], p)
    paths.append(p)

    # kpi_check.csv — round all to 6 decimals except est_rooms
    kc = kpi_chk.copy()
    for col in ["Resort Hotel", "City Hotel"]:
        kc[col] = kc.apply(
            lambda row: row[col] if row["kpi"] == "Est. rooms (capacity)"
            else round(row[col], 6),
            axis=1,
        )
    p = sheets / "kpi_check.csv"
    save_csv(kc[["kpi", "Resort Hotel", "City Hotel"]], p)
    paths.append(p)

    return paths
