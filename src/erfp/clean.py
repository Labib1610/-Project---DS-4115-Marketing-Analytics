"""Data cleaning rules producing the canonical bookings_clean table."""

from __future__ import annotations

import pandas as pd

from erfp.config import get_logger, load_config

_log = get_logger(__name__)

_MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all cleaning rules in order; return (clean_df, cleaning_log)."""
    cfg = load_config()
    c = cfg["cleaning"]
    log_rows: list[dict] = []
    out = df.copy()

    def _log_step(step: str, rule: str, before: int, after: int,
                  changed: int = 0, note: str = "") -> None:
        log_rows.append({
            "step": step,
            "rule": rule,
            "rows_before": before,
            "rows_after": after,
            "rows_dropped": before - after,
            "values_changed": changed,
            "note": note,
        })

    # Step 0 — flag duplicates (before any change)
    before = len(out)
    out["is_duplicate_row"] = out.duplicated(keep="first")
    n_dup = int(out["is_duplicate_row"].sum())
    _log_step("0", "flag_duplicates", before, before, n_dup,
              f"{n_dup} exact duplicate rows flagged (kept)")

    # Step 1 — parse dates
    before = len(out)
    out["arrival_month"] = out["arrival_date_month"].map(_MONTH_MAP)
    out["arrival_date"] = pd.to_datetime(
        out["arrival_date_year"].astype(str)
        + "-"
        + out["arrival_month"].astype(str).str.zfill(2)
        + "-"
        + out["arrival_date_day_of_month"].astype(str).str.zfill(2),
        format="%Y-%m-%d",
        errors="coerce",
    )
    out["booking_date"] = out["arrival_date"] - pd.to_timedelta(out["lead_time"], unit="D")
    out["reservation_status_date"] = pd.to_datetime(
        out["reservation_status_date"], errors="coerce"
    )
    _log_step("1", "parse_dates", before, before, 0, "arrival_date, booking_date, reservation_status_date created")

    # Step 2 — fill missing children with 0
    before = len(out)
    n_changed = int(out["children"].isna().sum())
    out["children"] = out["children"].fillna(0).astype(int)
    _log_step("2", "fill_children", before, before, n_changed,
              f"{n_changed} missing children → 0")

    # Step 3 — agent/company NULL → "none", others → string IDs
    before = len(out)
    none_label = c["none_label"]
    n_agent = int(out["agent"].isna().sum())
    n_company = int(out["company"].isna().sum())
    out["agent"] = out["agent"].astype(object).where(out["agent"].notna(), None)
    out["agent"] = out["agent"].apply(
        lambda x: none_label if x is None else str(int(float(x)))
    )
    out["company"] = out["company"].astype(object).where(out["company"].notna(), None)
    out["company"] = out["company"].apply(
        lambda x: none_label if x is None else str(int(float(x)))
    )
    _log_step("3", "agent_company_none", before, before,
              n_agent + n_company,
              f"agent: {n_agent} None; company: {n_company} None → '{none_label}'")

    # Step 4 — country unknown
    before = len(out)
    n_changed = int(out["country"].isna().sum())
    out["country"] = out["country"].fillna(c["unknown_country"])
    _log_step("4", "country_unknown", before, before, n_changed,
              f"{n_changed} missing country → '{c['unknown_country']}'")

    # Step 5 — meal map (Undefined → SC)
    before = len(out)
    meal_map = c["meal_map"]
    n_changed = int((out["meal"] == "Undefined").sum())
    out["meal"] = out["meal"].replace(meal_map)
    _log_step("5", "meal_map", before, before, n_changed,
              f"{n_changed} 'Undefined' → 'SC'")

    # Step 6 — drop zero guests
    before = len(out)
    mask_zero = (out["adults"] + out["children"] + out["babies"]) == 0
    out = out[~mask_zero].reset_index(drop=True)
    _log_step("6", "drop_zero_guests", before, len(out), 0,
              f"{before - len(out)} rows with 0 guests dropped")

    # Step 7 — drop ADR out of range
    before = len(out)
    mask_adr = (out["adr"] < c["adr_min"]) | (out["adr"] > c["adr_max"])
    out = out[~mask_adr].reset_index(drop=True)
    _log_step("7", "drop_adr_out_of_range", before, len(out), 0,
              f"{before - len(out)} rows with ADR < {c['adr_min']} or > {c['adr_max']} dropped")

    # Step 8 — dtypes
    before = len(out)
    string_cols = [
        "hotel", "meal", "country", "market_segment", "distribution_channel",
        "reserved_room_type", "assigned_room_type", "deposit_type",
        "customer_type", "reservation_status", "agent", "company",
    ]
    for col in string_cols:
        if col in out.columns:
            out[col] = out[col].astype("category")

    int_cols = [
        "is_canceled", "lead_time", "arrival_date_year", "arrival_month",
        "arrival_date_week_number", "arrival_date_day_of_month",
        "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies",
        "is_repeated_guest", "previous_cancellations",
        "previous_bookings_not_canceled", "booking_changes",
        "days_in_waiting_list", "required_car_parking_spaces",
        "total_of_special_requests", "is_duplicate_row",
    ]
    for col in int_cols:
        if col in out.columns:
            out[col] = out[col].astype(int)

    _log_step("8", "dtypes", before, before, 0,
              "strings → category; flags/counts → int")

    cleaning_log = pd.DataFrame(log_rows)
    _log.info(
        "Cleaning complete: %d rows (Resort %d, City %d)",
        len(out),
        (out["hotel"] == "Resort Hotel").sum(),
        (out["hotel"] == "City Hotel").sum(),
    )
    return out, cleaning_log
