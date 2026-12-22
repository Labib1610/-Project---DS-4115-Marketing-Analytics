"""EDA figure functions; consistent hotel colours, 150 dpi PNG output."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from erfp.config import get_logger, out_dir

_log = get_logger(__name__)

HOTEL_COLORS = {"Resort Hotel": "#2a9d8f", "City Hotel": "#e76f51"}
_HOTELS = ["Resort Hotel", "City Hotel"]


def set_style() -> None:
    """Apply a clean, consistent Matplotlib style."""
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })


def savefig(fig: plt.Figure, name: str) -> Path:
    """Save figure to outputs/figures/<name>.png at 150 dpi; close figure."""
    path = out_dir("figures") / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    _log.info("Figure saved: %s", path)
    return path


# ---------------------------------------------------------------------------
# Individual figure functions
# ---------------------------------------------------------------------------

def fig_bookings_by_month(df: pd.DataFrame) -> plt.Figure:
    """eda_01: monthly bookings, stays, cancellations by arrival month."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle("Monthly Bookings, Stays and Cancellations by Hotel", fontsize=12)

    for ax, hotel in zip(axes, _HOTELS):
        sub = df[df["hotel"] == hotel].copy()
        monthly = (
            sub.groupby("arrival_month", observed=True)
            .agg(
                bookings=("is_canceled", "count"),
                cancellations=("is_canceled", "sum"),
                stays=("is_canceled", lambda x: (x == 0).sum()),
            )
            .reset_index()
        )
        x = monthly["arrival_month"]
        w = 0.28
        ax.bar(x - w, monthly["bookings"], width=w, label="Bookings",
               color=HOTEL_COLORS[hotel], alpha=0.9)
        ax.bar(x, monthly["stays"], width=w, label="Stays",
               color=HOTEL_COLORS[hotel], alpha=0.6)
        ax.bar(x + w, monthly["cancellations"], width=w, label="Cancellations",
               color="#e9c46a", alpha=0.9)
        ax.set_title(hotel)
        ax.set_xlabel("Arrival Month")
        ax.set_ylabel("Count")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
        ax.legend(fontsize=7)

    fig.tight_layout()
    return fig


def fig_cancel_rate_by_lead_bucket(df: pd.DataFrame) -> plt.Figure:
    """eda_02: cancellation rate by lead-time bucket, grouped by hotel."""
    set_style()
    cr = (
        df.groupby(["lead_bucket", "hotel"], observed=True)
        .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
        .reset_index()
    )
    cr["cancel_rate"] = cr["cancellations"] / cr["bookings"]
    cr["lead_bucket"] = cr["lead_bucket"].astype(str)

    fig, ax = plt.subplots(figsize=(9, 5))
    buckets = ["0-7", "8-30", "31-90", "91-180", "180+"]
    x = np.arange(len(buckets))
    w = 0.35
    for i, hotel in enumerate(_HOTELS):
        sub = cr[cr["hotel"] == hotel].set_index("lead_bucket").reindex(buckets)
        bars = ax.bar(
            x + (i - 0.5) * w,
            sub["cancel_rate"].fillna(0),
            width=w,
            label=hotel,
            color=HOTEL_COLORS[hotel],
        )
        for bar, n in zip(bars, sub["bookings"].fillna(0).astype(int)):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"n={n:,}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(buckets)
    ax.set_xlabel("Lead Time Bucket (days)")
    ax.set_ylabel("Cancellation Rate")
    ax.set_title("Cancellation Rate by Lead-Time Bucket")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend()
    fig.tight_layout()
    return fig


def fig_cancel_rate_by_deposit_type(df: pd.DataFrame) -> plt.Figure:
    """eda_03: cancellation rate by deposit type with n=."""
    set_style()
    cr = (
        df.groupby(["deposit_type", "hotel"], observed=True)
        .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
        .reset_index()
    )
    cr["cancel_rate"] = cr["cancellations"] / cr["bookings"]

    dep_types = df["deposit_type"].unique().tolist()
    x = np.arange(len(dep_types))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, hotel in enumerate(_HOTELS):
        sub = cr[cr["hotel"] == hotel].set_index("deposit_type").reindex(dep_types)
        bars = ax.bar(
            x + (i - 0.5) * w,
            sub["cancel_rate"].fillna(0),
            width=w,
            label=hotel,
            color=HOTEL_COLORS[hotel],
        )
        for bar, n in zip(bars, sub["bookings"].fillna(0).astype(int)):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"n={n:,}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(dep_types, rotation=10)
    ax.set_xlabel("Deposit Type")
    ax.set_ylabel("Cancellation Rate")
    ax.set_title("Cancellation Rate by Deposit Type")
    ax.set_suptitle = lambda *a, **kw: None
    fig.text(0.5, 0.01,
             "Raw comparison — confounded; tested causally later",
             ha="center", fontsize=8, style="italic", color="gray")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend()
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def fig_cancel_rate_by_market_segment(df: pd.DataFrame) -> plt.Figure:
    """eda_04: cancellation rate by market segment, sorted by bookings, with n=."""
    set_style()
    cr = (
        df.groupby("market_segment", observed=True)
        .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
        .reset_index()
    )
    cr["cancel_rate"] = cr["cancellations"] / cr["bookings"]
    cr = cr.sort_values("bookings", ascending=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(cr["market_segment"].astype(str), cr["cancel_rate"],
                  color="#457b9d")
    for bar, n in zip(bars, cr["bookings"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"n={n:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Market Segment")
    ax.set_ylabel("Cancellation Rate")
    ax.set_title("Cancellation Rate by Market Segment (sorted by bookings)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    return fig


def fig_cancel_rate_by_customer_type(df: pd.DataFrame) -> plt.Figure:
    """eda_05: cancellation rate by customer type."""
    set_style()
    cr = (
        df.groupby(["customer_type", "hotel"], observed=True)
        .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
        .reset_index()
    )
    cr["cancel_rate"] = cr["cancellations"] / cr["bookings"]
    ctypes = df["customer_type"].unique().tolist()

    x = np.arange(len(ctypes))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, hotel in enumerate(_HOTELS):
        sub = cr[cr["hotel"] == hotel].set_index("customer_type").reindex(ctypes)
        ax.bar(
            x + (i - 0.5) * w,
            sub["cancel_rate"].fillna(0),
            width=w,
            label=hotel,
            color=HOTEL_COLORS[hotel],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ctypes, rotation=10)
    ax.set_xlabel("Customer Type")
    ax.set_ylabel("Cancellation Rate")
    ax.set_title("Cancellation Rate by Customer Type")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend()
    fig.tight_layout()
    return fig


def fig_adr_by_month(df: pd.DataFrame) -> plt.Figure:
    """eda_06: ADR box plots by arrival month, hue = hotel, excluding ADR = 0."""
    set_style()
    sub = df[df["adr"] > 0].copy()
    sub["arrival_month"] = sub["arrival_month"].astype(int)
    fig, ax = plt.subplots(figsize=(14, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sns.boxplot(
            data=sub, x="arrival_month", y="adr", hue="hotel",
            palette=HOTEL_COLORS, ax=ax, flierprops={"markersize": 2},
            showfliers=False,
        )
    ax.set_xlabel("Arrival Month")
    ax.set_ylabel("ADR (EUR/night)")
    ax.set_title("ADR by Arrival Month (ADR > 0)")
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.legend(title="Hotel")
    fig.tight_layout()
    return fig


def fig_adr_by_room_type(df: pd.DataFrame) -> plt.Figure:
    """eda_07: ADR box plots by reserved room type, hue = hotel."""
    set_style()
    sub = df[df["adr"] > 0].copy()
    sub["reserved_room_type"] = sub["reserved_room_type"].astype(str)
    order = sub.groupby("reserved_room_type")["adr"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(12, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sns.boxplot(
            data=sub, x="reserved_room_type", y="adr", hue="hotel",
            palette=HOTEL_COLORS, order=order, ax=ax, showfliers=False,
            flierprops={"markersize": 2},
        )
    ax.set_xlabel("Reserved Room Type")
    ax.set_ylabel("ADR (EUR/night)")
    ax.set_title("ADR by Reserved Room Type")
    ax.legend(title="Hotel")
    fig.tight_layout()
    return fig


def fig_booking_funnel(df: pd.DataFrame) -> plt.Figure:
    """eda_08: one stacked bar per hotel — Checked Out | Canceled | No-Show."""
    set_style()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_title("Where Bookings End Up", fontsize=12)

    segment_defs = [
        ("Check-Out",  "Checked Out", HOTEL_COLORS, 0.9),
        ("Canceled",   "Canceled",    {"Resort Hotel": "#e9c46a", "City Hotel": "#e9c46a"}, 0.9),
        ("No-Show",    "No-Show",     {"Resort Hotel": "#f4a261", "City Hotel": "#f4a261"}, 0.9),
    ]

    hotel_order = list(reversed(_HOTELS))  # Resort on top
    lefts = {h: 0 for h in hotel_order}
    legend_added: set = set()

    for status, label, color_map, alpha in segment_defs:
        for hotel in hotel_order:
            sub = df[df["hotel"] == hotel]
            total = len(sub)
            count = int((sub["reservation_status"] == status).sum())
            pct = count / total * 100
            color = color_map[hotel] if isinstance(color_map, dict) else color_map
            lbl = label if label not in legend_added else ""
            if lbl:
                legend_added.add(label)
            bar = ax.barh([hotel], [count], left=lefts[hotel],
                          color=color, alpha=alpha, label=lbl)
            # Label from bar coordinates
            bx = bar[0].get_x()
            bw = bar[0].get_width()
            by = bar[0].get_y() + bar[0].get_height() / 2
            if bw > total * 0.025:
                txt_color = "black" if color in ("#e9c46a", "#f4a261") else "white"
                ax.text(bx + bw / 2, by,
                        f"{count:,}\n({pct:.1f}%)",
                        ha="center", va="center", fontsize=8, color=txt_color)
            lefts[hotel] += count

    ax.set_xlabel("Number of Bookings")
    ax.set_xlim(0, max(lefts.values()) * 1.02)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def fig_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """eda_09: Pearson correlation of numeric features + is_canceled, lower triangle."""
    from erfp.features import feature_sets
    fs = feature_sets()
    num_cols = [c for c in fs["core"]["numeric"] if c in df.columns]
    all_cols = num_cols + ["is_canceled"]
    all_cols = [c for c in all_cols if c in df.columns]

    corr = df[all_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    set_style()
    fig, ax = plt.subplots(figsize=(14, 12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, ax=ax,
            annot_kws={"size": 7}, linewidths=0.3,
        )
    ax.set_title("Pearson Correlation (numeric features + is_canceled)")
    fig.tight_layout()
    return fig


def fig_cancel_rate_top_countries(df: pd.DataFrame) -> plt.Figure:
    """eda_10: top 15 countries by bookings; cancellation rate bar."""
    set_style()
    top15 = (
        df.groupby("country", observed=True).size()
        .nlargest(15).index.tolist()
    )
    sub = df[df["country"].isin(top15)]
    cr = (
        sub.groupby("country", observed=True)
        .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
        .reset_index()
    )
    cr["cancel_rate"] = cr["cancellations"] / cr["bookings"]
    cr = cr.sort_values("bookings", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(cr["country"].astype(str), cr["cancel_rate"], color="#264653")
    for bar, n in zip(bars, cr["bookings"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"n={n:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Country")
    ax.set_ylabel("Cancellation Rate")
    ax.set_title("Cancellation Rate — Top 15 Countries by Bookings")
    fig.text(0.5, 0.01,
             "Country is recorded less reliably for cancelled bookings",
             ha="center", fontsize=8, style="italic", color="gray")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def fig_nightly_occupancy(occ: pd.DataFrame, capacity: pd.DataFrame) -> plt.Figure:
    """eda_11: 7-day rolling rooms booked vs stayed per night, line at est_rooms."""
    set_style()
    cap_dict = dict(zip(capacity["hotel"], capacity["est_rooms"]))
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Nightly Occupancy (7-day rolling average)", fontsize=12)

    for ax, hotel in zip(axes, _HOTELS):
        sub = occ[occ["hotel"] == hotel].sort_values("date")
        rolled_booked = sub["rooms_booked"].rolling(7, min_periods=1).mean()
        rolled_stayed = sub["rooms_stayed"].rolling(7, min_periods=1).mean()
        ax.plot(sub["date"], rolled_booked, label="Rooms booked",
                color=HOTEL_COLORS[hotel], alpha=0.6, linewidth=0.8)
        ax.plot(sub["date"], rolled_stayed, label="Rooms stayed",
                color=HOTEL_COLORS[hotel], linewidth=1.0)
        ax.axhline(cap_dict.get(hotel, 0), color="red", linestyle="--",
                   linewidth=1.0, label=f"Est. capacity ({cap_dict.get(hotel, 0)})")
        ax.set_title(hotel)
        ax.set_ylabel("Rooms")
        ax.legend(fontsize=7)
        ax.tick_params(axis="x", labelrotation=20)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


def fig_outlier_boxplots(df: pd.DataFrame) -> plt.Figure:
    """eda_12: box plots of ADR, lead time, total nights, total guests."""
    set_style()
    cols = ["adr", "lead_time", "total_nights", "total_guests"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    fig.suptitle("Outlier Box Plots", fontsize=12)
    for ax, col in zip(axes, cols):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sns.boxplot(data=df, y=col, ax=ax, color="#457b9d", flierprops={"markersize": 2})
        ax.set_title(col.replace("_", " ").title())
        ax.set_ylabel(col)
        ax.set_xlabel("")
    fig.tight_layout()
    return fig


def fig_revenue_realized_vs_lost(df: pd.DataFrame) -> plt.Figure:
    """eda_13: per hotel — monthly revenue realized vs lost (stacked bars)."""
    set_style()
    df = df.copy()
    monthly = (
        df.groupby(["hotel", "year_month"], observed=True)
        .agg(revenue_realized=("revenue_realized", "sum"),
             revenue_lost=("revenue_lost", "sum"))
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle("Monthly Revenue: Realized vs Lost by Hotel", fontsize=12)
    for ax, hotel in zip(axes, _HOTELS):
        sub = monthly[monthly["hotel"] == hotel].sort_values("year_month")
        x = range(len(sub))
        ax.bar(x, sub["revenue_realized"] / 1e6, label="Realized (M EUR)",
               color=HOTEL_COLORS[hotel], alpha=0.9)
        ax.bar(x, sub["revenue_lost"] / 1e6,
               bottom=sub["revenue_realized"] / 1e6,
               label="Lost (M EUR)", color="#e9c46a", alpha=0.8)
        ax.set_title(hotel)
        ax.set_xlabel("Year-Month")
        ax.set_ylabel("Revenue (M EUR)")
        ax.set_xticks(list(x))
        step = max(1, len(sub) // 12)
        labels = [lbl if i % step == 0 else "" for i, lbl in enumerate(sub["year_month"])]
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def make_eda_figures(
    df: pd.DataFrame,
    occ: pd.DataFrame,
    capacity: pd.DataFrame,
) -> list[Path]:
    """Generate all 13 EDA figures and return their paths."""
    df_figures = [
        (fig_bookings_by_month,            "eda_01_bookings_by_month"),
        (fig_cancel_rate_by_lead_bucket,   "eda_02_cancel_rate_by_lead_bucket"),
        (fig_cancel_rate_by_deposit_type,  "eda_03_cancel_rate_by_deposit_type"),
        (fig_cancel_rate_by_market_segment,"eda_04_cancel_rate_by_market_segment"),
        (fig_cancel_rate_by_customer_type, "eda_05_cancel_rate_by_customer_type"),
        (fig_adr_by_month,                 "eda_06_adr_by_month"),
        (fig_adr_by_room_type,             "eda_07_adr_by_room_type"),
        (fig_booking_funnel,               "eda_08_booking_funnel"),
        (fig_correlation_heatmap,          "eda_09_correlation_heatmap"),
        (fig_cancel_rate_top_countries,    "eda_10_cancel_rate_top_countries"),
    ]
    post_11 = [
        (fig_outlier_boxplots,             "eda_12_outlier_boxplots"),
        (fig_revenue_realized_vs_lost,     "eda_13_revenue_realized_vs_lost"),
    ]

    paths = [savefig(fn(df), name) for fn, name in df_figures]
    paths.append(savefig(fig_nightly_occupancy(occ, capacity), "eda_11_nightly_occupancy"))
    paths.extend(savefig(fn(df), name) for fn, name in post_11)
    return paths
