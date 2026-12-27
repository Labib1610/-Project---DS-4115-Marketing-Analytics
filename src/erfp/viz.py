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

from erfp.config import get_logger, load_config, out_dir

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


# ---------------------------------------------------------------------------
# Segment figures
# ---------------------------------------------------------------------------

def fig_seg_k_selection(k_sel: pd.DataFrame, chosen_k: int) -> plt.Figure:
    """seg_01: inertia, silhouette and Davies-Bouldin vs k; chosen k marked."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("K-Means K Selection", fontsize=12)

    metrics = [
        ("inertia", "Inertia", axes[0]),
        ("silhouette", "Silhouette Score", axes[1]),
        ("davies_bouldin", "Davies-Bouldin Index", axes[2]),
    ]

    for metric, ylabel, ax in metrics:
        for _, row in k_sel.iterrows():
            k = int(row["k"])
            v = row[metric]
            marker = "o" if row["all_segments_ge_min"] else "o"
            fc = "#2a9d8f" if row["all_segments_ge_min"] else "white"
            ec = "#2a9d8f"
            ax.plot(k, v, marker=marker, markersize=8,
                    color="#2a9d8f", markerfacecolor=fc, markeredgecolor=ec,
                    markeredgewidth=1.5)
        ax.plot(k_sel["k"], k_sel[metric], color="#2a9d8f", linewidth=1.2, zorder=0)
        # Mark chosen k
        row_chosen = k_sel[k_sel["k"] == chosen_k]
        if len(row_chosen):
            ax.axvline(chosen_k, color="red", linestyle="--", linewidth=1.0,
                       label=f"chosen k={chosen_k}")
            ax.legend(fontsize=8)
        ax.set_xlabel("k")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.set_xticks(k_sel["k"].tolist())

    fig.tight_layout()
    return fig


def fig_seg_pca_clusters(X_fit: "pd.DataFrame", labels: "np.ndarray",
                         segment_names: dict) -> plt.Figure:
    """seg_02: PCA scatter coloured by segment."""
    from sklearn.decomposition import PCA
    set_style()

    n_sample = min(10000, len(X_fit))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_fit), size=n_sample, replace=False)
    X_sub = X_fit.iloc[idx].to_numpy(dtype=float)
    labs_sub = labels[idx]

    from sklearn.preprocessing import StandardScaler
    X_scaled = StandardScaler().fit_transform(X_sub)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_scaled)
    ev = pca.explained_variance_ratio_

    unique_segs = sorted(np.unique(labs_sub))
    cmap = plt.colormaps["tab10"].resampled(len(unique_segs))

    fig, ax = plt.subplots(figsize=(9, 7))
    for i, seg in enumerate(unique_segs):
        mask = labs_sub == seg
        name = segment_names.get(str(seg), f"Segment {seg}")
        ax.scatter(Z[mask, 0], Z[mask, 1], s=6, alpha=0.4, color=cmap(i),
                   label=f"{seg}: {name}", rasterized=True)
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% var)")
    ax.set_title("PCA of Cluster Features (10,000-row sample)")
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    return fig


def fig_seg_profiles_heatmap(profiles: "pd.DataFrame") -> plt.Figure:
    """seg_03: heatmap of standardised profile metrics per segment."""
    set_style()
    overall = profiles[profiles["hotel"] == "All"].copy()
    overall = overall[overall["segment_id"] != -1].sort_values("segment_id")

    num_cols = [
        "median_lead_time", "mean_nights", "mean_weekend_share",
        "mean_adr", "adr_per_guest", "mean_guests",
        "family_share", "mean_special_requests", "agent_share",
        "repeat_share", "parking_share", "cancel_rate", "mean_rfm_total",
    ]
    num_cols = [c for c in num_cols if c in overall.columns]
    mat = overall[num_cols].to_numpy(dtype=float)
    mat_std = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-9)

    col_label_map = {
        "mean_weekend_share": "Weekend-night share",
        "adr_per_guest": "ADR per guest",
    }
    row_labels = [f"{row['segment_id']}: {row['segment_name']}"
                  for _, row in overall.iterrows()]
    col_labels = [col_label_map.get(c, c.replace("_", " ").title()) for c in num_cols]

    pct_cols = {"mean_weekend_share", "family_share", "agent_share",
                "repeat_share", "parking_share", "cancel_rate"}

    fig, ax = plt.subplots(figsize=(14, max(4, len(row_labels) * 1.2)))
    im = ax.imshow(mat_std, cmap="RdBu_r", aspect="auto", vmin=-2.5, vmax=2.5)
    plt.colorbar(im, ax=ax, shrink=0.6, label="Std units")
    ax.grid(False)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt = f"{v * 100:.0f}%" if num_cols[c] in pct_cols else f"{v:.1f}"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7)

    ax.set_title("Segment Profile Heatmap (standardised; annotated with raw means)")
    fig.tight_layout()
    return fig


def fig_seg_value(profiles: "pd.DataFrame", hotels=None) -> plt.Figure:
    """seg_04: share of bookings, cancel rate, revenue share by segment × hotel."""
    set_style()
    if hotels is None:
        hotels = ["Resort Hotel", "City Hotel"]

    overall = profiles[(profiles["hotel"] == "All") & (profiles["segment_id"] != -1)].copy()
    n_segs = len(overall)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Segment Value", fontsize=12)
    metrics = [
        ("share", "Share of Bookings", axes[0]),
        ("cancel_rate", "Cancellation Rate", axes[1]),
        ("revenue_share", "Revenue Share", axes[2]),
    ]

    x = np.arange(n_segs)
    w = 0.6
    cmap = plt.colormaps["tab10"].resampled(n_segs)

    for metric, ylabel, ax in metrics:
        bars = ax.bar(x, overall[metric], width=w,
                      color=[cmap(i) for i in range(n_segs)])
        for bar, val in zip(bars, overall[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{val * 100:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Seg {sid}" for sid in overall["segment_id"]], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if metric in ("share", "cancel_rate", "revenue_share"):
            import matplotlib.ticker as mticker
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    fig.tight_layout()
    return fig


def fig_seg_vs_market(seg_vs_market: "pd.DataFrame") -> plt.Figure:
    """seg_05: row-normalised heatmap of segment × market_segment."""
    set_style()
    df = seg_vs_market.set_index("segment_id")
    # Drop market-segment columns that are below 1% in every row
    keep = [c for c in df.columns if df[c].max() >= 0.01]
    df = df[keep]
    fig, ax = plt.subplots(figsize=(12, max(4, len(df) * 0.9)))
    im = ax.imshow(df.values.astype(float), cmap="Blues", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, shrink=0.7, label="Row proportion")
    ax.grid(False)
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels([f"Seg {i}" for i in df.index], fontsize=9)
    for r in range(len(df.index)):
        for c in range(len(df.columns)):
            v = df.values[r, c]
            ax.text(c, r, f"{v * 100:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.5 else "black")
    ax.set_title("Segment × Market Segment (row-normalised)")
    fig.tight_layout()
    return fig


def fig_rfm_tiers(df: "pd.DataFrame") -> plt.Figure:
    """seg_06: bookings and cancellation rate by RFM tier × hotel."""
    set_style()
    hotels = ["Resort Hotel", "City Hotel"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("RFM Tier: Bookings and Cancellation Rate", fontsize=12)

    tiers_order = ["low", "mid", "high"]
    x = np.arange(len(tiers_order))
    w = 0.35

    for ax, hotel in zip(axes, hotels):
        sub = df[df["hotel"] == hotel]
        tier_grp = (
            sub.groupby("rfm_tier", observed=True)
            .agg(bookings=("is_canceled", "count"), cancellations=("is_canceled", "sum"))
            .reindex(tiers_order)
            .fillna(0)
        )
        tier_grp["cancel_rate"] = (tier_grp["cancellations"] / tier_grp["bookings"]).fillna(0)

        ax2 = ax.twinx()
        ax.bar(x, tier_grp["bookings"], width=w, color=HOTEL_COLORS[hotel], alpha=0.8, label="Bookings")
        ax2.plot(x, tier_grp["cancel_rate"], "k--o", markersize=6, label="Cancel rate")
        # Only the left (bookings) axis shows a grid; the twin axis grid is off
        ax.grid(True, axis="y")
        ax2.grid(False)
        ax.set_xticks(x)
        ax.set_xticklabels(tiers_order)
        ax.set_xlabel("RFM Tier")
        ax.set_ylabel("Bookings")
        ax2.set_ylabel("Cancellation Rate")
        ax.set_title(hotel)
        import matplotlib.ticker as mticker
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

    fig.tight_layout()
    return fig


def fig_rules_support_sweep(sweep: "pd.DataFrame") -> plt.Figure:
    """rules_01: itemsets and rules vs min support; Apriori vs FP-Growth runtime."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Association Rules: Support Sweep", fontsize=12)

    ax1.plot(sweep["min_support"], sweep["n_itemsets_apriori"], "o-", label="Apriori itemsets", color="#2a9d8f")
    ax1.plot(sweep["min_support"], sweep["n_itemsets_fpgrowth"], "s--", label="FP-Growth itemsets", color="#e76f51")
    ax1.plot(sweep["min_support"], sweep["n_rules"], "^:", label="Rules", color="#264653")
    ax1.set_xlabel("Min Support")
    ax1.set_ylabel("Count")
    ax1.set_title("Itemsets and Rules vs Support")
    ax1.legend()

    ax2.bar(np.arange(len(sweep)) - 0.2, sweep["time_apriori_s"], width=0.35,
            label="Apriori", color="#2a9d8f", alpha=0.9)
    ax2.bar(np.arange(len(sweep)) + 0.2, sweep["time_fpgrowth_s"], width=0.35,
            label="FP-Growth", color="#e76f51", alpha=0.9)
    ax2.set_xticks(range(len(sweep)))
    ax2.set_xticklabels([f"{v:.2f}" for v in sweep["min_support"]])
    ax2.set_xlabel("Min Support")
    ax2.set_ylabel("Runtime (s)")
    ax2.set_title("Algorithm Runtime")
    ax2.legend()

    fig.tight_layout()
    return fig


def fig_rules_scatter(rules_all: "pd.DataFrame", upsell: "pd.DataFrame") -> plt.Figure:
    """rules_02: support vs confidence, colour = lift; upsell highlighted, top 5 labelled."""
    set_style()
    fig, ax = plt.subplots(figsize=(10, 7))

    sc = ax.scatter(rules_all["support"], rules_all["confidence"],
                    c=rules_all["lift"], cmap="viridis", s=15, alpha=0.5)
    plt.colorbar(sc, ax=ax, label="Lift")

    if len(upsell):
        ax.scatter(upsell["support"], upsell["confidence"],
                   color="red", s=40, alpha=0.8, zorder=5, label="Upsell rules")

    top5 = rules_all.nlargest(5, "lift")
    for _, row in top5.iterrows():
        ax.annotate(
            f"{row['antecedents'][:20]}→{row['consequents']}",
            (row["support"], row["confidence"]),
            fontsize=6, xytext=(5, 5), textcoords="offset points",
        )

    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title("Association Rules: Support vs Confidence (colour = Lift)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_rules_network(upsell: "pd.DataFrame", top_n: int = 15) -> plt.Figure:
    """rules_03: network of top upsell rules — antecedent → consequent, width = lift."""
    import networkx as nx
    set_style()

    top = upsell.nlargest(top_n, "lift")
    G = nx.DiGraph()

    for _, row in top.iterrows():
        for ant in row["antecedents"].split(", "):
            G.add_node(ant.strip(), kind="antecedent")
        cons = row["consequents"].strip()
        G.add_node(cons, kind="consequent")
        for ant in row["antecedents"].split(", "):
            G.add_edge(ant.strip(), cons, lift=row["lift"])

    fig, ax = plt.subplots(figsize=(12, 9))
    pos = nx.spring_layout(G, seed=42, k=1.5)

    ant_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "antecedent"]
    cons_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "consequent"]

    nx.draw_networkx_nodes(G, pos, nodelist=ant_nodes, node_color="#aec6e8",
                           node_size=800, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=cons_nodes, node_color="#f4a261",
                           node_size=1000, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

    lifts = [G[u][v]["lift"] for u, v in G.edges()]
    max_lift = max(lifts) if lifts else 1.0
    widths = [2 + 4 * (l / max_lift) for l in lifts]

    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.7,
                           edge_color="#264653", arrows=True,
                           arrowsize=15, ax=ax)

    ax.set_title(f"Top {top_n} Upsell Rules Network (width = lift, orange = target item)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_rules_packages(packages: "pd.DataFrame") -> plt.Figure:
    """rules_03: horizontal bar chart of packages — bar = lift, labelled 'target → add-on',
    annotated with confidence and support."""
    set_style()
    pk = packages.copy().sort_values("lift", ascending=True).reset_index(drop=True)
    labels = [f"{t} → {a}" for t, a in zip(pk["target"], pk["adds"])]
    y = np.arange(len(pk))

    fig, ax = plt.subplots(figsize=(11, max(3, len(pk) * 1.2)))
    bars = ax.barh(y, pk["lift"], color="#2a9d8f", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Lift")
    ax.set_title("Proposed Packages (bar = lift; confidence and support annotated)")
    ax.grid(True, axis="x")

    xmax = float(pk["lift"].max()) if len(pk) else 1.0
    ax.set_xlim(0, xmax * 1.35)
    for bar, (_, r) in zip(bars, pk.iterrows()):
        ax.text(bar.get_width() + xmax * 0.02, bar.get_y() + bar.get_height() / 2,
                f"lift {r['lift']:.2f} · conf {r['confidence'] * 100:.0f}% · "
                f"support {r['support'] * 100:.1f}%",
                va="center", ha="left", fontsize=8)
    fig.tight_layout()
    return fig


def make_segment_figures(
    k_sel: "pd.DataFrame",
    chosen_k: int,
    X_fit: "pd.DataFrame",
    fit_labels: "np.ndarray",
    segment_names: dict,
    profiles: "pd.DataFrame",
    seg_vs_mkt: "pd.DataFrame",
    df_with_rfm: "pd.DataFrame",
    sweep: "pd.DataFrame",
    rules_all: "pd.DataFrame",
    upsell: "pd.DataFrame",
    packages: "pd.DataFrame",
) -> list[Path]:
    """Generate all 9 segment figures and return paths."""
    paths = []
    paths.append(savefig(fig_seg_k_selection(k_sel, chosen_k), "seg_01_k_selection"))
    paths.append(savefig(fig_seg_pca_clusters(X_fit, fit_labels, segment_names), "seg_02_pca_clusters"))
    paths.append(savefig(fig_seg_profiles_heatmap(profiles), "seg_03_segment_profiles"))
    paths.append(savefig(fig_seg_value(profiles), "seg_04_segment_value"))
    paths.append(savefig(fig_seg_vs_market(seg_vs_mkt), "seg_05_segments_vs_market"))
    paths.append(savefig(fig_rfm_tiers(df_with_rfm), "seg_06_rfm_tiers"))
    paths.append(savefig(fig_rules_support_sweep(sweep), "rules_01_support_sweep"))
    paths.append(savefig(fig_rules_scatter(rules_all, upsell), "rules_02_rule_scatter"))
    paths.append(savefig(fig_rules_packages(packages), "rules_03_packages"))
    return paths


# ---------------------------------------------------------------------------
# Cancellation-model figures (model_01 .. model_12)
# ---------------------------------------------------------------------------

_MODEL_COLORS = {
    "rate_table": "#8d99ae", "logreg": "#e76f51",
    "random_forest": "#f4a261", "lightgbm": "#2a9d8f", "lite": "#264653",
}


def _ece_from_preds(y, p, bins: int = 10) -> float:
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d["p"], q=bins, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(mp=("p", "mean"), ob=("y", "mean"), n=("y", "size"))
    w = g["n"] / g["n"].sum()
    return float((w * (g["mp"] - g["ob"]).abs()).sum())


def fig_model_leakage_audit(leakage: "pd.DataFrame") -> plt.Figure:
    """model_01: horizontal bars of test AUC per scenario; baselines highlighted, inflation labelled.

    honest_dedup is placed directly next to random_split_dedup so the de-duplicated
    pair can be read together.
    """
    set_style()
    # Fixed order (plotted bottom-to-top) that keeps each dedup scenario beside its baseline.
    order = ["target_leak", "random_split", "full", "with_country", "late_features",
             "random_split_dedup", "honest_dedup", "honest"]
    d = leakage.set_index("scenario").reindex([s for s in order if s in leakage["scenario"].values])
    d = d.reset_index()
    baselines = {"honest", "honest_dedup"}
    colors = ["#2a9d8f" if s in baselines else "#8d99ae" for s in d["scenario"]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(d["scenario"], d["test_auc"], color=colors)
    ax.set_xlabel("Test ROC AUC")
    ax.set_xlim(0.6, 1.02)
    ax.set_title("Higher is not better: how evaluation choices inflate AUC (baselines = green)")
    for bar, row in zip(bars, d.itertuples()):
        if row.scenario in baselines:
            label = "baseline"
        else:
            label = f"+{row.inflation:.3f} vs {row.baseline}"
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_roc_pr(y, pred_test: dict, p_lite_test) -> plt.Figure:
    """model_02: test ROC and PR curves for rate table, the three models and the lite model."""
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    series = dict(pred_test)
    series["lite"] = np.asarray(p_lite_test)
    for name, p in series.items():
        c = _MODEL_COLORS.get(name, "#333333")
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, p):.3f})", color=c)
        prec, rec, _ = precision_recall_curve(y, p)
        ax2.plot(rec, prec, label=f"{name} ({average_precision_score(y, p):.3f})", color=c)
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC (test)"); ax1.legend(fontsize=8)
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision–Recall (test)"); ax2.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_calibration(y, raw_test: dict, pred_test: dict, final_name: str, bins: int = 10) -> plt.Figure:
    """model_03: reliability curves (raw vs calibrated) for the final model and LightGBM."""
    from sklearn.metrics import brier_score_loss
    set_style()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    styles = {"raw": ":", "calibrated": "-"}
    for name in dict.fromkeys([final_name, "lightgbm"]):
        for kind, preds in [("raw", raw_test.get(name)), ("calibrated", pred_test.get(name))]:
            if preds is None:
                continue
            d = pd.DataFrame({"y": y, "p": preds})
            d["bin"] = pd.qcut(d["p"], q=bins, labels=False, duplicates="drop")
            g = d.groupby("bin").agg(mp=("p", "mean"), ob=("y", "mean"))
            brier = brier_score_loss(y, preds)
            ece = _ece_from_preds(y, preds, bins)
            ax.plot(g["mp"], g["ob"], marker="o", ls=styles[kind],
                    color=_MODEL_COLORS.get(name, "#333"),
                    label=f"{name} {kind} (Brier {brier:.3f}, ECE {ece:.3f})")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed cancel rate")
    ax.set_title("Reliability curves (test)"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_auc_vs_value(comparison: "pd.DataFrame", refs: dict, boot=None) -> plt.Figure:
    """model_04 (headline): test AUC vs test policy value, with a zoomed CI panel on the models."""
    set_style()
    eur = mticker.FuncFormatter(lambda v, _: f"€{v/1e6:.2f}M")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5))

    # Left: all models + baselines, with non-overlapping labels
    label_off = {"rate_table": (8, -4), "logreg": (8, 8),
                 "random_forest": (8, -14), "lightgbm": (8, 8)}
    for _, r in comparison.iterrows():
        c = _MODEL_COLORS.get(r["model"], "#333")
        ax1.scatter(r["roc_auc"], r["test_value"], s=90, color=c, zorder=3)
        ax1.annotate(r["model"], (r["roc_auc"], r["test_value"]),
                     xytext=label_off.get(r["model"], (8, 6)),
                     textcoords="offset points", fontsize=9)
    ax1.axhline(refs["act_on_everyone"], ls="--", color="#8d99ae", label="act on everyone")
    ax1.axhline(refs["perfect_foresight"], ls=":", color="#111", label="perfect foresight")
    ax1.set_xlabel("Test ROC AUC"); ax1.set_ylabel("Test policy value (EUR)")
    ax1.yaxis.set_major_formatter(eur)
    ax1.set_title("All models and reference policies")
    ax1.legend(fontsize=8, loc="center right")

    # Right: zoom on the three models with 95% bootstrap CI bars on both axes
    if boot is not None:
        b = boot[boot["model"].isin(["logreg", "random_forest", "lightgbm"])]
        for _, r in b.iterrows():
            c = _MODEL_COLORS.get(r["model"], "#333")
            ax2.errorbar(
                r["auc_mean"], r["value_mean"],
                xerr=[[r["auc_mean"] - r["auc_lo"]], [r["auc_hi"] - r["auc_mean"]]],
                yerr=[[r["value_mean"] - r["value_lo"]], [r["value_hi"] - r["value_mean"]]],
                fmt="o", color=c, capsize=4, markersize=8, elinewidth=1.5, zorder=3)
            ax2.annotate(r["model"], (r["auc_mean"], r["value_mean"]),
                         xytext=(8, 6), textcoords="offset points", fontsize=9)
        ax2.set_xlabel("Test ROC AUC (95% CI)")
        ax2.set_ylabel("Test policy value (EUR, 95% CI)")
        ax2.yaxis.set_major_formatter(eur)
        ax2.set_title("Zoom: three models with 95% bootstrap CIs")
    fig.suptitle("Higher AUC did not mean more money", fontsize=13, y=1.00)
    fig.tight_layout()
    return fig


def fig_model_value_sensitivity(sens: "pd.DataFrame", recovery: float = 0.30) -> plt.Figure:
    """model_05: test value vs friction (at the given recovery) per model, plus act on everyone."""
    set_style()
    d = sens[np.isclose(sens["recovery"], recovery)]
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, g in d.groupby("model"):
        g = g.sort_values("friction")
        ax.plot(g["friction"], g["test_value"], marker="o",
                color=_MODEL_COLORS.get(name, "#333"), label=name)
    ae = d.groupby("friction")["act_on_everyone"].first()
    ax.plot(ae.index, ae.values, "k--", label="act on everyone")
    ax.set_xlabel("Friction (share of value lost on a false flag)")
    ax.set_ylabel("Test policy value (EUR)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"€{v/1e6:.2f}M"))
    ax.set_title(f"Value vs friction (recovery = {recovery})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_threshold_curve(y, p, value, tgrid, thresholds: dict, recovery, friction) -> plt.Figure:
    """model_06: final model test value vs threshold, with t_medium and t_high marked."""
    from erfp.decision import policy_value
    set_style()
    vals = [policy_value(p, y, value, float(t), recovery, friction) for t in tgrid]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(tgrid, vals, color="#2a9d8f")
    ax.axvline(thresholds["medium"], ls="--", color="#e76f51",
               label=f"t_medium = {thresholds['medium']:.2f}")
    ax.axvline(thresholds["high"], ls=":", color="#264653",
               label=f"t_high = {thresholds['high']:.2f}")
    ax.set_xlabel("Probability threshold"); ax.set_ylabel("Test policy value (EUR)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"€{v/1e6:.2f}M"))
    ax.set_title("Final model: value vs action threshold (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_shap_importance(shap_global: "pd.DataFrame") -> plt.Figure:
    """model_07: top 15 original columns by mean |SHAP| (LightGBM, and final model if different)."""
    set_style()
    models = list(dict.fromkeys(shap_global["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), squeeze=False)
    for ax, m in zip(axes[0], models):
        d = shap_global[shap_global["model"] == m].nlargest(15, "mean_abs_shap").iloc[::-1]
        ax.barh(d["feature"], d["mean_abs_shap"], color="#2a9d8f")
        ax.set_title(f"{m}: top features by mean |SHAP|")
        ax.set_xlabel("mean |SHAP|")
    fig.tight_layout()
    return fig


def fig_model_shap_beeswarm(sv, Xt: "pd.DataFrame") -> plt.Figure:
    """model_08: SHAP beeswarm of the top 12 one-hot-level features (readable names)."""
    import shap
    set_style()
    shap.summary_plot(np.asarray(sv), Xt, max_display=12, show=False, plot_size=(10, 7))
    fig = plt.gcf()
    fig.suptitle("SHAP beeswarm (LightGBM, test sample)", y=1.02, fontsize=11)
    return fig


def fig_model_risk_bands(risk_bands: "pd.DataFrame") -> plt.Figure:
    """model_09: per hotel, test bookings per band (bars) and actual cancel rate per band (line)."""
    set_style()
    order = ["low", "medium", "high"]
    hotels = list(risk_bands["hotel"].unique())
    fig, axes = plt.subplots(1, len(hotels), figsize=(6.5 * len(hotels), 5), squeeze=False)
    for ax, hotel in zip(axes[0], hotels):
        d = (risk_bands[risk_bands["hotel"] == hotel]
             .set_index("band").reindex(order))
        ax2 = ax.twinx()
        ax.bar(order, d["bookings"], color=HOTEL_COLORS.get(hotel, "#2a9d8f"), alpha=0.8)
        ax2.plot(order, d["cancel_rate"], "k--o")
        ax.grid(True, axis="y"); ax2.grid(False)
        ax.set_ylabel("Bookings"); ax2.set_ylabel("Actual cancel rate")
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title(hotel); ax.set_xlabel("Risk band")
    fig.suptitle("Risk bands: volume (bars) and actual cancel rate (line), test", y=1.02)
    fig.tight_layout()
    return fig


def fig_model_lite_vs_full(comparison, final_name, lite_info, value_kept) -> plt.Figure:
    """model_10: AUC and share of the full model's value kept — full, lite, lite + advance_paid."""
    set_style()
    full_auc = float(comparison.loc[comparison["model"] == final_name, "roc_auc"].iloc[0])
    aucs = [full_auc, lite_info["auc_chosen"], lite_info["auc_with_advance_paid"]]
    labels = ["full", "lite", "lite + advance_paid"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    bars = ax1.bar(labels, aucs, color=["#2a9d8f", "#264653", "#adb5bd"])
    bars[2].set_hatch("//")
    for b, a in zip(bars, aucs):
        ax1.text(b.get_x() + b.get_width() / 2, a + 0.005, f"{a:.3f}", ha="center", fontsize=9)
    ax1.set_ylabel("Test ROC AUC"); ax1.set_title("AUC: full vs lite")
    ax1.set_ylim(0.6, 1.0)
    ax1.text(2, 0.63, "artifact, not used", ha="center", fontsize=8, style="italic")
    vk = [1.0, float(value_kept)]
    vb = ax2.bar(["full", "lite"], vk, color=["#2a9d8f", "#264653"])
    for b, a in zip(vb, vk):
        ax2.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.0%}", ha="center", fontsize=9)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax2.set_ylabel("Share of full model's policy value"); ax2.set_title("Value kept by the lite model")
    fig.tight_layout()
    return fig


def fig_model_nightly_check(nightly: "pd.DataFrame", hotel: str = "Resort Hotel") -> plt.Figure:
    """model_11: expected vs actual cancelled rooms per night (final model and rate table)."""
    set_style()
    d = nightly[nightly["hotel"] == hotel].sort_values("date")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(d["date"], d["actual"], color="#111", lw=1.2, label="actual")
    ax.plot(d["date"], d["expected_final"], color="#2a9d8f", lw=1.0, alpha=0.9, label="expected (final model)")
    ax.plot(d["date"], d["expected_rate"], color="#e76f51", lw=1.0, alpha=0.8, label="expected (rate table)")
    ax.set_xlabel("Night"); ax.set_ylabel("Cancelled rooms")
    ax.set_title(f"{hotel}: expected vs actual cancelled rooms per night (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_model_imbalance(imbalance: "pd.DataFrame") -> plt.Figure:
    """model_12: test AUC and Brier for none/class_weight/smote (logreg and lightgbm)."""
    set_style()
    methods = ["none", "class_weight", "smote"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(methods)); w = 0.35
    for i, model in enumerate(["logreg", "lightgbm"]):
        d = imbalance[imbalance["model"] == model].set_index("imbalance").reindex(methods)
        ax1.bar(x + (i - 0.5) * w, d["test_auc"], width=w, label=model,
                color=_MODEL_COLORS.get(model))
        ax2.bar(x + (i - 0.5) * w, d["brier"], width=w, label=model,
                color=_MODEL_COLORS.get(model))
    for ax, title, ylab in [(ax1, "Test ROC AUC", "AUC"), (ax2, "Test Brier (lower better)", "Brier")]:
        ax.set_xticks(x); ax.set_xticklabels(methods); ax.set_title(title)
        ax.set_ylabel(ylab); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def make_model_figures(art: dict) -> list[Path]:
    """Generate all 12 cancellation-model figures from the artifacts dict; return paths."""
    paths = []
    paths.append(savefig(fig_model_leakage_audit(art["leakage"]), "model_01_leakage_audit"))
    paths.append(savefig(fig_model_roc_pr(art["y_test"], art["pred_test"], art["p_lite_test"]),
                         "model_02_roc_pr"))
    paths.append(savefig(fig_model_calibration(art["y_test"], art["raw_test"], art["pred_test"],
                                               art["final_name"]), "model_03_calibration"))
    paths.append(savefig(fig_model_auc_vs_value(art["comparison"], art["refs"], art.get("boot")),
                         "model_04_auc_vs_value"))
    paths.append(savefig(fig_model_value_sensitivity(art["sens"]), "model_05_value_sensitivity"))
    paths.append(savefig(fig_model_threshold_curve(
        art["y_test"], art["pred_test"][art["final_name"]], art["value_t"], art["tgrid"],
        art["thresholds"][art["final_name"]], art["rec"], art["fri"]), "model_06_threshold_curve"))
    paths.append(savefig(fig_model_shap_importance(art["shap_global"]), "model_07_shap_importance"))
    paths.append(savefig(fig_model_shap_beeswarm(art["sv_bee"], art["Xt_bee"]), "model_08_shap_beeswarm"))
    paths.append(savefig(fig_model_risk_bands(art["risk_bands"]), "model_09_risk_bands"))
    paths.append(savefig(fig_model_lite_vs_full(art["comparison"], art["final_name"],
                                                art["lite_info"], art["lite_value_kept"]),
                         "model_10_lite_vs_full"))
    paths.append(savefig(fig_model_nightly_check(art["nightly"]), "model_11_nightly_check"))
    paths.append(savefig(fig_model_imbalance(art["imbalance"]), "model_12_imbalance"))
    return paths


# ---------------------------------------------------------------------------
# Demand-forecast figures (fc_01 .. fc_08)
# ---------------------------------------------------------------------------

def fig_fc_booking_curves(curve, leads) -> plt.Figure:
    """fc_01: share of final rooms on the books vs days before arrival, per hotel, one line per season."""
    set_style()
    hotels = list(curve["hotel"].unique())
    fig, axes = plt.subplots(1, len(hotels), figsize=(6.5 * len(hotels), 5), squeeze=False)
    for ax, hotel in zip(axes[0], hotels):
        d = curve[curve["hotel"] == hotel]
        for season, g in d.groupby("season"):
            g = g.sort_values("lead", ascending=False)
            ax.plot(g["lead"], g["mean_share"], marker="o", label=season)
        ax.invert_xaxis()
        ax.set_xlabel("Days before arrival (lead)")
        ax.set_ylabel("Share of final rooms on the books")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title(hotel); ax.legend(fontsize=8, title="season")
    fig.suptitle("Booking curves: how early each hotel fills", y=1.02)
    fig.tight_layout()
    return fig


def fig_fc_error_by_lead(test_scores) -> plt.Figure:
    """fc_02: test MAE vs lead per booking method, one panel per hotel; seasonal_naive flat reference."""
    set_style()
    hotels = list(test_scores["hotel"].unique())
    fig, axes = plt.subplots(1, len(hotels), figsize=(6.5 * len(hotels), 5), squeeze=False)
    for ax, hotel in zip(axes[0], hotels):
        d = test_scores[test_scores["hotel"] == hotel]
        for method, g in d.groupby("method"):
            g = g.sort_values("lead")
            style = "k--" if method == "seasonal_naive" else "-o"
            ax.plot(g["lead"], g["mae"], style if method == "seasonal_naive" else "-o",
                    label=method)
        ax.set_xlabel("Lead (days before the night)"); ax.set_ylabel("Test MAE (rooms/night)")
        ax.set_title(hotel); ax.legend(fontsize=7)
    fig.suptitle("Forecast error by lead and method (test)", y=1.02)
    fig.tight_layout()
    return fig


def fig_fc_resort_test_forecast(bf_plan, selected, capacity, planning_lead, hotel="Resort Hotel") -> plt.Figure:
    """fc_03: Resort test window — actual vs otb_30, selected method and seasonal_naive, with capacity."""
    set_style()
    d = bf_plan[bf_plan["hotel"] == hotel].sort_values("date")
    sel = selected[(selected["hotel"] == hotel) & (selected["lead"] == planning_lead)]
    sel_method = sel["method"].iloc[0] if len(sel) else "pickup_regression"
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(d["date"], d["actual"], color="#111", lw=1.4, label="actual")
    ax.plot(d["date"], d["otb_only"], color="#8d99ae", lw=1.0, label=f"otb_{planning_lead}")
    ax.plot(d["date"], d[sel_method], color="#2a9d8f", lw=1.1, label=f"selected ({sel_method})")
    ax.plot(d["date"], d["seasonal_naive"], color="#e76f51", lw=1.0, ls="--", label="seasonal_naive")
    ax.axhline(capacity.get(hotel, np.nan), color="#999", ls=":", label="capacity")
    ax.set_xlabel("Night"); ax.set_ylabel("Rooms"); ax.set_title(f"{hotel}: forecast at lead {planning_lead} (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_fc_ts_models(ts_example, otb) -> plt.Figure:
    """fc_04: fixed-origin time-series forecasts vs actual per hotel (test), with 80% intervals."""
    set_style()
    hotels = list(ts_example.keys())
    fig, axes = plt.subplots(len(hotels), 1, figsize=(12, 4.5 * len(hotels)), squeeze=False)
    for ax, hotel in zip(axes[:, 0], hotels):
        act = otb[otb["hotel"] == hotel].set_index("date")["final"]
        tsf = ts_example[hotel]
        dmin, dmax = tsf["date"].min(), tsf["date"].max()
        a = act[(act.index >= dmin) & (act.index <= dmax)]
        ax.plot(a.index, a.values, color="#111", lw=1.3, label="actual")
        for method, g in tsf.groupby("method"):
            ax.plot(g["date"], g["forecast"], lw=1.0, label=method)
            if g["lower"].notna().any():
                ax.fill_between(g["date"], g["lower"], g["upper"], alpha=0.15)
        ax.set_title(hotel); ax.set_ylabel("Rooms"); ax.legend(fontsize=7)
    axes[-1, 0].set_xlabel("Night")
    fig.suptitle("Time-series models vs actual (test, fixed origin)", y=1.01)
    fig.tight_layout()
    return fig


def fig_fc_cancel_rate_monthly(crf) -> plt.Figure:
    """fc_05: actual monthly cancel rate per hotel with h=1 forecasts (model_mean, seasonal_naive, seasonal_trend)."""
    set_style()
    d = crf[crf["horizon"] == 1].copy()
    hotels = list(d["hotel"].unique())
    show = ["model_mean", "seasonal_naive", "seasonal_trend"]
    fig, axes = plt.subplots(len(hotels), 1, figsize=(12, 4.2 * len(hotels)), squeeze=False)
    for ax, hotel in zip(axes[:, 0], hotels):
        dh = d[d["hotel"] == hotel]
        base = dh.drop_duplicates("target_month").sort_values("target_month")
        ax.plot(base["target_month"], base["actual"], "k-o", lw=1.4, label="actual")
        for method in show:
            g = dh[dh["method"] == method].sort_values("target_month")
            ax.plot(g["target_month"], g["forecast"], marker=".", label=method)
        ax.set_title(hotel); ax.set_ylabel("Cancel rate")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.tick_params(axis="x", rotation=60, labelsize=7); ax.legend(fontsize=7)
    fig.suptitle("Monthly cancellation rate: actual vs h=1 forecasts", y=1.01)
    fig.tight_layout()
    return fig


def fig_fc_recalibration_nightly(recal_nightly, hotel="Resort Hotel") -> plt.Figure:
    """fc_06: Resort test nights — actual cancelled rooms vs expected before and after recalibration."""
    set_style()
    fig, ax = plt.subplots(figsize=(12, 5))
    after = recal_nightly["after"]
    da = after[after["hotel"] == hotel].sort_values("date")
    ax.plot(da["date"], da["actual"], color="#111", lw=1.4, label="actual")
    if recal_nightly.get("before") is not None:
        db = recal_nightly["before"]
        db = db[db["hotel"] == hotel].sort_values("date")
        ax.plot(db["date"], db["expected"], color="#8d99ae", lw=1.0, label="expected (before)")
    ax.plot(da["date"], da["expected"], color="#2a9d8f", lw=1.1, label="expected (after recalibration)")
    ax.set_xlabel("Night"); ax.set_ylabel("Cancelled rooms")
    ax.set_title(f"{hotel}: expected vs actual cancelled rooms per night")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_fc_weekly_demand(weekly, capacity) -> plt.Figure:
    """fc_07: test weeks — forecast vs actual room-nights per hotel with capacity."""
    set_style()
    hotels = list(weekly["hotel"].unique())
    fig, axes = plt.subplots(len(hotels), 1, figsize=(12, 4.2 * len(hotels)), squeeze=False)
    for ax, hotel in zip(axes[:, 0], hotels):
        d = weekly[weekly["hotel"] == hotel].sort_values("week_start")
        ax.plot(d["week_start"], d["actual_room_nights"], "k-o", lw=1.3, label="actual")
        ax.plot(d["week_start"], d["forecast_room_nights"], color="#2a9d8f", marker="s",
                lw=1.1, label="forecast")
        ax.plot(d["week_start"], d["capacity_room_nights"], color="#999", ls=":", label="capacity")
        ax.set_title(hotel); ax.set_ylabel("Room-nights / week"); ax.legend(fontsize=8)
    axes[-1, 0].set_xlabel("Week (Mon)")
    fig.suptitle("Weekly demand: forecast vs actual (channel-plan input)", y=1.01)
    fig.tight_layout()
    return fig


def fig_fc_forward_forecast(forward, otb, capacity, weeks_back=12) -> plt.Figure:
    """fc_08: 13-week forward daily forecast per hotel with 80% interval, last 12 weeks of actuals, capacity."""
    set_style()
    hotels = list(forward["hotel"].unique())
    fig, axes = plt.subplots(len(hotels), 1, figsize=(12, 4.2 * len(hotels)), squeeze=False)
    for ax, hotel in zip(axes[:, 0], hotels):
        d = forward[(forward["hotel"] == hotel) & (forward["freq"] == "daily")].sort_values("date")
        act = otb[otb["hotel"] == hotel].set_index("date")["final"]
        tail = act[act.index > act.index.max() - pd.Timedelta(days=weeks_back * 7)]
        ax.plot(tail.index, tail.values, color="#111", lw=1.2, label="actual (recent)")
        ax.plot(d["date"], d["forecast"], color="#2a9d8f", lw=1.1, label="forward forecast")
        if d["lower"].notna().any():
            ax.fill_between(d["date"], d["lower"], d["upper"], alpha=0.2, label="80% interval")
        ax.axhline(capacity.get(hotel, np.nan), color="#999", ls=":", label="capacity")
        ax.set_title(hotel); ax.set_ylabel("Rooms"); ax.legend(fontsize=8)
    axes[-1, 0].set_xlabel("Night")
    fig.suptitle("13-week forward forecast", y=1.01)
    fig.tight_layout()
    return fig


def make_forecast_figures(curve, test_scores, selected, otb, booking_test, ts_scores,
                          ts_example, crf, recal_nightly, weekly, forward, capacity,
                          planning_lead) -> list[Path]:
    """Generate all eight forecast figures and return their paths."""
    leads = sorted(test_scores["lead"].unique())
    paths = []
    paths.append(savefig(fig_fc_booking_curves(curve, leads), "fc_01_booking_curves"))
    paths.append(savefig(fig_fc_error_by_lead(test_scores), "fc_02_error_by_lead"))
    paths.append(savefig(fig_fc_resort_test_forecast(booking_test[planning_lead], selected,
                                                     capacity, planning_lead), "fc_03_resort_test_forecast"))
    paths.append(savefig(fig_fc_ts_models(ts_example, otb), "fc_04_ts_models"))
    paths.append(savefig(fig_fc_cancel_rate_monthly(crf), "fc_05_cancel_rate_monthly"))
    paths.append(savefig(fig_fc_recalibration_nightly(recal_nightly), "fc_06_recalibration_nightly"))
    paths.append(savefig(fig_fc_weekly_demand(weekly, capacity), "fc_07_weekly_demand"))
    paths.append(savefig(fig_fc_forward_forecast(forward, otb, capacity), "fc_08_forward_forecast"))
    return paths


# ---------------------------------------------------------------------------
# Policy-tests figures (pol_01 .. pol_09)
# ---------------------------------------------------------------------------

def fig_pol_channel_effects(effects: "pd.DataFrame") -> plt.Figure:
    """pol_01: raw diff, matched ATT, IPW ATT, AIPW ATE with 95% CIs, overall and per hotel."""
    set_style()
    d = effects.copy()
    nice = {("raw_diff", "overall"): "Raw gap",
            ("matched_att", "overall"): "Matched (ATT)",
            ("ipw_att", "overall"): "Weighted (ATT)",
            ("aipw_ate", "overall"): "Doubly robust (ATE)",
            ("matched_att", "City Hotel"): "Matched: City",
            ("matched_att", "Resort Hotel"): "Matched: Resort"}
    d["label"] = [nice.get((m, s), f"{m} ({s})")
                  for m, s in zip(d["method"], d["scope"])]
    d = d.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.5 * len(d))))
    y = np.arange(len(d))
    est = d["estimate"].to_numpy() * 100
    lo = (d["estimate"] - d["lo"]).to_numpy() * 100
    hi = (d["hi"] - d["estimate"]).to_numpy() * 100
    err = np.vstack([np.nan_to_num(lo), np.nan_to_num(hi)])
    ax.errorbar(est, y, xerr=err, fmt="o", color="#2a9d8f", capsize=4)
    ax.axvline(0, color="#999", ls=":")
    ax.set_yticks(y); ax.set_yticklabels(d["label"], fontsize=8)
    ax.set_xlabel("Effect on cancellation (percentage points)")
    ax.set_title("Channel effect: raw gap vs adjusted estimates (95% CI)")
    fig.tight_layout()
    return fig


def fig_pol_balance(balance: "pd.DataFrame", top: int = 20) -> plt.Figure:
    """pol_02: love plot of |SMD| per covariate before vs after matching, with the 0.1 line."""
    set_style()
    d = balance.head(top).iloc[::-1]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.4 * len(d))))
    ax.scatter(d["abs_smd_before"], y, color="#e76f51", label="before")
    ax.scatter(d["abs_smd_after"], y, color="#2a9d8f", label="after")
    ax.axvline(0.1, color="#999", ls="--", label="0.1 threshold")
    ax.set_yticks(y); ax.set_yticklabels(d["covariate"], fontsize=7)
    ax.set_xlabel("|standardised mean difference|")
    ax.set_title("Covariate balance before vs after matching")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pol_propensity_overlap(ps, T, matched: "pd.DataFrame") -> plt.Figure:
    """pol_03: propensity distributions, direct vs online agent, before and after matching."""
    set_style()
    ps = np.asarray(ps); T = np.asarray(T)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    bins = np.linspace(0, 1, 30)
    ax1.hist(ps[T == 1], bins=bins, alpha=0.6, color="#2a9d8f", label="direct", density=True)
    ax1.hist(ps[T == 0], bins=bins, alpha=0.6, color="#e76f51", label="online agent", density=True)
    ax1.set_title("Before matching"); ax1.set_xlabel("propensity score"); ax1.legend(fontsize=8)
    pt = ps[matched["treated_idx"].to_numpy()]
    pc = ps[matched["control_idx"].to_numpy()]
    ax2.hist(pt, bins=bins, alpha=0.6, color="#2a9d8f", label="direct (matched)", density=True)
    ax2.hist(pc, bins=bins, alpha=0.6, color="#e76f51", label="matched controls", density=True)
    ax2.set_title("After matching"); ax2.set_xlabel("propensity score"); ax2.legend(fontsize=8)
    fig.suptitle("Propensity overlap", y=1.02)
    fig.tight_layout()
    return fig


def fig_pol_refutation(refutation: "pd.DataFrame") -> plt.Figure:
    """pol_04: estimate, both placebos and the other refuters (placebos should be about 0)."""
    set_style()
    nice = {"placebo_treatment_refuter": "DoWhy placebo\n(linear reg.)",
            "manual_placebo_ipw": "Permutation placebo\n(IPW ATT)",
            "random_common_cause": "Random\ncommon cause",
            "data_subset_refuter": "Data subset"}
    placebos = {"placebo_treatment_refuter", "manual_placebo_ipw"}
    d = refutation.copy()
    est = d.loc[d["refuter"] == "estimate", "new_effect"]
    est_val = (float(est.iloc[0]) if len(est)
               else (d["new_effect"].dropna().iloc[0] if d["new_effect"].notna().any() else 0.0))
    d = d[d["refuter"] != "estimate"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(est_val * 100, color="#2a9d8f", ls="-", label=f"estimate ({est_val*100:.1f} pts)")
    ax.axhline(0, color="#999", ls=":")
    x = np.arange(len(d))
    colors = ["#e9c46a" if r in placebos else "#8d99ae" for r in d["refuter"]]
    ax.bar(x, d["new_effect"] * 100, color=colors)
    if "lo" in d.columns and d["lo"].notna().any():
        for i, row in d.iterrows():
            if pd.notna(row.get("lo")):
                ax.errorbar(i, row["new_effect"] * 100,
                            yerr=[[(row["new_effect"] - row["lo"]) * 100],
                                  [(row["hi"] - row["new_effect"]) * 100]],
                            fmt="none", ecolor="#333", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([nice.get(r, r) for r in d["refuter"]], fontsize=8)
    ax.set_ylabel("Effect (percentage points)")
    ax.set_title("Refutation: estimate vs placebos and other refuters (placebos ≈ 0)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pol_power_curves(power_sim, baseline, rel_effects, design_effect, alpha, power) -> plt.Figure:
    """pol_05: analytic power vs n per arm for each relative effect, with simulated points (plain/adjusted)."""
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    ns = np.arange(50, 3200, 50)
    for rel in rel_effects:
        h = abs(proportion_effectsize(baseline, baseline * (1 - rel)))
        pw = NormalIndPower().power(h, nobs1=ns, alpha=alpha, ratio=1.0, alternative="two-sided")
        ax.plot(ns, pw, label=f"analytic, rel {rel:.0%}")
    ax.scatter(power_sim["n_per_arm"], power_sim["power_plain"], color="#e76f51",
               zorder=3, label=f"sim plain (rel {design_effect:.0%})")
    ax.scatter(power_sim["n_per_arm"], power_sim["power_adjusted"], color="#2a9d8f",
               marker="^", zorder=3, label=f"sim adjusted (rel {design_effect:.0%})")
    ax.axhline(power, color="#999", ls="--", label=f"{power:.0%} power")
    ax.set_xlabel("n per arm"); ax.set_ylabel("power")
    ax.set_title("Reconfirmation power curves"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pol_test_durations(plan: "pd.DataFrame") -> plt.Figure:
    """pol_06: guardrail-aware weeks per test and relative effect, 184-room vs 100-room resort."""
    set_style()
    d = plan.copy()
    d["label"] = d["test"] + " " + (d["relative_effect"] * 100).round().astype(int).astype(str) + "%"
    if "binding" in d.columns:                       # mark rows where the guardrail sets the duration
        d["label"] = d["label"] + np.where(d["binding"] == "guardrail", " (g)", "")
    x = np.arange(len(d)); w = 0.4
    fig, ax = plt.subplots(figsize=(max(9, 0.6 * len(d)), 5))
    ax.bar(x - w / 2, d["weeks_184"], w, label="184 rooms", color="#2a9d8f")
    ax.bar(x + w / 2, d["weeks_100"], w, label="100 rooms", color="#e76f51")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(d["label"], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("weeks (log scale)")
    ax.set_title("Test duration by scenario (binding constraint; (g) = guardrail-bound)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pol_peeking(peeking: "pd.DataFrame") -> plt.Figure:
    """pol_07: false-positive rate vs number of looks, with the 5% line."""
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(peeking["looks"], peeking["false_positive_rate"], "o-", color="#e76f51")
    ax.axhline(0.05, color="#999", ls="--", label="5%")
    ax.set_xlabel("number of looks"); ax.set_ylabel("false-positive rate")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title("Peeking inflates false positives"); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pol_simulated_experiment(sim_exp: "pd.DataFrame") -> plt.Figure:
    """pol_08: the simulated reconfirmation trial — control vs treatment rates, effect with CI, both analyses."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    row = sim_exp.iloc[0]
    ax1.bar(["control", "treatment"], [row["control_rate"], row["treatment_rate"]],
            color=["#8d99ae", "#2a9d8f"])
    ax1.set_ylabel("cancellation rate"); ax1.set_title("Simulated arms")
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    y = np.arange(len(sim_exp))
    est = sim_exp["effect"].to_numpy() * 100
    err = np.vstack([(sim_exp["effect"] - sim_exp["lo"]).to_numpy() * 100,
                     (sim_exp["hi"] - sim_exp["effect"]).to_numpy() * 100])
    ax2.errorbar(est, y, xerr=err, fmt="o", color="#2a9d8f", capsize=4)
    ax2.axvline(0, color="#999", ls=":")
    ax2.set_yticks(y); ax2.set_yticklabels(sim_exp["analysis"])
    ax2.set_xlabel("estimated effect (pts)"); ax2.set_title("Effect with 95% CI")
    fig.tight_layout()
    return fig


def fig_pol_deposit_evidence(deposit_check: "pd.DataFrame") -> plt.Figure:
    """pol_09: Refundable and Non-Refund vs No-Deposit, raw vs matched, labelled not-decision-grade/artifact."""
    set_style()
    d = deposit_check.copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(d))
    if "matched_att" in d.columns:
        est = d["matched_att"].to_numpy() * 100
        lo = (d["matched_att"] - d.get("lo", d["matched_att"])).to_numpy() * 100
        hi = (d.get("hi", d["matched_att"]) - d["matched_att"]).to_numpy() * 100
        ax.errorbar(est, y, xerr=np.vstack([np.nan_to_num(lo), np.nan_to_num(hi)]),
                    fmt="o", color="#2a9d8f", capsize=4, label="matched ATT")
    if "raw_diff" in d.columns:
        ax.scatter(d["raw_diff"] * 100, y, color="#e76f51", marker="x", label="raw diff")
    ax.axvline(0, color="#999", ls=":")

    def _lab(r):
        if "label" in r and isinstance(r["label"], str):
            tag = r["label"]
        else:
            tag = "decision-grade" if r.get("decision_grade") else "NOT decision-grade"
        return f"{r['comparison']} (n_tr={int(r['n_treated'])}, {tag})"
    labels = [_lab(r) for _, r in d.iterrows()]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("effect on cancellation (pts)")
    ax.set_title("Deposit checks: matching cannot repair the Non-Refund artifact")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def make_policy_figures(effects, balance, ps, T, matched, refutation, power_sim, plan,
                        peeking, sim_exp, deposit_check, design_effect, baseline) -> list[Path]:
    """Generate all nine policy figures and return their paths."""
    cfg = load_config()["experiments"]
    rel_effects = cfg["tests"]["reconfirmation"]["relative_effects"]
    paths = []
    paths.append(savefig(fig_pol_channel_effects(effects), "pol_01_channel_effects"))
    paths.append(savefig(fig_pol_balance(balance), "pol_02_balance"))
    paths.append(savefig(fig_pol_propensity_overlap(ps, T, matched), "pol_03_propensity_overlap"))
    paths.append(savefig(fig_pol_refutation(refutation), "pol_04_refutation"))
    paths.append(savefig(fig_pol_power_curves(power_sim, baseline, rel_effects, design_effect,
                                              cfg["alpha"], cfg["power"]), "pol_05_power_curves"))
    paths.append(savefig(fig_pol_test_durations(plan), "pol_06_test_durations"))
    paths.append(savefig(fig_pol_peeking(peeking), "pol_07_peeking"))
    paths.append(savefig(fig_pol_simulated_experiment(sim_exp), "pol_08_simulated_experiment"))
    paths.append(savefig(fig_pol_deposit_evidence(deposit_check), "pol_09_deposit_evidence"))
    return paths


# ---------------------------------------------------------------------------
# Pricing figures (pr_01 .. pr_08)
# ---------------------------------------------------------------------------

SEASON_COLORS = {"peak": "#e76f51", "shoulder": "#e9c46a", "off": "#2a9d8f"}


def fig_pr_price_follows_demand(hw_panel: "pd.DataFrame") -> plt.Figure:
    """pr_01: weekly mean ADR vs weekly room-nights per hotel, coloured by season, with a naive fit."""
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, hotel in zip(axes, _HOTELS):
        d = hw_panel[hw_panel["hotel"] == hotel]
        for s, g in d.groupby("season", observed=True):
            ax.scatter(g["Q"], g["P"], s=14, alpha=0.6,
                       color=SEASON_COLORS.get(str(s), "#8d99ae"), label=str(s))
        if len(d) > 2:
            b, a = np.polyfit(d["Q"], d["P"], 1)
            xs = np.linspace(d["Q"].min(), d["Q"].max(), 50)
            ax.plot(xs, a + b * xs, color="#264653", lw=2,
                    label=f"fit (slope {b:+.3f})")
        ax.set_title(hotel); ax.set_xlabel("weekly room-nights")
        ax.set_ylabel("weekly mean ADR (EUR)"); ax.legend(fontsize=7)
    fig.suptitle("Price follows demand: higher weeks carry higher ADR", y=1.02)
    fig.tight_layout()
    return fig


def fig_pr_elasticity_estimates(naive, panel, mseg, break_even_band) -> plt.Figure:
    """pr_02: coefficient plot (naive, room-type panel, market-segment) with the break-even band."""
    set_style()
    rows = []
    for _, r in naive.iterrows():
        rows.append((f"naive: {r['name']}", r["elasticity"], r["lo"], r["hi"]))
    for _, r in panel.iterrows():
        rows.append((f"room-type: {r['scope']}", r["elasticity"], r["lo"], r["hi"]))
    for _, r in mseg.iterrows():
        rows.append((f"market-seg: {r['hotel']}", r["elasticity"], r["lo"], r["hi"]))
    d = pd.DataFrame(rows, columns=["label", "est", "lo", "hi"]).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, max(5, 0.42 * len(d))))
    y = np.arange(len(d))
    ax.axvspan(break_even_band[0], break_even_band[1], color="#e9c46a", alpha=0.3,
               label=f"break-even ({break_even_band[1]:.2f} to {break_even_band[0]:.2f})")
    ax.axvline(0, color="#999", ls=":")
    err = np.vstack([np.nan_to_num((d["est"] - d["lo"]).to_numpy()),
                     np.nan_to_num((d["hi"] - d["est"]).to_numpy())])
    colors = ["#2a9d8f" if e < 0 else "#e76f51" for e in d["est"]]
    ax.errorbar(d["est"], y, xerr=err, fmt="o", ecolor="#8d99ae", capsize=3, linestyle="none")
    ax.scatter(d["est"], y, color=colors, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d["label"], fontsize=8)
    ax.set_xlabel("elasticity (lp coefficient)")
    ax.set_title("Elasticity estimates with 95% CIs (negative = a discount could add demand)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def fig_pr_robustness(robustness: "pd.DataFrame") -> plt.Figure:
    """pr_03: Resort elasticity vs minimum cell size, plus the placebo coefficient with CI."""
    set_style()
    d = robustness[robustness["hotel"] == "Resort Hotel"]
    mc = d[d["check"] == "min_cell"].sort_values("param")
    pl = d[d["check"] == "placebo_next_week"]
    fig, ax = plt.subplots(figsize=(9, 5))
    err = np.vstack([(mc["elasticity"] - mc["lo"]).to_numpy(),
                     (mc["hi"] - mc["elasticity"]).to_numpy()])
    ax.errorbar(mc["param"], mc["elasticity"], yerr=err, fmt="o-", color="#2a9d8f",
                capsize=4, label="min-cell elasticity")
    if len(pl):
        p = pl.iloc[0]
        ax.errorbar([max(mc["param"]) + 5], [p["elasticity"]],
                    yerr=[[p["elasticity"] - p["lo"]], [p["hi"] - p["elasticity"]]],
                    fmt="s", color="#e76f51", capsize=4,
                    label=f"coefficient on next week's price ({p['elasticity']:.2f})")
    ax.axhline(0, color="#999", ls=":")
    ax.set_xlabel("minimum bookings per cell"); ax.set_ylabel("elasticity")
    ax.set_title("Resort elasticity is fragile; next week's price (a placebo) is not ~0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pr_break_even(break_even: "pd.DataFrame", resort_lo: float, resort_hi: float) -> plt.Figure:
    """pr_04: break-even elasticity vs discount for each cost share, with the resort estimate's CI band."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    for cs, g in break_even.groupby("cost_share"):
        g = g.sort_values("discount")
        ax.plot(g["discount"] * 100, g["break_even"], "o-", label=f"cost share {cs:.0%}")
    ax.axhspan(resort_lo, resort_hi, color="#2a9d8f", alpha=0.2,
               label=f"resort estimate CI ({resort_lo:.2f} to {resort_hi:.2f})")
    ax.set_xlabel("discount (%)"); ax.set_ylabel("break-even elasticity")
    ax.set_title("A discount only pays if elasticity is below the break-even line")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pr_discount_scenarios(scenarios: "pd.DataFrame", hotel: str = "Resort Hotel") -> plt.Figure:
    """pr_05: heatmap of profit change (%) by discount x elasticity scenario, one panel per season.
    Rows are ordered by elasticity value and labelled with that value; the y-axis is shared so the
    labels appear once (no overlap)."""
    set_style()
    d = scenarios[scenarios["hotel"] == hotel]
    seasons = list(d["season"].unique())
    # order rows by elasticity (least negative at top, most elastic at the bottom)
    lab_e = d.drop_duplicates("elasticity_label").set_index("elasticity_label")["elasticity"]
    order = lab_e.sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(1, len(seasons), squeeze=False, sharey=True,
                             figsize=(4.6 * len(seasons), 0.5 * len(order) + 2.2))
    for k, (ax, s) in enumerate(zip(axes[0], seasons)):
        g = d[d["season"] == s]
        piv = g.pivot_table(index="elasticity_label", columns="discount",
                            values="profit_change_pct").reindex(order)
        cap = g.pivot_table(index="elasticity_label", columns="discount",
                            values="at_capacity", aggfunc="max").reindex(order)
        sns.heatmap(piv * 100, annot=True, fmt=".0f", cmap="RdYlGn", center=0, ax=ax, cbar=False,
                    annot_kws={"fontsize": 7}, yticklabels=(order if k == 0 else False))
        for i in range(cap.shape[0]):               # mark cells pinned at capacity
            for j in range(cap.shape[1]):
                if bool(cap.iloc[i, j]):
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="#264653", lw=2))
        ax.set_title(f"{hotel.replace(' Hotel', '')} — {s}", fontsize=10)
        ax.set_xlabel("discount")
        ax.set_xticklabels([f"{int(float(c) * 100)}%" for c in piv.columns])
        ax.set_ylabel("elasticity scenario" if k == 0 else "")
        if k == 0:
            ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.suptitle(f"{hotel.replace(' Hotel', '')} profit change (%) by discount x elasticity "
                 "(boxed = capacity cap)", y=1.02)
    fig.tight_layout()
    return fig


def fig_pr_capacity_slack(occupancy_weekly: "pd.DataFrame", capacity: dict,
                          threshold: float) -> plt.Figure:
    """pr_06: weekly occupancy distribution per hotel x season, with the threshold line."""
    set_style()
    d = occupancy_weekly.copy()
    d["occupancy"] = d["rooms"] / d["hotel"].astype(str).map(capacity)
    d["group"] = d["hotel"].astype(str).str.replace(" Hotel", "", regex=False) + "\n" + d["season"].astype(str)
    order = sorted(d["group"].unique())
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=d, x="group", y="occupancy", order=order, ax=ax,
                showfliers=False, color="#8d99ae")
    ax.axhline(threshold, color="#e76f51", ls="--", label=f"{threshold:.0%} binding line")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel(""); ax.set_ylabel("weekly occupancy")
    ax.set_title("Weekly occupancy by hotel x season")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pr_package_vs_discount(package: "pd.DataFrame") -> plt.Figure:
    """pr_07: profit per baseline room-night: no action vs discount vs package, at two elasticities."""
    set_style()
    d = package.copy()
    els = sorted(d["elasticity"].unique())
    options = ["no_action", "discount", "package"]
    opt_colors = {"no_action": "#8d99ae", "discount": "#e76f51", "package": "#2a9d8f"}
    x = np.arange(len(els)); w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, opt in enumerate(options):
        vals = [float(d[(d["elasticity"] == e) & (d["option"] == opt)]["profit_per_rn"].iloc[0])
                for e in els]
        ax.bar(x + (k - 1) * w, vals, w, label=opt.replace("_", " "), color=opt_colors[opt])
    ax.set_xticks(x); ax.set_xticklabels([f"e = {e:.2f}" for e in els])
    ax.set_ylabel("profit per baseline room-night (x ADR)")
    ax.set_title("A value-add package beats a price cut at any elasticity")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_pr_price_cancel(binned: "pd.DataFrame", coef: float) -> plt.Figure:
    """pr_08: binned relative price (vs going rate) against cancellation, with the fitted LPM slope."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(binned["rel_price_mid"] * 100, binned["mean_cancel"], s=binned["n"] / binned["n"].max() * 120,
               color="#2a9d8f", alpha=0.7, label="binned mean")
    xs = np.linspace(binned["rel_price_mid"].min(), binned["rel_price_mid"].max(), 50)
    base = binned["mean_cancel"].mean()
    ax.plot(xs * 100, base + coef * xs, color="#264653", lw=2,
            label=f"LPM slope ({coef:.3f})")
    ax.axvline(0, color="#999", ls=":")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("relative price vs going rate (%)"); ax.set_ylabel("cancellation rate")
    ax.set_title("Paying above the going rate for the same stay cancels a little more")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def make_pricing_figures(hw_panel, naive, panel, robustness, break_even, scenarios,
                         occupancy_weekly, capacity, package, price_cancel, threshold) -> list[Path]:
    """Generate all eight pricing figures and return their paths."""
    mseg = robustness[robustness["check"] == "market_segment"]
    be25 = break_even[break_even["cost_share"] == 0.25]
    band = (float(be25["break_even"].min()), float(be25["break_even"].max()))
    resort = panel[panel["scope"] == "Resort Hotel"]
    r_lo = float(resort["lo"].iloc[0]) if len(resort) else -1.0
    r_hi = float(resort["hi"].iloc[0]) if len(resort) else 0.0
    paths = []
    paths.append(savefig(fig_pr_price_follows_demand(hw_panel), "pr_01_price_follows_demand"))
    paths.append(savefig(fig_pr_elasticity_estimates(naive, panel, mseg, band),
                         "pr_02_elasticity_estimates"))
    paths.append(savefig(fig_pr_robustness(robustness), "pr_03_robustness"))
    paths.append(savefig(fig_pr_break_even(break_even, r_lo, r_hi), "pr_04_break_even"))
    paths.append(savefig(fig_pr_discount_scenarios(scenarios), "pr_05_discount_scenarios"))
    paths.append(savefig(fig_pr_capacity_slack(occupancy_weekly, capacity, threshold),
                         "pr_06_capacity_slack"))
    paths.append(savefig(fig_pr_package_vs_discount(package), "pr_07_package_vs_discount"))
    paths.append(savefig(fig_pr_price_cancel(price_cancel["binned"], price_cancel["coef"]),
                         "pr_08_price_cancel"))
    return paths
