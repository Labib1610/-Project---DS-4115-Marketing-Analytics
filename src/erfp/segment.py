"""RFM scoring, K-Means clustering, segment profiles and stability."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from erfp.config import get_logger, load_config, out_dir, resolve, save_csv, save_parquet
from erfp.features import assert_no_leakage

_log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Cluster matrix
# ---------------------------------------------------------------------------

def cluster_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the clustering feature matrix; adds log columns from raw columns."""
    cfg = load_config()
    features = cfg["segmentation"]["cluster_features"]

    out = pd.DataFrame(index=df.index)
    for feat in features:
        if feat == "log_lead_time":
            out["log_lead_time"] = np.log1p(df["lead_time"].to_numpy())
        elif feat == "log_total_nights":
            out["log_total_nights"] = np.log1p(df["total_nights"].to_numpy())
        elif feat == "log_adr":
            out["log_adr"] = np.log1p(df["adr"].to_numpy())
        else:
            out[feat] = df[feat].to_numpy()

    assert_no_leakage(list(out.columns))
    return out


# ---------------------------------------------------------------------------
# Fit mask
# ---------------------------------------------------------------------------

def fit_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean mask of rows used for fitting (train, non-duplicate, non-complimentary)."""
    cfg = load_config()
    seg_cfg = cfg["segmentation"]
    sp = cfg["splits"]

    mask = df["arrival_date"] <= pd.Timestamp(sp["train_end"])
    if seg_cfg["exclude_duplicates"]:
        mask = mask & (df["is_duplicate_row"] == 0)
    if seg_cfg["exclude_complimentary"]:
        mask = mask & (df["is_complimentary"] == 0)
    _log.info(
        "fit_mask: train=%d, after excl_dup=%d, after excl_comp=%d",
        (df["arrival_date"] <= pd.Timestamp(sp["train_end"])).sum(),
        (mask | (df["is_complimentary"] == 1)).sum() - (df["is_complimentary"] == 1 & (df["arrival_date"] <= pd.Timestamp(sp["train_end"]))).sum()
        if seg_cfg["exclude_complimentary"] else (mask | (df["is_duplicate_row"] == 1)).sum(),
        mask.sum(),
    )
    return mask


# ---------------------------------------------------------------------------
# K selection
# ---------------------------------------------------------------------------

def select_k(X_fit: pd.DataFrame) -> pd.DataFrame:
    """Return k-selection metrics for every k in k_range."""
    cfg = load_config()
    seg_cfg = cfg["segmentation"]
    seed = cfg["project"]["seed"]
    k_range = range(seg_cfg["k_range"][0], seg_cfg["k_range"][1] + 1)
    sil_sample = seg_cfg["silhouette_sample"]
    min_share = seg_cfg["min_segment_share"]
    n_init = seg_cfg["n_init"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_fit)

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = km.fit_predict(X_scaled)

        inertia = float(km.inertia_)
        db = float(davies_bouldin_score(X_scaled, labels))

        rng = np.random.default_rng(seed)
        n_sil = min(sil_sample, len(X_scaled))
        idx = rng.choice(len(X_scaled), size=n_sil, replace=False)
        sil = float(silhouette_score(X_scaled[idx], labels[idx]))

        counts = np.bincount(labels, minlength=k)
        min_share_actual = float(counts.min() / len(labels))

        rows.append({
            "k": k,
            "inertia": inertia,
            "silhouette": sil,
            "davies_bouldin": db,
            "min_segment_share": min_share_actual,
            "all_segments_ge_min": min_share_actual >= min_share,
        })
        _log.info("k=%d  inertia=%.1f  sil=%.4f  db=%.4f  min_share=%.4f", k, inertia, sil, db, min_share_actual)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fit segments
# ---------------------------------------------------------------------------

def fit_segments(df: pd.DataFrame) -> dict:
    """Fit scaler + K-Means; relabel by descending size; save to outputs/models/."""
    cfg = load_config()
    seg_cfg = cfg["segmentation"]
    seed = cfg["project"]["seed"]
    k = seg_cfg["chosen_k"]
    if k is None:
        raise ValueError("segmentation.chosen_k is null — set it in config.yaml first.")

    mask = fit_mask(df)
    X_fit = cluster_matrix(df.loc[mask])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_fit)

    km = KMeans(n_clusters=k, n_init=seg_cfg["n_init"], random_state=seed)
    raw_labels = km.fit_predict(X_scaled)

    # Relabel by descending size (0 = largest cluster)
    counts = np.bincount(raw_labels, minlength=k)
    order = np.argsort(-counts)          # original ids sorted large→small
    remap = np.empty_like(order)
    for new_id, old_id in enumerate(order):
        remap[old_id] = new_id
    km.labels_ = remap[raw_labels]

    # Remap cluster_centers_ to match new labelling
    km.cluster_centers_ = km.cluster_centers_[order]

    fit_max_arrival = df.loc[mask, "arrival_date"].max()

    model = {
        "scaler": scaler,
        "kmeans": km,
        "features": list(X_fit.columns),
        "k": k,
        "n_fit_rows": int(mask.sum()),
        "fit_max_arrival": fit_max_arrival,
    }

    models_dir = out_dir("models")
    joblib.dump(model, models_dir / "segmenter.joblib")
    _log.info("Saved segmenter.joblib  k=%d  n_fit=%d", k, model["n_fit_rows"])
    return model


# ---------------------------------------------------------------------------
# Assign segments
# ---------------------------------------------------------------------------

def assign_segments(df: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Return booking_id, segment_id, segment_name for every booking."""
    cfg = load_config()
    names_cfg = cfg["segmentation"]["names"]

    is_comp = df["is_complimentary"].to_numpy().astype(bool)

    # Non-complimentary bookings
    not_comp_idx = df.index[~is_comp]
    X_all = cluster_matrix(df.loc[not_comp_idx])
    X_scaled = model["scaler"].transform(X_all)
    labels = model["kmeans"].predict(X_scaled)

    segment_id = np.full(len(df), -1, dtype=int)
    segment_id[~is_comp] = labels

    def _name(sid: int) -> str:
        if sid == -1:
            return "Complimentary (ADR = 0)"
        key = str(sid)
        return names_cfg.get(key, f"Segment {sid}")

    segment_name = [_name(s) for s in segment_id]

    result = pd.DataFrame({
        "booking_id": df["booking_id"].to_numpy(),
        "segment_id": segment_id,
        "segment_name": segment_name,
    })
    _log.info("assign_segments: %d bookings, %d complimentary", len(result), is_comp.sum())
    return result


# ---------------------------------------------------------------------------
# RFM scores
# ---------------------------------------------------------------------------

def rfm_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Return booking_id, R, F, M, rfm_code, rfm_total, rfm_tier for every booking."""
    cfg = load_config()
    rfm_cfg = cfg["rfm"]
    sp = cfg["splits"]
    seed = cfg["project"]["seed"]

    train_mask = df["arrival_date"] <= pd.Timestamp(sp["train_end"])

    # M = adr * total_nights
    df = df.copy()
    df["rfm_m_raw"] = df["adr"] * df["total_nights"]

    # M: quantile cut-points on train
    m_train = df.loc[train_mask, "rfm_m_raw"]
    m_bins = rfm_cfg["m_bins"]
    m_quantiles = np.linspace(0, 1, m_bins + 1)
    m_edges = np.unique(np.quantile(m_train, m_quantiles))
    m_edges[0] = -np.inf
    m_edges[-1] = np.inf
    df["M"] = pd.cut(df["rfm_m_raw"], bins=m_edges, labels=False, include_lowest=True)
    df["M"] = df["M"].fillna(0).astype(int) + 1  # 1..m_bins

    # R: short lead time = high score (reversed quantile cut)
    r_train = df.loc[train_mask, "lead_time"]
    r_bins = rfm_cfg["r_bins"]
    r_quantiles = np.linspace(0, 1, r_bins + 1)
    r_edges = np.unique(np.quantile(r_train, r_quantiles))
    r_edges[0] = -np.inf
    r_edges[-1] = np.inf
    r_raw = pd.cut(df["lead_time"], bins=r_edges, labels=False, include_lowest=True)
    r_raw = r_raw.fillna(0).astype(int)  # 0..r_bins-1 (0=shortest)
    df["R"] = r_bins - r_raw            # reversed: 0 lead → highest R

    # F: prior completed stays from f_edges
    f_edges = rfm_cfg["f_edges"]  # [0, 1, 2]
    pbc = df["previous_bookings_not_canceled"].to_numpy()
    F = np.ones(len(df), dtype=int)
    for tier_val, edge in enumerate(f_edges[1:], start=2):
        F = np.where(pbc >= edge, tier_val, F)
    df["F"] = F

    # Composite
    df["rfm_total"] = df["R"] + df["F"] + df["M"]
    df["rfm_code"] = (df["R"].astype(str) + "-" + df["F"].astype(str) + "-" + df["M"].astype(str))

    # Tier from config
    tiers_cfg = rfm_cfg["tiers"]
    def _tier(total: int) -> str:
        for tier_name, bounds in tiers_cfg.items():
            if bounds[0] <= total <= bounds[1]:
                return tier_name
        return "low"

    df["rfm_tier"] = df["rfm_total"].map(_tier)

    result = df[["booking_id", "R", "F", "M", "rfm_code", "rfm_total", "rfm_tier"]].copy()
    _log.info("rfm_scores: %d rows  R∈[%d,%d]  F∈[%d,%d]  M∈[%d,%d]",
              len(result), result["R"].min(), result["R"].max(),
              result["F"].min(), result["F"].max(),
              result["M"].min(), result["M"].max())
    return result


# ---------------------------------------------------------------------------
# Segment profiles
# ---------------------------------------------------------------------------

def segment_profiles(df_with_segments: pd.DataFrame) -> pd.DataFrame:
    """Return per-segment profile table (overall and by hotel).

    revenue_share is computed against the realized revenue of each table's own
    scope (overall, or a single hotel) so the column sums to 1 within each table.
    """
    df = df_with_segments.copy()

    def _profile(sub: pd.DataFrame, hotel_label: str) -> pd.DataFrame:
        total_revenue = sub.loc[sub["is_canceled"] == 0, "revenue"].sum()
        if total_revenue == 0:
            total_revenue = 1.0
        rows = []
        for seg_id, grp in sub.groupby("segment_id", observed=True, sort=True):
            seg_name = grp["segment_name"].iloc[0]
            bookings = len(grp)
            share = bookings / len(sub)
            median_lead = grp["lead_time"].median()
            mean_nights = grp["total_nights"].mean()
            mean_adr = grp["adr"].mean()
            mean_guests = grp["total_guests"].mean()
            # Cluster features: weekend_share and has_agent complete the set
            # (log_lead_time, log_total_nights, log_adr, total_guests, is_family
            # and total_of_special_requests are already shown back-transformed).
            mean_weekend_share = grp["weekend_share"].mean()
            family_share = grp["is_family"].mean()
            mean_requests = grp["total_of_special_requests"].mean()
            agent_share = grp["has_agent"].mean()
            repeat_share = grp["is_repeated_guest"].mean()
            parking_share = (grp["required_car_parking_spaces"] > 0).mean()
            cancel_rate = grp["is_canceled"].mean()
            resort_share = (grp["hotel"].astype(str) == "Resort Hotel").mean()
            adr_per_guest = (grp["adr"] / grp["total_guests"]).mean()
            no_weekend_share = (grp["stays_in_weekend_nights"] == 0).mean()
            non_refund_share = (grp["deposit_type"].astype(str) == "Non Refund").mean()
            groups_share = (grp["market_segment"].astype(str) == "Groups").mean()
            seg_revenue = grp.loc[grp["is_canceled"] == 0, "revenue"].sum()
            revenue_share = seg_revenue / total_revenue
            top_market = (grp["market_segment"].value_counts(dropna=True).idxmax()
                          if len(grp) > 0 else "")
            top_channel = (grp["distribution_channel"].value_counts(dropna=True).idxmax()
                           if len(grp) > 0 else "")
            mean_rfm = grp["rfm_total"].mean() if "rfm_total" in grp.columns else np.nan

            rows.append({
                "segment_id": seg_id,
                "segment_name": seg_name,
                "hotel": hotel_label,
                "bookings": bookings,
                "share": round(share, 4),
                "median_lead_time": round(median_lead, 1),
                "mean_nights": round(mean_nights, 2),
                "mean_adr": round(mean_adr, 2),
                "adr_per_guest": round(adr_per_guest, 2),
                "mean_guests": round(mean_guests, 2),
                "mean_weekend_share": round(mean_weekend_share, 4),
                "no_weekend_share": round(no_weekend_share, 4),
                "family_share": round(family_share, 4),
                "mean_special_requests": round(mean_requests, 3),
                "agent_share": round(agent_share, 4),
                "repeat_share": round(repeat_share, 4),
                "parking_share": round(parking_share, 4),
                "resort_share": round(resort_share, 4),
                "non_refund_share": round(non_refund_share, 4),
                "groups_share": round(groups_share, 4),
                "cancel_rate": round(cancel_rate, 4),
                "revenue_share": round(revenue_share, 4),
                "top_market_segment": str(top_market),
                "top_distribution_channel": str(top_channel),
                "mean_rfm_total": round(mean_rfm, 3),
            })
        return pd.DataFrame(rows)

    overall = _profile(df, "All")
    hotel_frames = []
    for h in df["hotel"].cat.categories if hasattr(df["hotel"], "cat") else df["hotel"].unique():
        hotel_frames.append(_profile(df[df["hotel"] == h], str(h)))

    return pd.concat([overall] + hotel_frames, ignore_index=True)


def segment_by_hotel(profiles: pd.DataFrame) -> pd.DataFrame:
    """Return bookings, share and cancel rate for each segment × hotel (excludes 'All')."""
    cols = ["segment_id", "segment_name", "hotel", "bookings", "share", "cancel_rate"]
    out = profiles[profiles["hotel"] != "All"][cols].copy()
    return out.sort_values(["hotel", "segment_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------

def stability(X_fit: pd.DataFrame, k: int) -> pd.DataFrame:
    """Return ARI between seed-42 labels and each seed in stability_seeds, plus vs agglomerative."""
    from sklearn.metrics import adjusted_rand_score

    cfg = load_config()
    seg_cfg = cfg["segmentation"]
    seed0 = cfg["project"]["seed"]
    seeds = seg_cfg["stability_seeds"]
    n_init = seg_cfg["n_init"]
    agg_sample = seg_cfg["agglomerative_sample"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_fit)

    km0 = KMeans(n_clusters=k, n_init=n_init, random_state=seed0)
    labels0 = km0.fit_predict(X_scaled)

    rows = []
    for s in seeds:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=s)
        labels = km.fit_predict(X_scaled)
        ari = float(adjusted_rand_score(labels0, labels))
        rows.append({"comparison": f"seed_{s}", "ari": round(ari, 4)})
        _log.info("stability seed=%d  ARI=%.4f", s, ari)

    # vs AgglomerativeClustering on a subsample
    rng = np.random.default_rng(seed0)
    n_agg = min(agg_sample, len(X_scaled))
    idx = rng.choice(len(X_scaled), size=n_agg, replace=False)
    X_sub = X_scaled[idx]
    labels0_sub = labels0[idx]

    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels_agg = agg.fit_predict(X_sub)
    ari_agg = float(adjusted_rand_score(labels0_sub, labels_agg))
    rows.append({"comparison": "agglomerative_ward", "ari": round(ari_agg, 4)})
    _log.info("stability vs agglomerative  ARI=%.4f", ari_agg)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Segment vs market
# ---------------------------------------------------------------------------

def segment_vs_market(df_with_segments: pd.DataFrame) -> pd.DataFrame:
    """Return row-normalised cross-tab of segment_id × market_segment."""
    ct = pd.crosstab(
        df_with_segments["segment_id"],
        df_with_segments["market_segment"],
    )
    ct_norm = ct.div(ct.sum(axis=1), axis=0).round(4)
    return ct_norm.reset_index()
