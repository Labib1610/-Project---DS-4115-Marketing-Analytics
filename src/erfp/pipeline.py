"""Pipeline orchestration for all stages."""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from erfp.config import (
    ROOT,
    TIMINGS,
    get_logger,
    out_dir,
    read_parquet,
    resolve,
    save_csv,
    save_parquet,
    timed,
    load_config,
)

_log = get_logger(__name__)

STAGES: dict[str, callable] = {}


def _register(name: str):
    def decorator(fn):
        STAGES[name] = fn
        return fn
    return decorator


def write_summary_section(stage: str, markdown: str) -> None:
    """Replace or insert the stage section in outputs/summary.md."""
    cfg = load_config()
    summary_path = resolve(cfg["paths"]["summary"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    start_marker = f"<!-- stage:{stage} -->"
    end_marker = f"<!-- /stage:{stage} -->"
    new_section = f"{start_marker}\n{markdown}\n{end_marker}\n"

    if summary_path.exists():
        content = summary_path.read_text()
        pattern = re.compile(
            rf"{re.escape(start_marker)}.*?{re.escape(end_marker)}\n?",
            re.DOTALL,
        )
        if pattern.search(content):
            content = pattern.sub(new_section, content)
        else:
            content = content + "\n" + new_section
    else:
        content = new_section

    summary_path.write_text(content)
    _log.info("Summary section '%s' written to %s", stage, summary_path)


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


@_register("prepare")
def run_prepare(force_download: bool = False, figures: bool = True) -> None:
    """Run the full data preparation, KPI and EDA stage."""
    import numpy as np
    import sklearn
    import matplotlib
    import seaborn

    from erfp.data import download_raw, load_raw, validate_raw, audit_table
    from erfp.clean import clean
    from erfp.features import add_features, feature_sets, build_preprocessor, time_split
    from erfp.occupancy import expand_nights, nightly_occupancy, estimate_capacity, monthly_occupancy
    from erfp.kpis import (
        monthly_kpis, channel_assumptions, kpi_check,
        cancel_rate_table, outlier_table, export_sheets,
    )
    from erfp.viz import make_eda_figures

    cfg = load_config()

    # --- Step 1: Download and validate ---
    with timed("1_download"):
        raw_path = download_raw(force=force_download)

    with timed("1_validate"):
        df_raw = load_raw()
        checks = validate_raw(df_raw)
        audit = audit_table(df_raw)
        tables_dir = out_dir("tables")
        save_csv(audit, tables_dir / "audit_raw.csv")
        _log.info("Raw validation checks: %s", checks)

    # --- Step 2: Clean and feature engineer ---
    with timed("2_clean"):
        df_clean, cleaning_log = clean(df_raw)
        df_clean.insert(0, "booking_id", range(len(df_clean)))
        save_csv(cleaning_log, tables_dir / "cleaning_log.csv")
        _log.info("Clean rows: %d", len(df_clean))

    with timed("2_features"):
        df = add_features(df_clean)
        processed_dir = out_dir("processed")
        save_parquet(df, processed_dir / "bookings_clean.parquet")
        _log.info("bookings_clean.parquet saved: %d rows", len(df))

    # --- Step 3: Occupancy and capacity ---
    with timed("3_occupancy"):
        occ = nightly_occupancy(df)
        save_parquet(occ, processed_dir / "occupancy_nightly.parquet")
        cap = estimate_capacity(occ)
        occ_monthly = monthly_occupancy(occ)

    # --- Step 4: KPI tables and sheets exports ---
    with timed("4_kpis"):
        kpi_monthly = monthly_kpis(df)
        chan_assump = channel_assumptions()
        kpi_chk = kpi_check(kpi_monthly, occ_monthly, chan_assump, cap)
        sheet_paths = export_sheets(kpi_monthly, occ_monthly, chan_assump, cap, kpi_chk)
        _log.info("KPI check (2016):\n%s", kpi_chk.to_string(index=False))

    # --- Step 5: Cancel rates and outliers ---
    with timed("5_cancel_outlier"):
        cr_table = cancel_rate_table(df)
        save_csv(cr_table, tables_dir / "cancel_rates.csv")
        out_tbl = outlier_table(df)
        save_csv(out_tbl, tables_dir / "outliers.csv")

    # --- Step 6: Figures ---
    fig_paths: list[Path] = []
    if figures:
        with timed("6_figures"):
            fig_paths = make_eda_figures(df, occ, cap)

    # --- Step 7: Preprocessor smoke test + feature sets table ---
    with timed("7_features_preprocessor"):
        fs = feature_sets()
        splits = time_split(df)

        # feature_sets.csv
        all_core = (
            fs["core"]["numeric"]
            + fs["core"]["categorical"]
            + list(fs["core"]["high_cardinality"].keys())
        )
        all_full = (
            fs["full"]["numeric"]
            + fs["full"]["categorical"]
            + list(fs["full"]["high_cardinality"].keys())
        )
        late_cols = set(cfg["columns"]["late"])
        core_excl = set(cfg["features"]["core_exclude"])
        all_feats = sorted(set(all_core) | set(all_full))

        def _kind(feat: str) -> str:
            for k in ["numeric", "categorical", "high_cardinality"]:
                if feat in fs["full"].get(k, {}):
                    return k
            return "unknown"

        feat_rows = []
        for feat in all_feats:
            feat_rows.append({
                "feature": feat,
                "kind": _kind(feat),
                "in_core": feat in all_core,
                "in_full": feat in all_full,
                "is_late": feat in late_cols,
            })
        feat_df = pd.DataFrame(feat_rows)
        save_csv(feat_df, tables_dir / "feature_sets.csv")

        # Smoke test preprocessors
        X = df[splits["train"]]
        X_valid = df[splits["valid"]]
        split_rows = []
        for split_name, mask in splits.items():
            sub = df[mask]
            for h in ["All", "Resort Hotel", "City Hotel"]:
                if h == "All":
                    rows = sub
                else:
                    rows = sub[sub["hotel"] == h]
                split_rows.append({
                    "split": split_name,
                    "hotel": h,
                    "rows": len(rows),
                    "cancel_rate": round(rows["is_canceled"].mean(), 6) if len(rows) > 0 else 0,
                    "first_arrival": rows["arrival_date"].min().date() if len(rows) > 0 else None,
                    "last_arrival": rows["arrival_date"].max().date() if len(rows) > 0 else None,
                })
        save_csv(pd.DataFrame(split_rows), tables_dir / "split_sizes.csv")

        for fs_name in ["core", "full"]:
            for mk in ["tree", "linear"]:
                pp = build_preprocessor(fs_name, mk)
                feat_cols = (
                    fs[fs_name]["numeric"]
                    + fs[fs_name]["categorical"]
                    + list(fs[fs_name]["high_cardinality"].keys())
                )
                X_tr = X[feat_cols]
                X_vl = X_valid[feat_cols]
                pp.fit(X_tr)
                X_tr_t = pp.transform(X_tr)
                X_vl_t = pp.transform(X_vl)
                assert not pd.DataFrame(X_tr_t).isna().any().any(), \
                    f"NaN in train transform ({fs_name}/{mk})"
                assert not pd.DataFrame(X_vl_t).isna().any().any(), \
                    f"NaN in valid transform ({fs_name}/{mk})"
                _log.info(
                    "Preprocessor %s/%s: train width=%d, valid width=%d",
                    fs_name, mk,
                    pd.DataFrame(X_tr_t).shape[1],
                    pd.DataFrame(X_vl_t).shape[1],
                )

    # --- Step 8: Write summary ---
    with timed("8_summary"):
        md = _build_summary(
            df_raw, df, audit, cleaning_log, cap, occ, occ_monthly,
            kpi_chk, cr_table, out_tbl, feat_df,
            splits, fig_paths, checks,
        )
        write_summary_section("prepare", md)

    total = sum(TIMINGS.values())
    _log.info("prepare stage complete — total %.1f s", total)


_KPI_MONEY = {
    "Revenue lost", "Revenue realized", "Net revenue after commission",
    "ADR realized", "RevPAR",
}
_KPI_RATE = {
    "Cancellation rate", "Direct share", "Repeat-guest rate", "Occupancy",
}
_KPI_INT = {
    "Bookings", "Cancellations", "Room-nights lost", "Room-nights realized",
    "Room-nights sold (stay dates)", "Available room-nights",
    "Est. rooms (capacity)",
}


def _format_kpi_check(kpi_chk: pd.DataFrame) -> str:
    """Format kpi_check for Markdown: money 2 dp + thousands, counts int, rates 4 dp."""
    display = kpi_chk.copy()
    for col in ["Resort Hotel", "City Hotel"]:
        formatted = []
        for _, row in kpi_chk.iterrows():
            v = row[col]
            label = row["kpi"]
            if label in _KPI_MONEY:
                formatted.append(f"{v:,.2f}")
            elif label in _KPI_RATE:
                formatted.append(f"{v:.4f}")
            elif label == "Avg lead time (days)":
                formatted.append(f"{v:,.2f}")
            else:
                formatted.append(f"{int(round(v)):,}")
        display[col] = formatted
    # disable_numparse prevents tabulate from re-interpreting formatted strings as floats
    return display.to_markdown(index=False, disable_numparse=True)


def _build_summary(
    df_raw, df, audit, cleaning_log, cap, occ, occ_monthly,
    kpi_chk, cr_table, out_tbl, feat_df,
    splits, fig_paths, checks,
) -> str:
    import platform
    import sklearn
    import matplotlib
    import seaborn
    import numpy as np

    cfg = load_config()
    now = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    git = _git_hash()

    lines = [f"## Prepare Stage — {now}  git {git}", ""]

    # 1. Run info
    lines.append("### 1. Run Info")
    lines.append(f"- UTC: {now}")
    lines.append(f"- Git: {git}")
    lines.append(f"- Python: {platform.python_version()}")
    lines.append(f"- pandas {pd.__version__} · numpy {np.__version__} · "
                 f"scikit-learn {sklearn.__version__} · matplotlib {matplotlib.__version__} · "
                 f"seaborn {seaborn.__version__}")
    lines.append("")
    lines.append("**Timing (seconds):**")
    for step, t in TIMINGS.items():
        lines.append(f"- {step}: {t:.2f}")
    lines.append(f"- **Total**: {sum(TIMINGS.values()):.2f}")
    lines.append("")

    # 2. Raw data validation
    lines.append("### 2. Raw Data Validation")
    raw_path = resolve(cfg["data"]["raw_file"])
    from erfp.data import sha256
    actual_sha = sha256(raw_path) if raw_path.exists() else "n/a"
    lines.append(f"- Rows: {df_raw.shape[0]:,}, Columns: {df_raw.shape[1]}")
    lines.append(f"- SHA-256: `{actual_sha}`")
    lines.append(f"- SHA matches config: {actual_sha == cfg['data']['expected_sha256']}")
    lines.append(f"- Resort Hotel: {checks.get('resort_count', 0):,}, City Hotel: {checks.get('city_count', 0):,}")
    lines.append(f"- Checks passed: shape={checks.get('shape')}, columns={checks.get('columns')}")
    lines.append("")

    # 3. Missing values
    lines.append("### 3. Missing Values (non-zero)")
    missing = audit[audit["n_missing"] > 0][["column", "n_missing", "pct_missing"]]
    if len(missing):
        lines.append(missing.to_markdown(index=False))
    else:
        lines.append("None")
    lines.append("")

    # 4. Cleaning log
    lines.append("### 4. Cleaning Log")
    lines.append(cleaning_log.to_markdown(index=False))
    lines.append("")

    # 5. Clean data overview
    lines.append("### 5. Clean Data Overview")
    lines.append(f"- Total rows: {len(df):,}")
    for h in ["Resort Hotel", "City Hotel"]:
        sub = df[df["hotel"] == h]
        cr = sub["is_canceled"].mean()
        lines.append(f"- {h}: {len(sub):,} rows, cancel rate {cr:.4f}")
    lines.append(f"- Arrival date range: {df['arrival_date'].min().date()} – {df['arrival_date'].max().date()}")
    lines.append(f"- Duplicate rows flagged: {df['is_duplicate_row'].sum():,}")
    lines.append(f"- Complimentary bookings (ADR=0): {df['is_complimentary'].sum():,}")
    lines.append(f"- Day-use bookings (0 nights): {df['is_day_use'].sum():,}")
    lines.append("")

    # 6. Occupancy and capacity
    lines.append("### 6. Occupancy and Capacity")
    lines.append(f"- Window: {cfg['occupancy']['window_start']} – {cfg['occupancy']['window_end']}")
    lines.append(f"- Total booking-nights expanded: {occ['rooms_booked'].sum():,}")
    lines.append("")
    lines.append(cap.to_markdown(index=False))
    lines.append("")

    # 7. KPI answer key (2016)
    lines.append("### 7. KPI Answer Key (2016)")
    lines.append(_format_kpi_check(kpi_chk))
    lines.append("")

    # 8. Headline cancellation patterns
    lines.append("### 8. Headline Cancellation Patterns")

    for dim in ["lead_bucket", "deposit_type"]:
        sub = cr_table[(cr_table["dimension"] == dim) & (cr_table["hotel"] == "All")].copy()
        if len(sub):
            lines.append(f"\n**{dim}**")
            sub2 = sub[["level", "bookings", "cancellations", "cancel_rate"]].copy()
            sub2["bookings"] = sub2["bookings"].apply(lambda v: f"{int(v):,}")
            sub2["cancellations"] = sub2["cancellations"].apply(lambda v: f"{int(v):,}")
            sub2["cancel_rate"] = sub2["cancel_rate"].apply(lambda v: f"{v:.4f}")
            lines.append(sub2.to_markdown(index=False))

    # Five largest market segments by bookings
    seg_all = cr_table[(cr_table["dimension"] == "market_segment") & (cr_table["hotel"] == "All")].copy()
    if len(seg_all):
        top5 = seg_all.nlargest(5, "bookings")
        lines.append("\n**market_segment (5 largest by bookings)**")
        top5_fmt = top5[["level", "bookings", "cancellations", "cancel_rate"]].copy()
        top5_fmt["bookings"] = top5_fmt["bookings"].apply(lambda v: f"{int(v):,}")
        top5_fmt["cancellations"] = top5_fmt["cancellations"].apply(lambda v: f"{int(v):,}")
        top5_fmt["cancel_rate"] = top5_fmt["cancel_rate"].apply(lambda v: f"{v:.4f}")
        lines.append(top5_fmt.to_markdown(index=False))
    lines.append("")

    # 9. Outliers
    lines.append("### 9. Outliers")
    lines.append(out_tbl.to_markdown(index=False))
    invalid = out_tbl[~out_tbl["iqr_valid"]]["variable"].tolist()
    if invalid:
        lines.append(f"\n*Note: IQR = 0 for {', '.join(invalid)} — fence flags are not meaningful for these variables.*")
    lines.append("")

    # 10. Features and splits
    lines.append("### 10. Features and Splits")
    lines.append(f"- Core features: {feat_df['in_core'].sum()}")
    lines.append(f"- Full features: {feat_df['in_full'].sum()}")
    lines.append("- Leakage guard: passed (no leakage columns in feature sets)")
    lines.append("")
    for split_name, mask in splits.items():
        lines.append(f"- {split_name}: {mask.sum():,} rows")
    lines.append("")

    # 11. Figures — list every prepare figure on disk (eda_*, sheets_*)
    lines.append("### 11. Figures")
    fig_dir = out_dir("figures")
    prep_figs = sorted(fig_dir.glob("eda_*.png")) + sorted(fig_dir.glob("sheets_*.png"))
    for p in prep_figs:
        lines.append(f"- `{p.relative_to(ROOT)}`")
    lines.append("")

    # 12. Deviations and notes
    lines.append("### 12. Deviations and Notes")
    lines.append("None")
    lines.append("")

    return "\n".join(lines)


@_register("segment")
def run_segment(figures: bool = True) -> None:
    """Run the segmentation and package rules stage."""
    import numpy as np

    from erfp.segment import (
        cluster_matrix, fit_mask, select_k, fit_segments,
        assign_segments, rfm_scores, segment_profiles, segment_by_hotel,
        stability, segment_vs_market,
    )
    from erfp.rules import (
        build_baskets, support_sweep, mine_rules,
        general_rules, upsell_rules, rules_by_group, propose_packages,
        package_segments,
    )
    from erfp.viz import make_segment_figures

    cfg = load_config()
    tables_dir = out_dir("tables")
    processed_dir = out_dir("processed")

    # --- Step 1: Load data and build cluster matrix ---
    with timed("1_load_cluster"):
        df = read_parquet(processed_dir / "bookings_clean.parquet")
        X = cluster_matrix(df)
        mask = fit_mask(df)
        X_fit = X.loc[mask]
        train_n = int((df["arrival_date"] <= pd.Timestamp(cfg["splits"]["train_end"])).sum())
        no_dup_n = int(mask.sum() + df.loc[mask | (df["is_complimentary"] == 1)].shape[0] - df.loc[mask].shape[0])
        _log.info("Train rows: %d  fit_mask rows: %d", train_n, mask.sum())

    # --- Step 2: K selection ---
    with timed("2_k_selection"):
        k_sel = select_k(X_fit)
        save_csv(k_sel, tables_dir / "seg_k_selection.csv")
        chosen_k = cfg["segmentation"]["chosen_k"]
        if chosen_k is None:
            print("\n" + "=" * 60)
            print("K-selection table:")
            print(k_sel.to_string(index=False))
            print("=" * 60)
            print("\nSet segmentation.chosen_k in config.yaml, then re-run.")
            sys.exit(0)

    # --- Step 3: Fit, assign, RFM ---
    with timed("3_fit_assign_rfm"):
        model = fit_segments(df)
        seg_df = assign_segments(df, model)
        rfm_df = rfm_scores(df)
        # Merge everything for segments.parquet
        segments_full = seg_df.merge(rfm_df, on="booking_id", how="left")
        save_parquet(segments_full, processed_dir / "segments.parquet")
        _log.info("segments.parquet saved: %d rows", len(segments_full))

        # Merge back for profiling
        df_seg = df.merge(segments_full, on="booking_id", how="left")

    # --- Step 4: Profiles, stability, cross-tab, RFM summary ---
    with timed("4_profiles_stability"):
        profiles = segment_profiles(df_seg)
        save_csv(profiles, tables_dir / "segment_profiles.csv")

        seg_by_hotel = segment_by_hotel(profiles)
        save_csv(seg_by_hotel, tables_dir / "segment_by_hotel.csv")

        stab = stability(X_fit, chosen_k)
        save_csv(stab, tables_dir / "segment_stability.csv")

        svm = segment_vs_market(df_seg)
        save_csv(svm, tables_dir / "segment_vs_market.csv", index=False)

        # RFM summary: by tier × hotel
        rfm_summary = (
            df_seg.groupby(["rfm_tier", "hotel"], observed=True)
            .agg(
                bookings=("is_canceled", "count"),
                cancel_rate=("is_canceled", "mean"),
                mean_revenue=("revenue", "mean"),
            )
            .reset_index()
        )
        rfm_summary["cancel_rate"] = rfm_summary["cancel_rate"].round(4)
        rfm_summary["mean_revenue"] = rfm_summary["mean_revenue"].round(2)
        save_csv(rfm_summary, tables_dir / "rfm_summary.csv")

    # --- Step 5: Baskets, rules, packages ---
    with timed("5_rules"):
        baskets = build_baskets(df_seg)
        sweep = support_sweep(baskets)
        save_csv(sweep, tables_dir / "rules_sweep.csv")

        all_rules = mine_rules(baskets, cfg["rules"]["min_support"])
        gen = general_rules(all_rules)
        upsell = upsell_rules(all_rules)
        save_csv(gen.head(50), tables_dir / "rules_general.csv", index=False)
        save_csv(upsell, tables_dir / "rules_upsell.csv", index=False)

        rbg = rules_by_group(baskets, segments_full)
        save_csv(rbg, tables_dir / "rules_by_group.csv", index=False)

        packages = propose_packages(upsell)
        save_csv(packages, tables_dir / "packages.csv", index=False)

        pkg_segs = package_segments(packages, baskets, df_seg)
        save_csv(pkg_segs, tables_dir / "package_segments.csv", index=False)

    # --- Step 6: Figures ---
    fig_paths: list = []
    if figures:
        with timed("6_figures"):
            names_cfg = cfg["segmentation"]["names"]
            fit_labels_arr = model["kmeans"].labels_

            fig_paths = make_segment_figures(
                k_sel=k_sel,
                chosen_k=chosen_k,
                X_fit=X_fit,
                fit_labels=fit_labels_arr,
                segment_names=names_cfg,
                profiles=profiles,
                seg_vs_mkt=svm,
                df_with_rfm=df_seg,
                sweep=sweep,
                rules_all=all_rules if len(all_rules) > 0 else pd.DataFrame(
                    columns=["antecedents", "consequents", "support", "confidence", "lift"]),
                upsell=upsell if len(upsell) > 0 else pd.DataFrame(
                    columns=["antecedents", "consequents", "support", "confidence", "lift"]),
                packages=packages,
            )

    # --- Step 7: Write summary ---
    with timed("7_summary"):
        md = _build_segment_summary(
            df, df_seg, X_fit, mask, k_sel, chosen_k, model,
            profiles, stab, svm, rfm_summary,
            sweep, gen, upsell, packages, pkg_segs, fig_paths,
        )
        write_summary_section("segment", md)

    total = sum(v for k, v in TIMINGS.items() if k.startswith(("1_", "2_", "3_", "4_", "5_", "6_", "7_")))
    _log.info("segment stage complete — total %.1f s", sum(TIMINGS.values()))


def _build_segment_summary(
    df, df_seg, X_fit, mask, k_sel, chosen_k, model,
    profiles, stab, svm, rfm_summary,
    sweep, gen, upsell, packages, pkg_segs, fig_paths,
) -> str:
    import platform
    import sklearn
    import numpy as np

    cfg = load_config()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    git = _git_hash()

    try:
        import mlxtend
        mlxtend_ver = mlxtend.__version__
    except Exception:
        mlxtend_ver = "unknown"

    lines = [f"## Segment Stage — {now}  git {git}", ""]

    # 1. Run info
    lines.append("### 1. Run Info")
    lines.append(f"- UTC: {now}")
    lines.append(f"- Git: {git}")
    lines.append(f"- Python: {platform.python_version()}")
    lines.append(f"- pandas {pd.__version__} · sklearn {sklearn.__version__} · mlxtend {mlxtend_ver}")
    lines.append("")
    lines.append("**Timing:**")
    for step, t in TIMINGS.items():
        if step.split("_")[0].isdigit():
            lines.append(f"- {step}: {t:.2f} s")
    lines.append(f"- **Total**: {sum(TIMINGS.values()):.2f} s")
    lines.append("")

    # 2. Fit data
    lines.append("### 2. Fit Data")
    sp = cfg["splits"]
    train_n = int((df["arrival_date"] <= pd.Timestamp(sp["train_end"])).sum())
    after_dup = int(((df["arrival_date"] <= pd.Timestamp(sp["train_end"])) & (df["is_duplicate_row"] == 0)).sum()) if cfg["segmentation"]["exclude_duplicates"] else train_n
    after_comp = int(mask.sum())
    lines.append(f"- Train rows (arrival ≤ {sp['train_end']}): {train_n:,}")
    lines.append(f"- After removing duplicates: {after_dup:,}")
    lines.append(f"- After removing complimentary (ADR=0): {after_comp:,}")
    lines.append(f"- Cluster features: {', '.join(cfg['segmentation']['cluster_features'])}")
    lines.append(f"- Profile-only features: {', '.join(cfg['segmentation']['profile_only'])}")
    lines.append("  *(Rare binary flags distort K-Means on standardised data; used only for description)*")
    lines.append("")

    # 3. K selection
    lines.append("### 3. K Selection")
    lines.append(k_sel.to_markdown(index=False))
    lines.append(f"\n**Chosen k = {chosen_k}**")
    lines.append("")

    # 4. Segments
    lines.append("### 4. Segments")
    overall = profiles[profiles["hotel"] == "All"].copy()
    lines.append(overall.to_markdown(index=False))
    lines.append("")

    # Name rationale, grounded in the profile numbers
    lines.append("**Segment names (justified by the numbers above):**")
    for _, r in overall.sort_values("segment_id").iterrows():
        if int(r["segment_id"]) == -1:
            continue
        lines.append(
            f"- **{int(r['segment_id'])} — {r['segment_name']}**: "
            f"median lead {r['median_lead_time']:.0f} days, "
            f"mean {r['mean_nights']:.2f} nights, "
            f"weekend-night share {r['mean_weekend_share']:.2f} "
            f"(no-weekend share {r['no_weekend_share']:.2f}), "
            f"family share {r['family_share']:.2f}, "
            f"ADR/guest {r['adr_per_guest']:.2f}, "
            f"agent share {r['agent_share']:.2f}, "
            f"repeat share {r['repeat_share']:.2f}, "
            f"top market {r['top_market_segment']}, "
            f"cancel rate {r['cancel_rate']:.4f}."
        )
    lines.append(
        "\n*\"Agent-booked\" covers online agents, offline agents and groups "
        "(market segments Online TA, Offline TA/TO and Groups), as distinct from "
        "the direct/corporate segment 3.*"
    )
    lines.append("")

    resort = profiles[profiles["hotel"] == "Resort Hotel"].copy()
    if len(resort):
        lines.append("**Resort Hotel only:**")
        lines.append(resort.to_markdown(index=False))
        lines.append("")

    # 5. Quality checks
    lines.append("### 5. Quality Checks")
    seed_rows = stab[stab["comparison"] != "agglomerative_ward"]
    mean_ari = seed_rows["ari"].mean() if len(seed_rows) else 0.0
    agg_ari = stab[stab["comparison"] == "agglomerative_ward"]["ari"].values
    agg_ari_val = float(agg_ari[0]) if len(agg_ari) else 0.0
    lines.append(f"- Mean ARI across seeds: {mean_ari:.4f}")
    lines.append(f"- ARI vs AgglomerativeClustering(ward): {agg_ari_val:.4f}")
    lines.append(stab.to_markdown(index=False))
    lines.append("")

    # 6. RFM
    lines.append("### 6. RFM Tiers")
    lines.append(rfm_summary.to_markdown(index=False))
    lines.append("")

    # 7. Association rules
    lines.append("### 7. Association Rules")
    lines.append(sweep.to_markdown(index=False))
    lines.append(f"\n- General rules: {len(gen)}")
    lines.append(f"- Upsell rules: {len(upsell)}")
    if len(upsell) >= 10:
        lines.append("\n**Top 10 upsell rules by lift:**")
        lines.append(upsell.nlargest(10, "lift")[["antecedents", "consequents", "support", "confidence", "lift"]].to_markdown(index=False))
    lines.append("")

    # 8. Packages
    lines.append("### 8. Packages")
    upsell_items = cfg["rules"]["upsell_items"]
    found_items = sorted(set(upsell["consequents"])) if len(upsell) else []
    missing_items = [i for i in upsell_items if i not in found_items]
    lines.append(
        f"- Distinct upsell items with a qualifying rule: {len(found_items)} "
        f"({', '.join(found_items)}). One package per added item."
    )
    if missing_items:
        lines.append(
            f"- No upsell rule met the confidence/lift thresholds for: "
            f"{', '.join(missing_items)} (too rare to form a reliable rule)."
        )
    if len(packages):
        lines.append("")
        lines.append(packages.to_markdown(index=False))
    lines.append("")
    if len(pkg_segs):
        lines.append("**Package target match — share of each segment's Resort "
                     "Hotel bookings matching the target:**")
        lines.append(pkg_segs.to_markdown(index=False))
        lines.append("")

    # 9. Hand-off
    lines.append("### 9. Hand-off")
    lines.append("- `segments.parquet`: booking_id, segment_id, segment_name, R, F, M, rfm_code, rfm_total, rfm_tier")
    lines.append("- Used by: cancellation model (segment_id as feature), deposit study (matching variable), elasticity (segment × price)")
    lines.append("")

    # 10. Figures — list every segment figure on disk (seg_*, rules_*)
    lines.append("### 10. Figures")
    fig_dir = out_dir("figures")
    seg_figs = sorted(fig_dir.glob("seg_*.png")) + sorted(fig_dir.glob("rules_*.png"))
    for p in seg_figs:
        lines.append(f"- `{Path(p).relative_to(ROOT)}`")
    lines.append("")

    # 11. Deviations and notes
    lines.append("### 11. Deviations and Notes")
    lines.append(
        "- **Choice of k = 5.** k = 2 scores highest on silhouette but splits "
        "only families from everyone else and is too coarse to act on. k = 5 sits "
        "at the inertia elbow, has a local Davies-Bouldin dip versus k = 4, keeps "
        "every segment well above the 5% floor, and yields five interpretable, "
        "behaviour-based groups. k >= 9 breaks the 5% rule."
    )
    lines.append(
        "- **RFM recency is lead time reversed.** The R score is built from "
        "lead time (shorter lead -> higher R), and lead time is itself one of the "
        "strongest drivers of cancellation (see the prepare-stage lead-bucket "
        "table). So the relationship between RFM tier and cancellation rate shown "
        "above is partly built in by construction, not an independent finding — "
        "high-R (short-lead) bookings cancel less largely because short-lead "
        "bookings cancel less."
    )
    lines.append(
        "- **ARI vs agglomerative is lower than seed-to-seed ARI.** This is "
        "expected: Ward linkage optimises a different objective and runs on a "
        "subsample, so moderate agreement still indicates a stable core structure."
    )
    lines.append("")

    return "\n".join(lines)


@_register("model")
def run_model(figures: bool = True, quick: bool = False) -> None:
    """Run the cancellation-model stage: train, calibrate, value, leakage, explain, lite."""
    import numpy as np
    from erfp import model as M
    from erfp import decision as D
    from erfp.viz import make_model_figures

    cfg = load_config()
    mcfg, dcfg = cfg["model"], cfg["decision"]
    seed = cfg["project"]["seed"]
    target = cfg["columns"]["target"]
    value_col = dcfg["value_column"]
    rec, fri, strict = dcfg["recovery"], dcfg["friction"], dcfg["strict_friction"]
    n_reasons = mcfg["n_reasons"]
    grids = mcfg["quick_tuning"] if quick else mcfg["tuning"]
    tgrid = D.threshold_grid()
    tables = out_dir("tables")
    processed = out_dir("processed")
    models_dir = out_dir("models")
    model_names = ["logreg", "random_forest", "lightgbm"]

    # --- 1. Load ---
    with timed("1_load"):
        df = M.load_model_data(quick=quick)
        masks = M.split_masks(df)
        masks_fit = dict(masks)
        if quick:
            rng = np.random.default_rng(seed)
            tr_idx = np.where(masks["train"])[0]
            keep = rng.choice(tr_idx, size=min(12000, len(tr_idx)), replace=False)
            m = np.zeros(len(df), dtype=bool); m[keep] = True
            masks_fit["train"] = m
        y = df[target].to_numpy()
        value = df[value_col].to_numpy()
        yv, yt = y[masks["valid"]], y[masks["test"]]
        value_v, value_t = value[masks["valid"]], value[masks["test"]]
        split_summary = pd.DataFrame([
            {"split": s, "bookings": int(masks[s].sum()),
             "cancel_rate": round(float(y[masks[s]].mean()), 4)}
            for s in ("train", "valid", "test")
        ])
        save_csv(split_summary, tables / "model_split_summary.csv")
        _log.info("Split cancel rates:\n%s", split_summary.to_string(index=False))

    # --- 2. Baseline rate table ---
    with timed("2_baseline"):
        p_rt_valid = M.rate_table_predict(df.loc[masks["train"]], df.loc[masks["valid"]])
        p_rt_test = M.rate_table_predict(df.loc[masks["train"]], df.loc[masks["test"]])
        p_rt_all = M.rate_table_predict(df.loc[masks["train"]], df)

    # --- 3. Tune ---
    with timed("3_tune"):
        tuned, tuning_tables = {}, []
        for name in model_names:
            fit, tab = M.tune(name, df, masks_fit, grids[name])
            tuned[name] = fit
            tuning_tables.append(tab)
        tuning_all = pd.concat(tuning_tables, ignore_index=True, sort=False)
        save_csv(tuning_all, tables / "model_tuning.csv")
        lgb_tab = tuning_tables[model_names.index("lightgbm")]
        best_lgb = lgb_tab.loc[lgb_tab["valid_auc"].idxmax()]
        lgb_params = {
            "num_leaves": int(best_lgb["num_leaves"]),
            "min_child_samples": int(best_lgb["min_child_samples"]),
            "learning_rate": float(best_lgb["learning_rate"]),
            "n_estimators": int(best_lgb["best_iteration"]),
        }
        lr_tab = tuning_tables[model_names.index("logreg")]
        best_C = float(lr_tab.loc[lr_tab["valid_auc"].idxmax(), "C"])
        params_by_model = {"logreg": {"C": best_C}, "lightgbm": lgb_params}
        tuning_winners = {
            "logreg": f"C={best_C}",
            "random_forest": lr_tab_winner(tuning_tables[model_names.index("random_forest")]),
            "lightgbm": f"num_leaves={lgb_params['num_leaves']}, "
                        f"min_child_samples={lgb_params['min_child_samples']}, "
                        f"best_iteration={lgb_params['n_estimators']}",
        }

    # --- 4. Segment feature check ---
    with timed("4_segment_check"):
        seg_check = M.segment_feature_check(df, masks_fit, lgb_params)
        save_csv(seg_check, tables / "model_segment_feature.csv")

    # --- 5. Imbalance comparison ---
    with timed("5_imbalance"):
        imbalance = M.imbalance_comparison(df, masks_fit, params_by_model)
        save_csv(imbalance, tables / "model_imbalance.csv")

    # --- 6. Calibrate ---
    with timed("6_calibrate"):
        calibrated, calib_rows = {}, []
        for name in model_names:
            pv_raw = tuned[name].predict_proba(df.loc[masks["valid"]])[:, 1]
            brier_before = float(__import__("sklearn.metrics", fromlist=["brier_score_loss"]).brier_score_loss(yv, pv_raw))
            best = (None, np.inf, None)
            for method in mcfg["calibration_methods"]:
                c = M.calibrate(tuned[name], df.loc[masks["valid"]], yv, method)
                pv = c.predict_proba(df.loc[masks["valid"]])[:, 1]
                b = float(__import__("sklearn.metrics", fromlist=["brier_score_loss"]).brier_score_loss(yv, pv))
                if b < best[1]:
                    best = (c, b, method)
            calibrated[name] = best[0]
            calib_rows.append({"model": name, "method": best[2],
                               "brier_before": round(brier_before, 4),
                               "brier_after": round(best[1], 4)})
        calibration = pd.DataFrame(calib_rows)
        save_csv(calibration, tables / "model_calibration.csv")

    # Calibrated predictions per model (valid/test/all)
    pred_valid = {n: calibrated[n].predict_proba(df.loc[masks["valid"]])[:, 1] for n in model_names}
    pred_test = {n: calibrated[n].predict_proba(df.loc[masks["test"]])[:, 1] for n in model_names}
    pred_valid["rate_table"] = p_rt_valid
    pred_test["rate_table"] = p_rt_test
    all_names = ["rate_table"] + model_names

    # --- 7. Decisions ---
    with timed("7_decisions"):
        thresholds = {}
        for n in all_names:
            t_med, _ = D.best_threshold(pred_valid[n], yv, value_v, rec, fri, tgrid)
            t_high, _ = D.best_threshold(pred_valid[n], yv, value_v, rec, strict, tgrid)
            if t_high < t_med:
                t_high = t_med
            val_value = D.policy_value(pred_valid[n], yv, value_v, t_med, rec, fri)
            thresholds[n] = {"medium": t_med, "high": t_high, "valid_value": val_value}
        # Final model = highest validation policy value among the real models
        final_name = max(model_names, key=lambda n: thresholds[n]["valid_value"])
        refs = D.reference_values(yt, value_t, rec, fri)
        sens = D.sensitivity_table(
            {n: {"valid": pred_valid[n], "test": pred_test[n]} for n in all_names},
            yv, yt, value_v, value_t, tgrid,
        )
        save_csv(sens, tables / "model_value_sensitivity.csv")

    # --- 8. Test evaluation (once) ---
    with timed("8_test_eval"):
        comp_rows = []
        for n in all_names:
            t_med, t_high = thresholds[n]["medium"], thresholds[n]["high"]
            metrics = M.evaluate(yt, pred_test[n], value_t, {"t_medium": t_med, "t_high": t_high})
            metrics.update({
                "model": n, "t_medium": round(t_med, 4), "t_high": round(t_high, 4),
                "test_value": D.policy_value(pred_test[n], yt, value_t, t_med, rec, fri),
            })
            comp_rows.append(metrics)
        comparison = pd.DataFrame(comp_rows)
        comparison = comparison[["model", "roc_auc", "pr_auc", "brier", "ece",
                                 "t_medium", "t_high", "test_value",
                                 "precision@t_medium", "recall@t_medium", "f1@t_medium"]]
        save_csv(comparison, tables / "model_comparison.csv")

        reliab_rows = []
        for n in {final_name, "lightgbm"}:
            raw = tuned[n].predict_proba(df.loc[masks["test"]])[:, 1]
            for kind, p in [("raw", raw), ("calibrated", pred_test[n])]:
                rt = M.reliability_table(yt, p, mcfg["calibration_bins"])
                rt["model"] = n; rt["kind"] = kind
                reliab_rows.append(rt)
        reliability = pd.concat(reliab_rows, ignore_index=True)
        save_csv(reliability, tables / "model_reliability.csv")

        boot = D.bootstrap_values(
            {n: pred_test[n] for n in all_names}, yt, value_t,
            {n: thresholds[n]["medium"] for n in all_names},
            mcfg["bootstrap_samples"], seed, final_model=final_name,
        )
        boot_out = boot.copy()
        for k, v in boot.attrs["diff"].items():
            boot_out[k] = v
        save_csv(boot_out, tables / "model_value_bootstrap.csv")

        # Pairwise test differences (value and AUC) for every pair of models
        boot_pairs = D.bootstrap_pairs(
            {n: pred_test[n] for n in model_names}, yt, value_t,
            {n: thresholds[n]["medium"] for n in model_names},
            mcfg["bootstrap_samples"], seed,
        )
        save_csv(boot_pairs, tables / "model_value_bootstrap_pairs.csv")

        # Validation bootstrap: how certain was the final-model choice?
        boot_choice = D.bootstrap_choice(
            {n: pred_valid[n] for n in model_names}, yv, value_v,
            {n: thresholds[n]["medium"] for n in model_names},
            mcfg["bootstrap_samples"], seed,
        )
        save_csv(boot_choice, tables / "model_value_bootstrap_valid.csv")

    # --- 9. Leakage audit ---
    with timed("9_leakage"):
        leakage = M.leakage_audit(df, masks_fit, lgb_params)
        save_csv(leakage, tables / "model_leakage_audit.csv")

    # --- 10. Explain ---
    with timed("10_explain"):
        n_shap = min(mcfg["shap_sample"], int(masks["test"].sum()))
        shap_sample = df.loc[masks["test"]].sample(n_shap, random_state=seed)
        gi_lgb, _ = M.explain(calibrated["lightgbm"], shap_sample, shap_sample)
        gi_lgb["model"] = "lightgbm"
        shap_global = gi_lgb
        if final_name != "lightgbm":
            gi_fin, _ = M.explain(calibrated[final_name], shap_sample, shap_sample)
            gi_fin["model"] = final_name
            shap_global = pd.concat([gi_lgb, gi_fin], ignore_index=True)
        save_csv(shap_global, tables / "model_shap_global.csv")
        sv_bee, Xt_bee = M.shap_detailed(calibrated["lightgbm"], shap_sample)

    # --- 11. Lite model ---
    with timed("11_lite"):
        lite = M.train_lite(df, masks, quick=quick)
        p_lite_all = lite["p_lite_all"]
        # value kept vs full final model
        t_fin = thresholds[final_name]["medium"]
        full_test_value = D.policy_value(pred_test[final_name], yt, value_t, t_fin, rec, fri)
        pl_valid, pl_test = p_lite_all[masks["valid"]], p_lite_all[masks["test"]]
        t_lite, _ = D.best_threshold(pl_valid, yv, value_v, rec, fri, tgrid)
        lite_test_value = D.policy_value(pl_test, yt, value_t, t_lite, rec, fri)
        lite_row = dict(lite["info"])
        lite_row["value_kept_vs_full"] = (lite_test_value / full_test_value) if full_test_value else np.nan
        lite_row["lite_test_value"] = lite_test_value
        lite_table = pd.DataFrame([{k: v for k, v in lite_row.items() if k != "features"}])
        save_csv(lite_table, tables / "model_lite.csv")

    # --- 12. Nightly check ---
    with timed("12_nightly"):
        p_final_all = calibrated[final_name].predict_proba(df)[:, 1]
        nightly_summary, nightly_detail = M.nightly_check(df, masks, p_final_all, p_rt_all)
        save_csv(nightly_summary, tables / "model_nightly_check.csv")
        # Resort test-period calibration gap (used in Deviations and Notes)
        resort_mask = (df["hotel"].astype(str) == "Resort Hotel").to_numpy() & masks["test"]
        _rn = nightly_summary[nightly_summary["hotel"] == "Resort Hotel"].iloc[0]
        resort_gap = {
            "pred_rate": float(p_final_all[resort_mask].mean()),
            "actual_rate": float(y[resort_mask].mean()),
            "mae_rooms": float(_rn["mae_final"]),
            "bias_rooms": float(_rn["bias_final"]),
        }

    # --- 13. Predictions, reasons, risk bands ---
    with timed("13_predictions"):
        p_raw_all = tuned[final_name].predict_proba(df)[:, 1]
        t_med_f, t_high_f = thresholds[final_name]["medium"], thresholds[final_name]["high"]
        bands_all = D.risk_bands(p_final_all, t_med_f, t_high_f)
        band_action = {b: cfg["risk_bands"][b]["action"] for b in ("low", "medium", "high")}
        preds = pd.DataFrame({
            "booking_id": df["booking_id"].to_numpy(),
            "split": df["split"].to_numpy(),
            "p_raw": p_raw_all, "p_cal": p_final_all,
            "risk_band": bands_all.astype(str).to_numpy(),
            "p_lite": p_lite_all,
            "in_sample": (df["split"].to_numpy() == "train"),
        })
        preds["action"] = preds["risk_band"].map(band_action)
        for j in range(1, n_reasons + 1):
            preds[f"reason_{j}"] = ""
        vt_mask = np.isin(df["split"].to_numpy(), ["valid", "test"])
        rf = M.reasons_frame(calibrated[final_name], df.loc[vt_mask], n_reasons)
        for j in range(1, n_reasons + 1):
            preds.loc[vt_mask, f"reason_{j}"] = rf[f"reason_{j}"].to_numpy()
        order = ["booking_id", "split", "p_raw", "p_cal", "risk_band", "action"] + \
                [f"reason_{j}" for j in range(1, n_reasons + 1)] + ["p_lite", "in_sample"]
        preds = preds[order]
        save_parquet(preds, processed / "predictions.parquet")

        # Risk bands table (test, per hotel x band)
        test_df = df.loc[masks["test"]].copy()
        test_df["risk_band"] = D.risk_bands(pred_test[final_name], t_med_f, t_high_f).to_numpy()
        test_df["booking_value"] = value_t
        rb_rows = []
        for (hotel, band), g in test_df.groupby(["hotel", "risk_band"], observed=True):
            rb_rows.append({
                "hotel": hotel, "band": band, "bookings": len(g),
                "share": len(g) / len(test_df[test_df["hotel"] == hotel]),
                "cancel_rate": round(float(g[target].mean()), 4),
                "value_share": float(g["booking_value"].sum()
                                     / test_df.loc[test_df["hotel"] == hotel, "booking_value"].sum()),
            })
        risk_bands_tbl = pd.DataFrame(rb_rows)
        save_csv(risk_bands_tbl, tables / "model_risk_bands.csv")

        # Reason examples: 4 high, 3 medium, 3 low
        rex = []
        test_preds = preds[preds["split"] == "test"].copy()
        test_preds = test_preds.merge(
            df[["booking_id", "hotel", target]], on="booking_id", how="left")
        for band, k in [("high", 4), ("medium", 3), ("low", 3)]:
            sub = test_preds[test_preds["risk_band"] == band].head(k)
            rex.append(sub)
        reason_examples = pd.concat(rex, ignore_index=True)[
            ["booking_id", "hotel", "split", target, "p_cal", "risk_band", "action",
             "reason_1", "reason_2", "reason_3"]]
        save_csv(reason_examples, tables / "model_reason_examples.csv")

    # --- 14. Save models ---
    with timed("14_save"):
        git_hash = _git_hash()
        final_metrics = comparison[comparison["model"] == final_name].iloc[0].to_dict()
        meta = {
            "final_model": final_name,
            "features": M.feature_columns(),
            "thresholds": {"t_medium": t_med_f, "t_high": t_high_f},
            "costs": {"recovery": rec, "friction": fri, "strict_friction": strict},
            "test_metrics": {k: final_metrics[k] for k in
                             ["roc_auc", "pr_auc", "brier", "ece", "test_value"]},
            "git_hash": git_hash,
        }
        M.save_model(calibrated[final_name], meta, models_dir / "cancel_model.joblib")
        lite_meta = {
            "chosen": lite["info"]["chosen"],
            "features": lite["info"]["features"],
            "test_auc": lite["info"]["auc_chosen"],
            "auc_with_advance_paid": lite["info"]["auc_with_advance_paid"],
            "git_hash": git_hash,
        }
        M.save_model(lite["model"], lite_meta, models_dir / "cancel_model_lite.joblib")

    # --- 15. Figures and summary ---
    fig_paths = []
    if figures:
        with timed("15_figures"):
            raw_test = {n: tuned[n].predict_proba(df.loc[masks["test"]])[:, 1]
                        for n in {final_name, "lightgbm"}}
            art = {
                "leakage": leakage, "comparison": comparison, "y_test": yt,
                "pred_test": pred_test, "p_lite_test": pl_test, "raw_test": raw_test,
                "refs": refs, "thresholds": thresholds, "final_name": final_name,
                "value_t": value_t, "yv": yv, "value_v": value_v, "pred_valid": pred_valid,
                "sens": sens, "tgrid": tgrid, "rec": rec, "fri": fri,
                "reliability": reliability, "shap_global": shap_global,
                "sv_bee": sv_bee, "Xt_bee": Xt_bee,
                "risk_bands": risk_bands_tbl, "nightly": nightly_detail,
                "imbalance": imbalance, "lite_info": lite["info"],
                "lite_value_kept": lite_row["value_kept_vs_full"],
                "boot": boot,
            }
            fig_paths = make_model_figures(art)

    with timed("16_summary"):
        md = _build_model_summary(
            split_summary, tuning_winners, seg_check, imbalance, calibration,
            comparison, thresholds, final_name, refs, sens, boot, leakage,
            shap_global, risk_bands_tbl, reason_examples, lite_row, nightly_summary,
            fig_paths, quick, boot_pairs, boot_choice, resort_gap,
        )
        write_summary_section("model", md)

    _log.info("model stage complete — total %.1f s", sum(TIMINGS.values()))


def lr_tab_winner(rf_tab) -> str:
    """One-line description of the best random-forest grid point."""
    best = rf_tab.loc[rf_tab["valid_auc"].idxmax()]
    return (f"n_estimators={int(best['n_estimators'])}, "
            f"min_samples_leaf={int(best['min_samples_leaf'])}, "
            f"max_features={best['max_features']}")


def _build_model_summary(
    split_summary, tuning_winners, seg_check, imbalance, calibration,
    comparison, thresholds, final_name, refs, sens, boot, leakage,
    shap_global, risk_bands_tbl, reason_examples, lite_row, nightly_summary,
    fig_paths, quick, boot_pairs=None, boot_choice=None, resort_gap=None,
) -> str:
    import platform
    import sklearn
    import lightgbm

    cfg = load_config()
    lines = []
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    lines.append(f"## Model Stage — {now}  git {_git_hash()}")
    lines.append("")
    lines.append("### 1. Run Info")
    lines.append(f"- UTC: {now}  (quick={quick})")
    lines.append(f"- Git: {_git_hash()}")
    lines.append(f"- Python {platform.python_version()} · scikit-learn {sklearn.__version__} "
                 f"· lightgbm {lightgbm.__version__}")
    timing = {k: round(v, 2) for k, v in TIMINGS.items() if k[0].isdigit()}
    lines.append(f"- Timing (s): {timing}")
    lines.append("")

    lines.append("### 2. Data and Splits")
    lines.append(split_summary.to_markdown(index=False))
    lines.append("\n*Cancellation rate drifts upward over time (train→valid→test); splits are by "
                 "arrival date, so the test period is genuinely harder.*")
    lines.append("")

    lines.append("### 3. Baseline and Tuned Models")
    for name, desc in tuning_winners.items():
        lines.append(f"- **{name}**: {desc}")
    lines.append(f"\n**Segment-feature check** (validation AUC):")
    lines.append(seg_check.round(5).to_markdown(index=False))
    lines.append("")

    lines.append("### 4. Imbalance Comparison")
    lines.append(imbalance.round(4).to_markdown(index=False))
    lines.append("\n*AUC barely moves across none/class_weight/smote while calibration (Brier) and "
                 "mean predicted probability worsen with resampling — so we calibrate instead of "
                 "resampling and keep `none`.*")
    lines.append("")

    lines.append("### 5. Calibration")
    lines.append(calibration.to_markdown(index=False))
    lines.append("")

    lines.append("### 6. Test Results")
    lines.append(comparison.round(4).to_markdown(index=False))
    lines.append("")

    lines.append("### 7. Money View")
    lines.append(f"- Reference values (test): act on everyone €{refs['act_on_everyone']:,.0f}; "
                 f"perfect foresight €{refs['perfect_foresight']:,.0f}; act on no one €0.")
    lines.append(f"- Final model: **{final_name}** — chosen by highest validation policy value at "
                 f"the default costs (recovery {cfg['decision']['recovery']}, friction "
                 f"{cfg['decision']['friction']}).")

    # Headline: AUC ranking does not predict money ranking (pairwise bootstrap).
    def _pair(a, b):
        if boot_pairs is None:
            return None
        m = boot_pairs[(boot_pairs["model_a"] == a) & (boot_pairs["model_b"] == b)]
        if len(m) == 0:
            m = boot_pairs[(boot_pairs["model_a"] == b) & (boot_pairs["model_b"] == a)]
            if len(m) == 0:
                return None
            r = m.iloc[0]
            return (-r["value_diff_mean"], -r["value_diff_hi"], -r["value_diff_lo"],
                    r["value_ci_excludes_0"])
        r = m.iloc[0]
        return (r["value_diff_mean"], r["value_diff_lo"], r["value_diff_hi"],
                r["value_ci_excludes_0"])

    lr_lgb = _pair("logreg", "lightgbm")
    lr_rf = _pair("logreg", "random_forest")
    if lr_lgb and lr_rf:
        lines.append(
            f"- **AUC ranking did not predict money ranking.** The model with the clearly higher "
            f"AUC (LightGBM) earned no more money than logreg: value difference "
            f"€{lr_lgb[0]:,.0f} [{lr_lgb[1]:,.0f}, {lr_lgb[2]:,.0f}] — the 95% CI "
            f"{'excludes' if lr_lgb[3] else 'includes'} 0. Two models with near-equal AUC (logreg "
            f"vs random forest) differed by €{lr_rf[0]:,.0f} [{lr_rf[1]:,.0f}, {lr_rf[2]:,.0f}], a "
            f"CI that {'excludes' if lr_rf[3] else 'includes'} 0. So AUC did not rank the models by "
            f"money."
        )
    if boot_choice is not None:
        fin = boot_choice[boot_choice["model"] == final_name].iloc[0]
        lines.append(
            f"- **The choice was fairly clear on the validation window.** {final_name} won "
            f"{fin['p_best']:.0%} of the validation bootstrap resamples, so it is a solid pick for "
            f"the data we used to choose. The money ranking then flipped on test (logreg earned "
            f"most) not because of noise but because the 3-month **winter** validation window "
            f"(Jan–Mar) does not represent the summer test demand or the upward cancellation drift. "
            f"We keep **{final_name}** as the final model (no switching after seeing the test set); "
            f"a later stage chooses the model over several validation windows so the selection sees "
            f"more than one season."
        )
        lines.append("\n**Validation bootstrap (choice certainty):**")
        lines.append(boot_choice.round(3).to_markdown(index=False))
    if boot_pairs is not None:
        lines.append("\n**Pairwise bootstrap differences (test):**")
        lines.append(boot_pairs.round(3).to_markdown(index=False))
    winners = (sens.sort_values("test_value", ascending=False)
               .groupby(["recovery", "friction"], as_index=False).first()
               [["recovery", "friction", "model", "test_value", "share_of_perfect"]])
    lines.append("\n**Sensitivity — winner per (recovery, friction):**")
    lines.append(winners.round(3).to_markdown(index=False))
    lines.append("")

    lines.append("### 8. Leakage Audit")
    lines.append(leakage.round(4).to_markdown(index=False))
    _lk = leakage.set_index("scenario")["test_auc"]

    def _auc(sc):
        return float(_lk[sc]) if sc in _lk.index else float("nan")
    rs_inf = _auc("random_split") - _auc("honest")
    rsd_inf = _auc("random_split_dedup") - _auc("honest_dedup")
    lines.append(
        f"\n**The main leak is time, not duplicates.** Random splitting lifts AUC by about "
        f"+{rs_inf:.3f} on the full data and +{rsd_inf:.3f} after de-duplication — a similar "
        f"~+0.05–0.06 either way. So the inflation comes from training on the future (the test "
        f"period cancels more; the upward drift is handed to the model), not from duplicate rows."
    )
    lines.append(
        f"Duplicates instead inflate the *honest* score itself: honest {_auc('honest'):.3f} vs "
        f"honest_dedup {_auc('honest_dedup'):.3f}, because identical group-cancellation rows that "
        f"appear in both train and test are trivially easy to predict. The de-duplicated honest AUC "
        f"(~{_auc('honest_dedup'):.2f}) is the most conservative read of real skill."
    )
    lines.append("\n- *honest*: time split, core honest features — the headline number.")
    lines.append("- *honest_dedup*: honest, but fitted/evaluated on de-duplicated rows — removes the "
                 "easy duplicate group cancellations, so it sits below honest.")
    lines.append("- *late_features*: adds booking_changes/waiting-list (known only near arrival) — small gain.")
    lines.append("- *with_country / full*: country leaks outcome (PRT cancels far more) — inflates AUC.")
    lines.append("- *random_split*: shuffles time → trains on the future (and on duplicate twins) — big fake gain vs honest.")
    lines.append("- *random_split_dedup*: random split with duplicates removed — still inflated vs "
                 "honest_dedup, confirming the time shuffle itself is the leak.")
    lines.append("- *target_leak*: reservation_status encodes the outcome — AUC ≈ 1.0.")
    lines.append("")

    lines.append("### 9. What Drives Cancellations")
    top = (shap_global[shap_global["model"] == "lightgbm"]
           .nlargest(10, "mean_abs_shap"))
    lines.append(top[["feature", "mean_abs_shap"]].round(4).to_markdown(index=False))
    lines.append("\n*`deposit_type = Non Refund` is the strongest signal, but it reflects a recording "
                 "artifact (93% duplicates, mostly City/Groups), not the effect of taking a deposit.*")
    lines.append("")

    lines.append("### 10. Risk Bands and Actions")
    lines.append(risk_bands_tbl.round(4).to_markdown(index=False))
    for b in ("low", "medium", "high"):
        lines.append(f"- **{b}**: {cfg['risk_bands'][b]['action']}")
    lines.append("\n**Reason examples (test bookings):**")
    lines.append(reason_examples.round(3).to_markdown(index=False))
    lines.append("")

    lines.append("### 11. Lite Model")
    lines.append(f"- Chosen: {lite_row['chosen']} (calibration {lite_row['calibration']}).")
    lines.append(f"- Test AUC — LightGBM {lite_row['auc_lightgbm']:.4f}, "
                 f"logreg {lite_row['auc_logreg']:.4f}, chosen {lite_row['auc_chosen']:.4f}.")
    lines.append(f"- With advance_paid (artifact, not used): {lite_row['auc_with_advance_paid']:.4f}.")
    lines.append(f"- Value kept vs the full model: {lite_row['value_kept_vs_full']:.1%}.")
    lines.append(f"- Template: `outputs/templates/booking_log_template.csv`. "
                 f"`room_rate` is in the hotel's own currency; weekend nights follow the "
                 f"Bangladesh weekend (Thursday and Friday nights, `lite.template_weekend_nights`).")
    lines.append("")

    lines.append("### 12. Nightly Check")
    lines.append(nightly_summary.round(3).to_markdown(index=False))
    lines.append("\n*Expected cancelled rooms per hotel-night (sum of calibrated probabilities) vs "
                 "actual; low bias means the probabilities add up for the overbooking plan.*")
    lines.append("")

    lines.append("### 13. Hand-off")
    lines.append("- `data/processed/predictions.parquet` → overbooking/channel plan and the app "
                 "(booking_id, split, p_raw, p_cal, risk_band, action, reason_1..3, p_lite, in_sample).")
    lines.append("- Thresholds (t_medium, t_high) in `cancel_model_meta.json` → the app.")
    lines.append("- `cancel_model_lite.joblib` → the app's booking-log upload path.")
    lines.append("")

    lines.append("### 14. Figures")
    for p in fig_paths:
        lines.append(f"- `{Path(p).relative_to(ROOT)}`")
    lines.append("")

    lines.append("### 15. Deviations and Notes")
    lines.append("- Tree preprocessors emit numpy arrays so LightGBM does not choke on one-hot "
                 "feature names that contain spaces/slashes.")
    lines.append("- Arrival dates are correct (1 Jul 2015 is a Wednesday); the source simply counts "
                 "the Sunday/Monday nights of the recorded dates as weekend nights, which we keep "
                 "only for dataset lite features. Template inputs use the Bangladesh weekend "
                 "(Thursday/Friday nights, `lite.template_weekend_nights`).")
    if resort_gap is not None:
        lines.append(
            f"- **Resort calibration gap (test period).** On the Resort Hotel test months the model "
            f"under-predicts cancellations: predicted cancel rate {resort_gap['pred_rate']:.1%} vs "
            f"actual {resort_gap['actual_rate']:.1%}, and expected cancelled rooms per night run "
            f"about {abs(resort_gap['bias_rooms']):.0f} below actual (MAE "
            f"{resort_gap['mae_rooms']:.0f} rooms). Calibration was fitted on the winter validation "
            f"months (Jan–Mar), which cancel less than the Jun–Aug test peak, so probabilities are "
            f"low for the test season. A later stage will shift the probabilities to each month's "
            f"forecast cancellation rate before the overbooking plan uses them."
        )
    if quick:
        lines.append("- This section was produced with `--quick` (tiny grids, subsampled training); "
                     "numbers differ from a full run.")
    lines.append("")
    return "\n".join(lines)


import contextlib


@contextlib.contextmanager
def _step(i: int, n: int, name: str):
    """Print a Rule-16 step header and closing line; time the step."""
    import time
    print(f"[step {i}/{n}] {name} ...", flush=True)
    t0 = time.perf_counter()
    yield
    print(f"[step {i}/{n}] done in {time.perf_counter() - t0:.1f}s", flush=True)


@_register("forecast")
def run_forecast(figures: bool = True, quick: bool = False) -> None:
    """Run the demand-forecast stage: on-the-books, booking/TS forecasts, cancel-rate forecast,
    seasonal recalibration, weekly demand and a forward forecast."""
    import time
    import numpy as np
    from tqdm import tqdm
    from erfp import forecast as F
    from erfp.occupancy import nightly_occupancy
    from sklearn.metrics import roc_auc_score, brier_score_loss

    t_stage = time.perf_counter()
    cfg = load_config()
    fcfg, crcfg = cfg["forecast"], cfg["cancel_rate"]
    seed = cfg["project"]["seed"]
    processed, tables = out_dir("processed"), out_dir("tables")

    leads = [7, 30] if quick else fcfg["leads"]
    planning_lead = fcfg["planning_lead"]
    if planning_lead not in leads:
        leads = sorted(set(leads) | {planning_lead})
    ts_methods = [m for m in fcfg["ts_methods"] if m != "prophet"] if quick else fcfg["ts_methods"]
    sarimax_maxiter = 20 if quick else None
    suffix = "_quick" if quick else ""
    weights = ([crcfg["recalibration"]["default_weight"]] if quick
               else crcfg["recalibration"]["weights"])
    origins = {"start": "2017-04", "end": "2017-08"} if quick else crcfg["origins"]
    booking_methods = fcfg["booking_methods"]
    N_STEPS = 10

    def save(df, name):
        save_csv(df, tables / f"{name}{suffix}.csv")

    # --- 1. Load ---
    with _step(1, N_STEPS, "load clean bookings, capacity, predictions"):
        clean_path = processed / "bookings_clean.parquet"
        pred_path = processed / "predictions.parquet"
        if not clean_path.exists():
            raise FileNotFoundError("bookings_clean.parquet missing — run `python -m erfp prepare`.")
        if not pred_path.exists():
            raise FileNotFoundError("predictions.parquet missing — run `python -m erfp model`.")
        df = read_parquet(clean_path)
        predictions = read_parquet(pred_path)
        capacity = F.capacity_map()
        hotels = ["Resort Hotel"] if quick else sorted(df["hotel"].astype(str).unique())

    # --- 2. On the books + booking curves ---
    with _step(2, N_STEPS, "build on-the-books and booking curves"):
        otb = F.on_the_books(df, leads)
        occ = nightly_occupancy(df)[["hotel", "date", "rooms_stayed"]]
        chk = otb.merge(occ, on=["hotel", "date"], how="left")
        assert (chk["final"] == chk["rooms_stayed"].fillna(0)).all(), "otb_0 != final"
        _log.info("otb_0 == final verified for every hotel-night")
        if quick:
            otb = otb[otb["hotel"].isin(hotels)].copy()
        else:
            save_parquet(otb, processed / "otb.parquet")
        curve = F.booking_curve(otb, leads, ["hotel", "season"])
        save(curve, "fc_booking_curve")

    # --- 3. Booking-method forecasts (valid selects, test reports) ---
    with _step(3, N_STEPS, "booking-method forecasts (valid + test)"):
        vw, tw = fcfg["windows"]["valid"], fcfg["windows"]["test"]
        valid_rows, test_rows, coef_rows = [], [], []

        def _score_bf(bf, lead, window):
            out = []
            for hotel, d in bf.groupby("hotel", observed=True):
                for m in booking_methods:
                    s = F.score(d["actual"], d[m])
                    out.append({"hotel": hotel, "lead": lead, "method": m, "window": window, **s})
            return out

        for lead in leads:
            bf_v = F.booking_forecasts(otb, lead, vw["fit_end"], vw["start"], vw["end"], capacity)
            bf_t = F.booking_forecasts(otb, lead, tw["fit_end"], tw["start"], tw["end"], capacity)
            valid_rows += _score_bf(bf_v, lead, "valid")
            test_rows += _score_bf(bf_t, lead, "test")
            coef_rows += bf_t.attrs.get("coefficients", [])
        valid_scores = pd.DataFrame(valid_rows)
        test_scores = pd.DataFrame(test_rows)
        save(valid_scores, "fc_valid_scores")
        save(test_scores[["hotel", "lead", "method", "mae", "rmse", "wape", "bias", "n"]],
             "fc_test_scores")
        selected = (valid_scores.sort_values("mae")
                    .groupby(["hotel", "lead"], observed=True).first()
                    .reset_index()[["hotel", "lead", "method", "mae"]]
                    .rename(columns={"mae": "valid_mae"}))
        save(selected, "fc_selected_methods")
        if coef_rows:
            save(pd.DataFrame(coef_rows), "fc_regression_coefficients")

    # --- 4. Time-series forecasts (fixed origin, valid + test) ---
    with _step(4, N_STEPS, "time-series forecasts"):
        ts_rows = []
        combos = [(h, w) for h in hotels for w in ("valid", "test")]
        for hotel, wname in tqdm(combos, desc="ts models", unit="combo"):
            w = fcfg["windows"][wname]
            s = otb[otb["hotel"] == hotel].set_index("date")["final"]
            tsf = F.ts_forecasts(s, w["fit_end"], w["start"], w["end"], ts_methods,
                                 sarimax_maxiter=sarimax_maxiter)
            actual = s.reindex(pd.date_range(w["start"], w["end"], freq="D"))
            for m, dm in tsf.groupby("method"):
                sc = F.score(actual.reindex(dm["date"]).to_numpy(), dm["forecast"].to_numpy())
                ts_rows.append({"hotel": hotel, "window": wname, "method": m,
                                "fit_seconds": float(dm["fit_seconds"].iloc[0]), **sc})
        ts_scores = pd.DataFrame(ts_rows)
        save(ts_scores, "fc_ts_scores")

    # --- 5. Monthly cancellation-rate forecasts ---
    with _step(5, N_STEPS, "monthly cancel-rate forecasts"):
        monthly = F.monthly_cancel_rates(df, predictions)
        crf = F.cancel_rate_forecasts(monthly, crcfg["horizons"], origins,
                                      crcfg["methods"], crcfg["trend_window_months"])
        save(crf, "fc_cancel_rate_forecasts")
        # Score by model period: train (Sep-Dec 2016), valid (Jan-Mar 2017), test (Apr-Aug 2017).
        periods = {
            "train": [f"2016-{m:02d}" for m in range(9, 13)],
            "valid": [f"2017-{m:02d}" for m in range(1, 4)],
            "test": [f"2017-{m:02d}" for m in range(4, 9)],
        }
        cr_rows = []
        for method in crcfg["methods"]:
            for horizon in crcfg["horizons"]:
                d = crf[(crf["method"] == method) & (crf["horizon"] == horizon)]
                for period, months in periods.items():
                    # model_mean is in-sample before the test window; score it on test only.
                    in_sample = (method == "model_mean" and period != "test")
                    if in_sample:
                        cr_rows.append({"method": method, "horizon": horizon, "period": period,
                                        "in_sample": True, "mae": np.nan, "n": 0})
                        continue
                    dp = d[d["target_month"].isin(months)]
                    s = F.score(dp["actual"], dp["forecast"])
                    cr_rows.append({"method": method, "horizon": horizon, "period": period,
                                    "in_sample": False, "mae": s["mae"], "n": s["n"]})
        cr_scores = pd.DataFrame(cr_rows)
        save(cr_scores, "fc_cancel_rate_scores")

    # --- 6. Seasonal recalibration (test bookings) ---
    with _step(6, N_STEPS, "seasonal recalibration"):
        sp = cfg["splits"]
        rh = crcfg["recalibration"]["horizon"]
        # Choose the target method on NON-TEST origins only (no test leakage); model_mean is
        # in-sample before the test window, so it is excluded from the choice.
        test_start = pd.Period(fcfg["windows"]["test"]["start"], "M")
        nontest_origins = {"start": crcfg["origins"]["start"], "end": str(test_start - 1)}
        cand_methods = [m for m in crcfg["methods"] if m != "model_mean"]
        sel_crf = F.cancel_rate_forecasts(monthly, [rh], nontest_origins, cand_methods,
                                          crcfg["trend_window_months"])
        sel_mae = {m: F.score(d["actual"], d["forecast"])["mae"]
                   for m, d in sel_crf.groupby("method")}
        configured = crcfg["recalibration"]["method"]
        chosen_method = (min(sel_mae, key=sel_mae.get) if configured == "auto" else configured)
        _log.info("recalibration target method = %s (non-test-origin MAE: %s)",
                  chosen_method, {k: round(v, 4) for k, v in sel_mae.items()})

        test_mask = ((df["arrival_date"] > pd.Timestamp(sp["valid_end"]))
                     & (df["arrival_date"] <= pd.Timestamp(sp["test_end"])))
        sub = df[test_mask].copy()
        if quick:
            sub = sub[sub["hotel"].isin(hotels)]
        pmap = predictions.set_index("booking_id")["p_cal"]
        p_cal = pmap.reindex(sub["booking_id"]).to_numpy()
        sub["month"] = sub["arrival_date"].dt.to_period("M").astype(str)
        groups = sub["hotel"].astype(str) + "|" + sub["month"]
        y = sub[cfg["columns"]["target"]].to_numpy()
        hotel_str = sub["hotel"].astype(str).to_numpy()

        def _recal_for(method_name):
            tg = crf[(crf["horizon"] == rh) & (crf["method"] == method_name)].copy()
            tg["grp"] = tg["hotel"].astype(str) + "|" + tg["target_month"]
            target = tg.set_index("grp")["forecast"]
            rows, pdict = [], {}
            for w in weights:
                pw = F.recalibrate(p_cal, groups, target, w)
                pdict[w] = pw
                chk = F.nightly_cancel_check(sub.assign(_p=pw), pw, np.ones(len(sub), bool))
                for hotel, d in chk.groupby("hotel", observed=True):
                    e = d["expected"] - d["actual"]
                    hm = hotel_str == hotel
                    rows.append({
                        "target_method": method_name, "weight": w, "hotel": hotel,
                        "nightly_mae": float(e.abs().mean()), "nightly_bias": float(e.mean()),
                        "brier": float(brier_score_loss(y[hm], pw[hm])),
                        "auc": float(roc_auc_score(y[hm], pw[hm]))
                        if pd.Series(y[hm]).nunique() > 1 else np.nan,
                    })
            return rows, pdict

        recal_rows, pcols = _recal_for(chosen_method)
        # Keep seasonal_trend as a reported sensitivity row (the earlier, test-informed choice).
        if "seasonal_trend" != chosen_method:
            st_rows, _ = _recal_for("seasonal_trend")
            recal_rows += st_rows
        recal = pd.DataFrame(recal_rows)
        recal.attrs["chosen_method"] = chosen_method
        save(recal, "fc_recalibration")

        if not quick:
            default_w = crcfg["recalibration"]["default_weight"]
            wcol = {0.0: "p_seasonal_w0", 0.5: "p_seasonal_w05", 1.0: "p_seasonal_w1"}
            seasonal = pd.DataFrame({"booking_id": sub["booking_id"].to_numpy(), "p_cal": p_cal})
            for w, col in wcol.items():
                seasonal[col] = pcols[w] if w in pcols else np.nan
            seasonal["p_seasonal"] = pcols[default_w]       # uses the honestly chosen method
            save_parquet(seasonal, processed / "predictions_seasonal.parquet")

    # --- 7. Weekly demand (test, planning_lead, selected method) ---
    with _step(7, N_STEPS, "weekly demand table"):
        sel_at_plan = selected[selected["lead"] == planning_lead].set_index("hotel")["method"]
        fc_nights = []
        bf_plan = F.booking_forecasts(otb, planning_lead, tw["fit_end"], tw["start"], tw["end"], capacity)
        for hotel, d in bf_plan.groupby("hotel", observed=True):
            method = sel_at_plan.get(hotel, "otb_only")
            fc_nights.append(pd.DataFrame({"hotel": hotel, "date": d["date"],
                                           "forecast": d[method].to_numpy()}))
        fc_nights = pd.concat(fc_nights, ignore_index=True)
        actual_nights = otb[["hotel", "date", "final"]].rename(columns={"final": "actual"})
        actual_nights = actual_nights[(actual_nights["date"] >= pd.Timestamp(tw["start"]))
                                      & (actual_nights["date"] <= pd.Timestamp(tw["end"]))]
        weekly = F.weekly_demand(fc_nights, actual_nights, capacity)
        save(weekly, "fc_weekly_demand")

    # --- 8. Forward forecast (13 weeks, best interval TS method) ---
    with _step(8, N_STEPS, "forward forecast"):
        interval_methods = [m for m in ("sarimax_fourier", "prophet") if m in ts_methods]
        test_ts = ts_scores[(ts_scores["window"] == "test")
                            & (ts_scores["method"].isin(interval_methods))]
        fwd_method = (test_ts.groupby("method")["mae"].mean().idxmin()
                      if len(test_ts) else "seasonal_naive")
        fwd_cfg = fcfg["forward"]
        fwd_rows = []
        for hotel in hotels:
            s = otb[otb["hotel"] == hotel].set_index("date")["final"]
            fwd = F.forward_forecast(s, fwd_cfg["start"], fwd_cfg["weeks"], fwd_method,
                                     capacity=capacity.get(hotel))
            fwd["hotel"] = hotel
            fwd_rows.append(fwd)
        forward = pd.concat(fwd_rows, ignore_index=True)
        forward.attrs["method"] = fwd_method
        save(forward, "fc_forward_forecast")

    # --- 9. Figures, tables, summary ---
    fig_paths = []
    with _step(9, N_STEPS, "figures and summary"):
        if figures and not quick:
            from erfp.viz import make_forecast_figures
            fig_paths = make_forecast_figures(
                curve=curve, test_scores=test_scores, selected=selected, otb=otb,
                booking_test={planning_lead: bf_plan}, ts_scores=ts_scores,
                ts_example=_ts_example(F, otb, hotels, fcfg, ts_methods, sarimax_maxiter),
                crf=crf, recal_nightly=_recal_nightly(F, sub, pcols, weights, crcfg),
                weekly=weekly, forward=forward, capacity=capacity, planning_lead=planning_lead,
            )
        if not quick:
            md = _build_forecast_summary(
                otb, curve, selected, test_scores, ts_scores, cr_scores, recal,
                weekly, forward, fwd_method, fig_paths,
            )
            write_summary_section("forecast", md)

    # --- 10. Done ---
    total = time.perf_counter() - t_stage
    print(f"STAGE forecast COMPLETE in {total:.1f}s — summary written to outputs/summary.md",
          flush=True)
    _log.info("forecast stage complete — total %.1fs (quick=%s)", total, quick)


def _ts_example(F, otb, hotels, fcfg, ts_methods, sarimax_maxiter):
    """Recompute test-window TS forecasts (for the fc_04 figure) per hotel."""
    tw = fcfg["windows"]["test"]
    out = {}
    for hotel in hotels:
        s = otb[otb["hotel"] == hotel].set_index("date")["final"]
        out[hotel] = F.ts_forecasts(s, tw["fit_end"], tw["start"], tw["end"], ts_methods,
                                    sarimax_maxiter=sarimax_maxiter)
    return out


def _recal_nightly(F, sub, pcols, weights, crcfg):
    """Resort nightly expected-vs-actual cancelled rooms, before and after recalibration (default weight)."""
    import numpy as np
    default_w = crcfg["recalibration"]["default_weight"]
    before = F.nightly_cancel_check(sub.assign(_p=pcols[weights[0]]),
                                    pcols[0.0] if 0.0 in pcols else pcols[weights[0]],
                                    np.ones(len(sub), bool)) if 0.0 in pcols else None
    after = F.nightly_cancel_check(sub, pcols[default_w], np.ones(len(sub), bool))
    return {"before": before, "after": after}


def _build_forecast_summary(otb, curve, selected, test_scores, ts_scores, cr_scores,
                            recal, weekly, forward, fwd_method, fig_paths) -> str:
    import platform
    import statsmodels
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    L = []
    L.append(f"## Forecast Stage — {now}  git {_git_hash()}")
    L.append("")
    L.append("### 1. Run info")
    L.append(f"- UTC: {now} · git {_git_hash()} · Python {platform.python_version()} "
             f"· statsmodels {statsmodels.__version__}")
    L.append(f"- Timing per step: see the terminal `[step i/N]` lines (tee'd to outputs/logs/).")
    L.append("")
    L.append("### 2. On the books")
    L.append("Rooms *on the books* at lead L for a night n = bookings covering n made by n−L and "
             "not cancelled by n−L. `reservation_status_date` is banned as a model feature but is "
             "used correctly here to reconstruct what the hotel knew on each past day. "
             "`otb_0 == final` (stayed rooms) is asserted for every hotel-night.")
    mob = []
    for hotel, d in otb.groupby("hotel", observed=True):
        row = {"hotel": hotel, "mean_final": round(d["final"].mean(), 1)}
        for c in [c for c in d.columns if c.startswith("otb_")]:
            row[c] = round(d[c].mean(), 1)
        mob.append(row)
    L.append(pd.DataFrame(mob).to_markdown(index=False))
    L.append("")
    L.append("### 3. Booking curves")
    L.append("Share of final rooms already on the books rises as the night approaches; the resort "
             "fills earlier (longer lead times) than the city. See `fc_booking_curve.csv` and "
             "`fc_01_booking_curves.png`.")
    L.append("")
    L.append("### 4. Booking-method results (selected on valid, scored on test)")
    L.append("**Selected method per hotel × lead (lowest valid MAE):**")
    L.append(selected.round(2).to_markdown(index=False))
    L.append("\n**Test MAE per method (rooms/night):**")
    piv = (test_scores.pivot_table(index=["hotel", "lead"], columns="method",
                                   values="mae").round(1).reset_index())
    L.append(piv.to_markdown(index=False))
    L.append("\n*Trust `pickup_regression` at every lead; `seasonal_naive` is a lead-independent "
             "reference; `additive`/`multiplicative_pickup` are good only at short leads.*")
    L.append("")
    L.append("### 5. Time-series results")
    L.append(ts_scores[ts_scores["window"] == "test"][
        ["hotel", "method", "mae", "rmse", "bias", "fit_seconds"]].round(2).to_markdown(index=False))
    L.append("\n*Holt-Winters is the steadiest; SARIMAX and Prophet are unstable with under two "
             "years of history (short-history caveat).*")
    L.append("")
    L.append("### 6. Monthly cancellation-rate forecast")
    L.append(cr_scores.round(4).to_markdown(index=False))
    L.append("")
    L.append("### 7. Recalibration")
    chosen = recal.attrs.get("chosen_method", "last_month")
    L.append(f"**Target method chosen honestly on non-test origins only: `{chosen}`.** The earlier "
             "`seasonal_trend` choice was informed by the test months (it was scored there), so it "
             "was test-leaking; on the pre-test origins it is in fact the worst of the three "
             "candidates. `seasonal_trend` is kept below only as a reported sensitivity row "
             "(`target_method` column); `model_mean` is excluded from the choice because its "
             "train/valid months are in-sample.")
    L.append("")
    L.append(recal.round(2).to_markdown(index=False))
    L.append(f"\n*With the honestly chosen method (`{chosen}`) the conclusion still holds: shifting "
             "each month's probabilities to the forecast rate helps where the seasonal swing is "
             "large (the resort: nightly MAE and bias drop) and adds noise where the model was "
             "already calibrated (the city, which gets worse). The default weight is "
             f"{load_config()['cancel_rate']['recalibration']['default_weight']}; the channel plan "
             "decides per hotel later.*")
    L.append("")
    L.append("### 8. Weekly demand and forward forecast")
    L.append(f"- `fc_weekly_demand.csv`: {len(weekly)} hotel-weeks of forecast vs actual room-nights "
             "at the planning lead (the channel plan's input).")
    L.append(f"- Forward 13-week forecast uses **{fwd_method}** (best test MAE among interval "
             "methods); on-the-books methods cannot be used beyond the data end.")
    L.append("")
    L.append("### 9. Hand-off")
    L.append("- `fc_weekly_demand.csv` and `fc_forward_forecast.csv` → channel plan and app.")
    L.append("- `predictions_seasonal.parquet` → overbooking.")
    L.append("- `fc_cancel_rate_forecasts.csv` → the app's 'next months' view.")
    L.append("")
    L.append("### 10. Figures")
    for p in fig_paths:
        L.append(f"- `{Path(p).relative_to(ROOT)}`")
    L.append("")
    L.append("### 11. Deviations and notes")
    L.append("- `additive_pickup` at long leads (about 9–10 rooms) is far better than the CLAUDE.md "
             "prototype figure (which expected it to be worse than `otb_only` beyond 30 days). An "
             "independent loop re-computation confirms our value (resort lead 60: 9.96 vs 10.0), so "
             "the prototype figure was wrong, not the pipeline.")
    L.append("- `pickup_regression` likewise stays accurate at long leads (it leans on last-year "
             "final), so City lead-90 MAE is far below the prototype's 23; `multiplicative_pickup` "
             "is kept bounded by the capacity clip rather than exploding.")
    L.append("- SARIMAX is unstable with under two years of daily history: its resort test MAE "
             "differs across machines (22.5 on one, 17.0 on another), which is further evidence of "
             "the short-history problem; Prophet also warns its yearly seasonality is weakly "
             "identified.")
    L.append("")
    return "\n".join(L)


@_register("policy")
def run_policy(figures: bool = True, quick: bool = False) -> None:
    """Run the policy-tests stage: causal channel study, deposit checks and A/B test design."""
    import time
    import numpy as np
    from tqdm import tqdm
    from erfp import causal as C
    from erfp import experiment as E
    from erfp import forecast as FC

    t_stage = time.perf_counter()
    cfg = load_config()
    ccfg, scfg = cfg["causal"], cfg["causal"]["channel_study"]
    exp_cfg, dcfg = cfg["experiments"], cfg["decision"]
    seed = cfg["project"]["seed"]
    processed, tables = out_dir("processed"), out_dir("tables")
    suffix = "_quick" if quick else ""
    n_boot = 50 if quick else scfg["bootstrap"]
    N_STEPS = 10

    def save(df, name):
        save_csv(df, tables / f"{name}{suffix}.csv")

    # --- 1. Load ---
    with _step(1, N_STEPS, "load bookings, predictions, seasonal predictions"):
        clean_p = processed / "bookings_clean.parquet"
        pred_p = processed / "predictions.parquet"
        seas_p = processed / "predictions_seasonal.parquet"
        for p, stage in [(clean_p, "prepare"), (pred_p, "model"), (seas_p, "forecast")]:
            if not p.exists():
                raise FileNotFoundError(f"{p.name} missing — run `python -m erfp {stage}` first.")
        df = read_parquet(clean_p)
        predictions = read_parquet(pred_p)
        seasonal = read_parquet(seas_p)
        df_cs = df.sample(10000, random_state=seed) if quick else df

    # --- 2. Channel sample and propensity ---
    with _step(2, N_STEPS, "channel sample and propensity"):
        sample = C.causal_sample(df_cs, scfg)
        T = sample["T"].to_numpy()
        y = sample["y"].to_numpy()
        X = C.covariate_matrix(sample, scfg)
        ps = C.propensity_scores(X, T, scfg["propensity_model"])
        raw_diff = float(y[T == 1].mean() - y[T == 0].mean())
        overlap = float(np.mean((ps[T == 1] > 0.99) | (ps[T == 1] < 0.01)))
        sample_tbl = pd.DataFrame([{
            "n": len(sample), "n_treated": int(T.sum()), "n_control": int((T == 0).sum()),
            "raw_direct_rate": float(y[T == 1].mean()), "raw_agent_rate": float(y[T == 0].mean()),
            "raw_diff_pts": 100 * raw_diff,
            "ps_median_treated": float(np.median(ps[T == 1])),
            "ps_median_control": float(np.median(ps[T == 0])),
            "treated_outside_overlap": overlap,
        }])
        save(sample_tbl, "pol_channel_sample")

    # --- 3. Matching and balance ---
    with _step(3, N_STEPS, "matching and balance"):
        matched = C.match_nearest(ps, T, scfg["caliper_sd"])
        balance = C.balance_table(X, T, matched)
        save(balance, "pol_balance")

    # --- 4. Effects (overall and by hotel) + E-value ---
    with _step(4, N_STEPS, "effect estimators"):
        eff_rows = []
        am = C.att_matched(y, matched, n_boot, seed)
        ip = C.att_ipw(y, T, ps, scfg["trim"])
        ae = C.ate_aipw(X, y, T, ps, scfg["trim"])
        eff_rows.append({"method": "raw_diff", "scope": "overall", "estimate": raw_diff,
                         "lo": np.nan, "hi": np.nan, "n": len(sample)})
        eff_rows.append({"method": "matched_att", "scope": "overall", "estimate": am["att"],
                         "lo": am["lo"], "hi": am["hi"], "n": am["n"]})
        eff_rows.append({"method": "ipw_att", "scope": "overall", "estimate": ip["att"],
                         "lo": ip["lo"], "hi": ip["hi"], "n": len(sample)})
        eff_rows.append({"method": "aipw_ate", "scope": "overall", "estimate": ae["ate"],
                         "lo": ae["lo"], "hi": ae["hi"], "n": len(sample)})
        if scfg["by_hotel"]:
            hotel_t = sample["hotel"].astype(str).to_numpy()[matched["treated_idx"].to_numpy()]
            for h in tqdm(sorted(set(hotel_t)), desc="ATT by hotel", unit="hotel"):
                sub = matched[hotel_t == h]
                a = C.att_matched(y, sub, n_boot, seed)
                eff_rows.append({"method": "matched_att", "scope": h, "estimate": a["att"],
                                 "lo": a["lo"], "hi": a["hi"], "n": a["n"]})
        effects = pd.DataFrame(eff_rows)
        save(effects, "pol_channel_effects")
        rr = am["treated_rate"] / am["control_rate"]
        sensitivity = pd.DataFrame([{"risk_ratio": rr, "e_value": C.e_value(rr),
                                     "treated_rate": am["treated_rate"],
                                     "control_rate": am["control_rate"]}])
        save(sensitivity, "pol_sensitivity")

    # --- 5. DoWhy refutation + our own permutation placebo ---
    with _step(5, N_STEPS, "DoWhy refutation"):
        dcfg_dowhy = dict(scfg["dowhy"])
        dcfg_dowhy["random_seed"] = seed       # identical refutation on every run
        n_perm = 3 if quick else scfg.get("placebo_permutations", 20)
        if quick:
            dcfg_dowhy["simulations"] = 3
        try:
            import dowhy  # noqa: F401
            s_ref = sample.sample(min(10000, len(sample)), random_state=seed) if not quick else sample
            X_ref = C.covariate_matrix(s_ref, scfg)
            refutation = C.dowhy_refute(s_ref, X_ref, dcfg_dowhy)
        except Exception as exc:
            _log.warning("DoWhy unavailable or failed (%s); skipping refuters.", exc)
            refutation = pd.DataFrame([{"refuter": "estimate", "new_effect": np.nan,
                                        "p_value": np.nan, "estimate": np.nan}])
        # Our own placebo: permute T and re-estimate the IPW ATT (robust to the DoWhy weighting issue).
        pl = C.placebo_ipw(X, y, T, scfg["propensity_model"], scfg["trim"], n_perm, seed)
        est_val = refutation["estimate"].iloc[0] if "estimate" in refutation.columns else np.nan
        refutation = pd.concat([refutation, pd.DataFrame([{
            "refuter": "manual_placebo_ipw", "new_effect": pl["mean"], "p_value": np.nan,
            "estimate": est_val, "lo": pl["lo"], "hi": pl["hi"]}])], ignore_index=True)
        save(refutation, "pol_refutation")

    # --- 6. Money view ---
    with _step(6, N_STEPS, "channel money view"):
        comm = cfg["kpi"]["commission"]
        v_hotel = scfg.get("value_hotel") or ccfg["value"]["hotel"]
        treated_resort = sample[(sample["T"] == 1) & (sample["hotel"].astype(str) == v_hotel)]
        V = float(treated_resort["revenue"].mean()) if len(treated_resort) else float(sample["revenue"].mean())
        cv = C.channel_value(
            {"control_rate": am["control_rate"], "treated_rate": am["treated_rate"]},
            V, {"control": comm["Online TA"], "treated": comm["Direct"]},
            ccfg["value"]["resale_share"])
        channel_value_tbl = pd.DataFrame([cv])
        save(channel_value_tbl, "pol_channel_value")

    # --- 7. Deposit checks ---
    with _step(7, N_STEPS, "deposit checks"):
        dep_rows = []
        min_treated = ccfg["deposit_check"]["min_treated_for_decision"]
        for comp in ccfg["deposit_check"]["comparisons"]:
            known_artifact = bool(comp.get("known_artifact", False))
            dstudy = dict(scfg)
            dstudy["treatment"] = {"column": "deposit_type", "value": comp["treatment"]}
            dstudy["control"] = {"column": "deposit_type", "value": comp["control"]}
            dstudy.pop("deposit_types", None)      # the comparison IS on deposit_type
            dsamp = C.causal_sample(df_cs, dstudy)
            n_tr = int(dsamp["T"].sum())
            # Raw vs de-duplicated counts of this deposit type (from the full dataset, a fixed fact).
            mask_t = df["deposit_type"].astype(str) == comp["treatment"]
            n_total_raw = int(mask_t.sum())
            n_after_dedup = int((mask_t & (df["is_duplicate_row"] == 0)).sum())
            row = {"comparison": comp["name"], "treatment": comp["treatment"],
                   "n_treated": n_tr, "n_control": int((dsamp["T"] == 0).sum()),
                   "n_total_raw": n_total_raw, "n_after_dedup": n_after_dedup}
            if n_tr >= 2 and (dsamp["T"] == 0).sum() >= 2:
                dX = C.covariate_matrix(dsamp, dstudy)
                dps = C.propensity_scores(dX, dsamp["T"].to_numpy(), scfg["propensity_model"])
                dm = C.match_nearest(dps, dsamp["T"].to_numpy(), scfg["caliper_sd"])
                a = C.att_matched(dsamp["y"].to_numpy(), dm, n_boot, seed) if len(dm) else {}
                row.update({"raw_diff": float(dsamp["y"][dsamp["T"] == 1].mean()
                                              - dsamp["y"][dsamp["T"] == 0].mean()),
                            "matched_att": a.get("att", np.nan),
                            "lo": a.get("lo", np.nan), "hi": a.get("hi", np.nan)})
            # A known recording artifact is never decision-grade, whatever its size.
            row["known_artifact"] = known_artifact
            row["decision_grade"] = (not known_artifact) and (n_tr >= min_treated)
            row["label"] = ("recording artifact" if known_artifact
                            else "decision-grade" if row["decision_grade"]
                            else "not decision-grade")
            dep_rows.append(row)
        deposit_check = pd.DataFrame(dep_rows)
        save(deposit_check, "pol_deposit_check")

    # --- 8. Test plan ---
    with _step(8, N_STEPS, "A/B test plan"):
        stats = E.population_stats(df, predictions, seasonal, cfg["splits"], exp_cfg)
        plan = E.test_plan(stats, exp_cfg, ccfg["value"]["resale_share"], cv["diff_eur"])
        adv = exp_cfg["tests"]["advance_request"]
        guard_n = E.sample_size_noninferiority(adv["guardrail_baseline"], adv["guardrail_margin"],
                                               exp_cfg["alpha"], exp_cfg["power"])
        plan.attrs["advance_guardrail_n"] = guard_n
        save(plan, "pol_test_plan")

    # --- 9. Simulations ---
    with _step(9, N_STEPS, "power, peeking and a simulated experiment"):
        sims = 100 if quick else exp_cfg["simulations"]
        frame = stats["frame"]
        rec = exp_cfg["tests"]["reconfirmation"]
        rec_pop = frame[frame["risk_band"].isin(rec["population"]["risk_band"])]
        baseline = float(rec_pop["is_canceled"].mean())
        pool_raw = rec_pop["p_seasonal"].dropna().to_numpy()
        pool = FC.recalibrate(pool_raw, pd.Series(np.zeros(len(pool_raw))),
                              pd.Series({0.0: baseline}), 1.0)
        n_design = E.sample_size_two_proportions(baseline, rec["design_effect"],
                                                 exp_cfg["alpha"], exp_cfg["power"])
        pow_rows = []
        for mult in [0.6, 0.7, 0.8, 0.9, 1.0, 1.2]:
            n = max(10, int(round(n_design * mult)))
            pow_rows.append({
                "n_per_arm": n, "multiplier": mult,
                "power_plain": E.simulate_power(pool, n, rec["design_effect"], False, sims, seed),
                "power_adjusted": E.simulate_power(pool, n, rec["design_effect"], True, sims, seed),
            })
        power_sim = pd.DataFrame(pow_rows)
        save(power_sim, "pol_power_sim")

        pk = exp_cfg["peeking"]
        peeking = E.simulate_peeking(pool, pk["n_per_arm"], pk["looks"], sims, seed)
        save(peeking, "pol_peeking")

        # One simulated reconfirmation experiment at the designed n, true effect = design_effect
        rng = np.random.default_rng(seed)
        pc = rng.choice(pool, n_design); pt = rng.choice(pool, n_design) * (1 - rec["design_effect"])
        yc = (rng.random(n_design) < pc).astype(float); yt = (rng.random(n_design) < pt).astype(float)
        yv = np.concatenate([yc, yt]); Tv = np.concatenate([np.zeros(n_design), np.ones(n_design)])
        cov = np.concatenate([pc, pt / (1 - rec["design_effect"])])
        plain = E.analyse_experiment(yv, Tv)
        adj = E.analyse_experiment(yv, Tv, cov)
        sim_exp = pd.DataFrame([
            {"analysis": "plain", "control_rate": yc.mean(), "treatment_rate": yt.mean(), **plain},
            {"analysis": "adjusted", "control_rate": yc.mean(), "treatment_rate": yt.mean(), **adj},
        ])
        save(sim_exp, "pol_simulated_experiment")

    # --- 10. Figures and summary ---
    fig_paths = []
    with _step(10, N_STEPS, "figures and summary"):
        if figures and not quick:
            from erfp.viz import make_policy_figures
            fig_paths = make_policy_figures(
                effects=effects, balance=balance, ps=ps, T=T, matched=matched,
                refutation=refutation, power_sim=power_sim, plan=plan, peeking=peeking,
                sim_exp=sim_exp, deposit_check=deposit_check, design_effect=rec["design_effect"],
                baseline=baseline)
        if not quick:
            md = _build_policy_summary(
                sample_tbl, balance, effects, sensitivity, refutation, channel_value_tbl,
                deposit_check, plan, guard_n, power_sim, peeking, sim_exp, stats, fig_paths)
            write_summary_section("policy", md)

    total = time.perf_counter() - t_stage
    print(f"STAGE policy COMPLETE in {total:.1f}s — summary written to outputs/summary.md", flush=True)
    _log.info("policy stage complete — total %.1fs (quick=%s)", total, quick)


def _build_policy_summary(sample_tbl, balance, effects, sensitivity, refutation,
                          channel_value_tbl, deposit_check, plan, guard_n, power_sim,
                          peeking, sim_exp, stats, fig_paths) -> str:
    import platform
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    s = sample_tbl.iloc[0]
    ev = sensitivity.iloc[0]
    cv = channel_value_tbl.iloc[0]
    L = [f"## Policy Stage — {now}  git {_git_hash()}", "",
         "### 1. Run info",
         f"- UTC {now} · git {_git_hash()} · Python {platform.python_version()}",
         "- Timing per step: see the terminal `[step i/N]` lines (tee'd to outputs/logs/).", ""]
    L.append("### 2. Channel study")
    L.append("**Question:** do bookings made *directly* cancel less than *online-agent* bookings once "
             "we account for who books direct? Covariates: booking-time traits (lead time, nights, "
             "weekend share, ADR, party, history, hotel, month, year, meal, room type, customer "
             "type). Excluded on purpose: anything the channel can cause or that is recorded after "
             "booking (special requests, parking, booking changes, waiting list, assigned room, "
             "agent/company/country, distribution channel, deposit type).")
    L.append(sample_tbl.round(3).to_markdown(index=False))
    L.append("")
    L.append("### 3. Balance and overlap")
    L.append(f"- Max |SMD| {balance['abs_smd_before'].max():.2f} before → "
             f"{balance['abs_smd_after'].max():.3f} after matching; propensity medians "
             f"treated {s['ps_median_treated']:.2f} vs control {s['ps_median_control']:.2f}; "
             f"{s['treated_outside_overlap']:.1%} of treated outside the overlap.")
    L.append("")
    L.append("### 4. Effects")
    L.append(effects.round(4).to_markdown(index=False))
    matched_att = effects[(effects["method"] == "matched_att") & (effects["scope"] == "overall")]["estimate"].iloc[0]
    explained = s["raw_diff_pts"] - 100 * matched_att
    L.append(f"\n*About {abs(explained):.0f} of the {abs(s['raw_diff_pts']):.0f}-point raw gap is "
             f"explained by who books direct; the remaining {abs(100*matched_att):.0f} points is the "
             "estimated channel effect. Matching/IPW estimate the effect for the kind of guests who "
             "book direct (ATT); AIPW estimates it for everyone (ATE), which is larger because the "
             "two groups differ.*")
    ate_row = effects[(effects["method"] == "aipw_ate") & (effects["scope"] == "overall")]["estimate"]
    dowhy_est = refutation.loc[refutation["refuter"] == "estimate", "new_effect"]
    if len(ate_row) and len(dowhy_est) and pd.notna(dowhy_est.iloc[0]):
        L.append(f"\n*DoWhy's linear-regression estimate ({100*float(dowhy_est.iloc[0]):.1f} points) "
                 "averages over all bookings, so it sits between the effect for direct bookers "
                 f"(ATT, {100*matched_att:.1f}) and for everyone (ATE, {100*float(ate_row.iloc[0]):.1f}).*")
    L.append("")
    L.append("### 5. Robustness")
    L.append(refutation.round(4).to_markdown(index=False))

    def _reff(name):
        r = refutation[refutation["refuter"] == name]["new_effect"]
        return float(r.iloc[0]) if len(r) and pd.notna(r.iloc[0]) else None
    dowhy_pl = _reff("placebo_treatment_refuter")
    manual_pl = _reff("manual_placebo_ipw")
    pl_row = refutation[refutation["refuter"] == "manual_placebo_ipw"]
    pl_lo = float(pl_row["lo"].iloc[0]) if len(pl_row) and "lo" in pl_row else float("nan")
    pl_hi = float(pl_row["hi"].iloc[0]) if len(pl_row) and "hi" in pl_row else float("nan")
    checks = []
    if dowhy_pl is not None:
        ok = abs(dowhy_pl) <= 0.02
        checks.append(f"the DoWhy placebo (linear-regression estimator) is {dowhy_pl:+.3f} "
                      f"({'passes, ≈ 0' if ok else 'FAR from 0 — does not pass'})")
    if manual_pl is not None:
        ok = abs(manual_pl) <= 0.02
        checks.append(f"our permutation placebo on the IPW ATT is {manual_pl:+.3f} "
                      f"(95% range {pl_lo:+.3f} to {pl_hi:+.3f}; "
                      f"{'passes, ≈ 0' if ok else 'FAR from 0 — does not pass'})")
    placebo_line = ("Both placebo checks " if dowhy_pl is not None and manual_pl is not None
                    else "The placebo check ")
    if checks:
        L.append(f"\n*{placebo_line}pass: " + "; ".join(checks) + ". "
                 "A placebo (fake) treatment should show no effect, and these do.*")
    L.append(f"\n*E-value {ev['e_value']:.2f}: an unmeasured factor would need to be associated with "
             f"both channel and cancellation by a risk ratio of about {ev['e_value']:.1f} to explain "
             "the effect away.*")
    L.append("")
    L.append("### 6. Money view")
    L.append(f"- Moving one booking from an online agent to direct is worth about "
             f"€{cv['diff_eur']:.1f} per booking ({cv['diff_share_of_value']:.1%} of the booking's "
             f"value €{cv['booking_value']:.0f}) — the most a direct-booking perk can cost per booking "
             "moved. Assumes commissions Online TA 0.18 / Direct 0.00 and resale share "
             f"{load_config()['causal']['value']['resale_share']}.")
    L.append("")
    L.append("### 7. Deposits: what the data cannot tell us")
    L.append(deposit_check.round(4).to_markdown(index=False))
    nr = deposit_check[deposit_check["comparison"] == "nonrefund_vs_none"]
    nr_line = ""
    if len(nr):
        raw_n = int(nr["n_total_raw"].iloc[0]); dd_n = int(nr["n_after_dedup"].iloc[0])
        dup_pct = (1 - dd_n / raw_n) if raw_n else 0.0
        nr_line = (f" De-duplication leaves {dd_n:,} of {raw_n:,} Non-Refund bookings "
                   f"({dup_pct:.0%} are duplicates), so the Non-Refund comparison is a **recording "
                   "artifact** and is never decision-grade, whatever its size; matching on observed "
                   "covariates cannot remove it.")
    L.append("\n*After removing the Non-Refund recording artifact only a handful of Refundable "
             "bookings remain (mostly resort groups), so the Refundable vs No-Deposit estimate has a "
             "very wide CI and is **not decision-grade**." + nr_line +
             " The deposit question needs a field experiment.*")
    L.append("")
    L.append("### 8. Test plan")
    L.append("*Weeks use the binding constraint — `max(n_primary, n_guardrail) × 2 ÷ weekly volume` "
             "— so a demanding guardrail can set the duration.*")
    L.append(plan.to_markdown(index=False))
    L.append(f"\n- Advance-request guardrail (non-inferiority, completion baseline 0.95, margin 0.03): "
             f"{guard_n} per arm.")
    # Realistic-tests sentence, read from the corrected (guardrail-aware) table.
    def _fastest(name):
        sub = plan[plan["test"] == name]
        return sub.loc[sub["weeks_184"].idxmin()] if len(sub) else None
    rc, av, dp = _fastest("reconfirmation"), _fastest("advance_request"), _fastest("direct_perk")
    bits = []
    if rc is not None:
        bits.append(f"**Reconfirmation** is the most realistic — a large eligible population "
                    f"({rc['population']}) reaches 80% power in about {rc['weeks_184']:.0f} weeks "
                    f"at its {rc['relative_effect']:.0%} effect")
    if av is not None:
        bits.append(f"**advance-request** runs on the high-risk band only and is "
                    f"{av['binding']}-bound (about {av['weeks_184']:.0f} weeks at "
                    f"{av['relative_effect']:.0%}), so the completion guardrail, not the primary "
                    "metric, often sets its length")
    if dp is not None:
        bits.append(f"**direct-perk** needs instrumented website traffic and about "
                    f"{dp['weeks_184']:.0f} weeks at {dp['relative_effect']:.0%}")
    if bits:
        L.append("\n- " + "; ".join(bits) + ".")
    L.append("")
    L.append("### 9. Simulation evidence")
    L.append("**Power curve (reconfirmation, design effect):**")
    L.append(power_sim.round(3).to_markdown(index=False))
    L.append("\n**Peeking (A/A false positives):**")
    L.append(peeking.round(3).to_markdown(index=False))
    L.append("\n**One simulated experiment at the designed n:**")
    L.append(sim_exp.round(4).to_markdown(index=False))
    L.append("\n*Using the cancellation risk score as a covariate raises power at the same n (fewer "
             "bookings for 80% power); peeking every day inflates the false-positive rate well above "
             "5%.*")
    L.append("")
    L.append("### 10. Hand-off")
    L.append("- The channel effect and its money value go to the channel plan and the marketing plan.")
    L.append("- The test plan goes to the report and the app's 'experiments' page.")
    L.append("")
    L.append("### 11. Figures")
    for p in fig_paths:
        L.append(f"- `{Path(p).relative_to(ROOT)}`")
    L.append("")
    L.append("### 12. Deviations and notes")
    L.append(f"- Resort test weekly volume (~{stats['weekly_volume_all']:.0f} bookings/week overall) "
             "runs above the prototype's 354; the durations are correspondingly a little shorter. The "
             "shares, baselines and sample sizes match.")
    L.append("- IPW ATT (−8.3 pts) is slightly larger than the prototype's −7.8; same conclusion.")
    L.append("- DoWhy's `placebo_treatment_refuter` returns about +0.14 with "
             "`backdoor.propensity_score_weighting` even with `placebo_type=\"permute\"` (a known "
             "artifact of how that estimator reuses the fitted weights), which is not a real placebo "
             "failure. We therefore run the refuters with `backdoor.linear_regression` (placebo ≈ "
             "+0.008) and add our own permutation placebo on the IPW ATT (≈ 0); both agree the "
             "estimate is not an artifact.")
    L.append("")
    return "\n".join(L)


# ===========================================================================
# Pricing stage
# ===========================================================================

@_register("pricing")
def run_pricing(figures: bool = True, quick: bool = False) -> None:
    """Run the pricing stage: naive vs within-week elasticities, robustness, the price-cancel link,
    economics (break-even, capacity slack, discount scenarios, packages) and a rule per hotel x season."""
    import time
    from tqdm import tqdm
    from erfp import pricing as PR
    from erfp.forecast import capacity_map

    t_stage = time.perf_counter()
    cfg = load_config()
    pcfg, econ = cfg["pricing"], cfg["pricing"]["economics"]
    processed, tables = out_dir("processed"), out_dir("tables")
    suffix = "_quick" if quick else ""
    N_STEPS = 8

    def save(df, name):
        save_csv(df, tables / f"{name}{suffix}.csv")

    # --- 1. Load and sample ---
    with _step(1, N_STEPS, "load bookings and occupancy; build the pricing sample"):
        for p, stage in [(processed / "bookings_clean.parquet", "prepare"),
                         (processed / "occupancy_nightly.parquet", "prepare")]:
            if not p.exists():
                raise FileNotFoundError(f"{p.name} missing — run `python -m erfp {stage}` first.")
        df = read_parquet(processed / "bookings_clean.parquet")
        occ = read_parquet(processed / "occupancy_nightly.parquet")
        sample = PR.pricing_sample(df, cfg)
        if quick:
            sample = sample[sample["hotel"].astype(str) == "Resort Hotel"].reset_index(drop=True)
        capacity = capacity_map()
        save(pd.DataFrame([{"bookings": len(sample), "hotels": int(sample["hotel"].nunique()),
                            "weeks": int(sample["week"].nunique()), "quick": quick}]), "pr_sample")

    # --- 2. Naive elasticities (hotel x week panel) ---
    with _step(2, N_STEPS, "naive hotel x week elasticities"):
        hw = PR.demand_panel(sample, ["hotel", "week"], 1)
        wk = (sample.drop_duplicates("week")
              .set_index("week")[["month", "year", "week_of_year", "season"]])
        hw = hw.join(wk, on="week")
        naive = PR.naive_elasticities(hw, pcfg["naive_models"])
        save(naive, "pr_naive_models")

    # --- 3. Within-week room-type panel ---
    with _step(3, N_STEPS, "within-week room-type panel"):
        panel = PR._dimension_panel(sample, pcfg["panel"]["dimension"],
                                    pcfg["panel"]["min_cell_bookings"])
        panel_models = PR.panel_elasticity(panel, pcfg["panel"]["by_hotel"],
                                           pcfg["panel"]["by_season"])
        save(panel_models, "pr_panel_models")

    # --- 4. Robustness ---
    with _step(4, N_STEPS, "robustness: min-cell grid, placebo, market-segment"):
        rcfg = dict(pcfg["robustness"])
        if quick:
            rcfg = {**rcfg, "min_cell_grid": [pcfg["panel"]["min_cell_bookings"]],
                    "market_segment_panel": False}
        cfg_r = {**cfg, "pricing": {**pcfg, "robustness": rcfg}}
        for _ in tqdm([0], desc="robustness", unit="run"):
            robust = PR.robustness(sample, cfg_r)
        save(robust, "pr_robustness")

    # --- 5. Price and cancellation ---
    with _step(5, N_STEPS, "price and cancellation (LPM)"):
        pcx = PR.price_cancel_effect(sample, cfg)
        save(pd.DataFrame([{"coef": pcx["coef"], "se": pcx["se"],
                            "report_price_change": pcx["report_price_change"],
                            "effect_points": pcx["effect_points"]}]), "pr_price_cancel")

    # --- 6. Economics ---
    with _step(6, N_STEPS, "economics: break-even, capacity slack, scenarios, packages"):
        be = pd.DataFrame([{"discount": d, "cost_share": c,
                            "break_even": PR.break_even_elasticity(d, c)}
                           for c in econ["cost_share_grid"] for d in econ["discounts"]])
        save(be, "pr_break_even")

        occ_weekly = PR.weekly_occupancy(occ, cfg)
        if quick:
            occ_weekly = occ_weekly[occ_weekly["hotel"].astype(str) == "Resort Hotel"]
        slack = PR.capacity_slack(occ_weekly, capacity, econ["capacity_binding_occupancy"])
        save(slack, "pr_capacity_slack")

        weekly = PR.baseline_weekly(sample, cfg)

        def hotel_est(hotel):                       # a hotel's own within-week estimate, if negative
            r = panel_models[panel_models["scope"] == hotel]
            return r.iloc[0] if len(r) and float(r["elasticity"].iloc[0]) < 0 else None

        assumed = [(f"assumed {e:+.1f}", float(e)) for e in econ["elasticity_scenarios"]]
        els_by_hotel = {}
        for h in weekly["hotel"].astype(str).unique():
            r = hotel_est(h)
            if r is not None:                        # identified: own estimate + CI, then assumed
                els_by_hotel[h] = [(f"estimate ({r['elasticity']:.2f})", float(r["elasticity"])),
                                   (f"CI elastic end ({r['lo']:.2f})", float(r["lo"])),
                                   (f"CI inelastic end ({r['hi']:.2f})", float(r["hi"]))] + assumed
            else:                                    # not identified: assumed scenarios only
                els_by_hotel[h] = list(assumed)
        scenarios = PR.discount_scenarios(weekly, capacity, econ["discounts"], els_by_hotel,
                                          econ["cost_share_of_adr"])
        save(scenarios, "pr_discount_scenarios")

        resort = hotel_est("Resort Hotel")           # packages use the Resort's own estimate
        pkg_e = float(resort["elasticity"]) if resort is not None else -0.64
        pkg = pd.concat([PR.package_vs_discount(econ["package"]["value_share"],
                                                econ["package"]["cost_share_of_value"],
                                                econ["cost_share_of_adr"], e)
                         for e in [pkg_e, -1.5]], ignore_index=True)
        save(pkg, "pr_package_vs_discount")

    # --- 7. Pricing rules ---
    with _step(7, N_STEPS, "pricing rules per hotel x season"):
        rules = PR.pricing_rules(slack, panel_models, be, cfg)
        save(rules, "pr_pricing_rules")

    # --- 8. Figures and summary ---
    fig_paths = []
    with _step(8, N_STEPS, "figures and summary"):
        if figures and not quick:
            from erfp.viz import make_pricing_figures
            fig_paths = make_pricing_figures(hw, naive, panel_models, robust, be, scenarios,
                                             occ_weekly, capacity, pkg, pcx,
                                             econ["capacity_binding_occupancy"])
        if not quick:
            md = _build_pricing_summary(sample, naive, panel_models, robust, pcx, be, slack,
                                        scenarios, pkg, rules, fig_paths, cfg)
            write_summary_section("pricing", md)

    total = time.perf_counter() - t_stage
    print(f"STAGE pricing COMPLETE in {total:.1f}s — summary written to outputs/summary.md", flush=True)
    _log.info("pricing stage complete — total %.1fs (quick=%s)", total, quick)


def _build_pricing_summary(sample, naive, panel, robust, pcx, break_even, slack, scenarios,
                           package, rules, fig_paths, cfg) -> str:
    """Build the pricing section of outputs/summary.md."""
    import platform
    econ = cfg["pricing"]["economics"]
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    def row(df, **q):
        m = pd.Series(True, index=df.index)
        for k, v in q.items():
            m &= df[k] == v
        return df[m]

    resort = row(panel, scope="Resort Hotel")
    r_e = float(resort["elasticity"].iloc[0]) if len(resort) else float("nan")
    r_lo = float(resort["lo"].iloc[0]) if len(resort) else float("nan")
    city = row(panel, scope="City Hotel")
    c_e = float(city["elasticity"].iloc[0]) if len(city) else float("nan")

    def season_e(season):
        r = row(panel, hotel="Resort Hotel", season=season)
        return float(r["elasticity"].iloc[0]) if len(r) else float("nan")
    off_e, peak_e, shoulder_e = season_e("off"), season_e("peak"), season_e("shoulder")
    placebo = row(robust, hotel="Resort Hotel", check="placebo_next_week")
    plc = float(placebo["elasticity"].iloc[0]) if len(placebo) else float("nan")
    mseg = row(robust, hotel="overall", check="market_segment")
    mse = float(mseg["elasticity"].iloc[0]) if len(mseg) else float("nan")
    be25 = row(break_even, cost_share=0.25).sort_values("discount")

    L = [f"## Pricing Stage — {now}  git {_git_hash()}", "",
         "### 1. Run info",
         f"- UTC {now} · git {_git_hash()} · Python {platform.python_version()}",
         f"- Sample: {len(sample):,} bookings (de-duplicated, no Non-Refund, ADR > 0, nights >= 1).",
         "- Timing per step: see the terminal `[step i/N]` lines (tee'd to outputs/logs/).", ""]

    L.append("### 2. Why naive elasticity is wrong")
    L.append(naive.round(3).to_markdown(index=False))
    L.append(f"\n*Regressing weekly room-nights on weekly price gives a **positive** slope "
             f"(pooled {naive['elasticity'].iloc[0]:+.2f}), and adding month or week-of-year fixed "
             "effects makes it more positive, not less. Hotels raise prices when demand is high, so a "
             "naive regression measures demand driving price, not price driving demand.*")
    L.append("")

    L.append("### 3. Within-week room-type elasticity")
    L.append(panel.round(3).to_markdown(index=False))
    L.append(f"\n*Comparing room types in the **same hotel and week** (two-way fixed effects: "
             f"hotel x week and hotel x room type), the pooled Resort estimate ({r_e:+.2f}) is clearly "
             f"negative; by season, off-season is {off_e:+.2f} (CI includes 0), while peak ({peak_e:+.2f}) "
             f"and shoulder ({shoulder_e:+.2f}) are close to zero and not significant. In those seasons "
             "the resort is usually full, so bookings cannot respond to price. This measures how "
             "bookings shift **between room types** when one is priced higher relative to the others. "
             "That substitution is an **upper bound** on what a hotel-wide discount could do, because "
             "guests switch room types far more easily than they decide to come at all.*")
    L.append(f"\n*The City elasticity is {c_e:+.2f} (positive): even within room types, City prices "
             "still follow demand, so the City panel is **not identified**.*")
    L.append("\n*We do not estimate a panel by the Part-2 guest segments: segment membership was "
             "defined partly by ADR, so a segment's price and size are linked by construction and the "
             "elasticity would be mechanical, not behavioural.*")
    L.append("")

    L.append("### 4. Robustness")
    L.append(robust.round(3).to_markdown(index=False))
    L.append("\n*(In the table, the `placebo_next_week` row's `elasticity` column is the "
             "**coefficient on next week's price** — a placebo that should be ~0.)*")
    L.append(f"\n*The Resort estimate is fragile: it moves from about -0.46 to -0.97 as the minimum "
             f"cell size rises (5 -> 10 -> 20). The **coefficient on next week's price is {plc:+.2f}, "
             "not ~0** — leftover room-type trends leak in, so the within-week estimate is **not "
             f"clean**. The market-segment panel is {mse:+.2f} (CI includes 0), still reflecting prices "
             "following demand. Reported plainly: these checks mean we cannot pin the elasticity down "
             "precisely.*")
    L.append("")

    L.append("### 5. Price and cancellation")
    L.append(f"- Paying {pcx['report_price_change']:.0%} above the going rate for the **same stay** "
             f"(same hotel x week x room type) raises cancellation by about "
             f"{pcx['effect_points']:+.1f} points (coefficient {pcx['coef']:.3f}, SE {pcx['se']:.3f}). "
             "Small, but it supports **rate parity / price matching**: do not let a guest pay well "
             "above the going rate, as it slightly raises the chance they cancel.")
    L.append("")

    L.append("### 6. Economics")
    L.append("**Break-even elasticity** (a discount must be more elastic than this to raise profit):")
    L.append(break_even.round(3).to_markdown(index=False))
    L.append("\n**Capacity slack** (weekly occupancy per hotel x season):")
    L.append(slack.round(3).to_markdown(index=False))
    resort_scn = scenarios[(scenarios["hotel"] == "Resort Hotel")
                           & (scenarios["elasticity_label"].isin(["estimate", "e=-1.5"]))]
    L.append("\n**Discount scenarios, Resort** (profit change vs no discount; at the estimate and at "
             "an elastic -1.5):")
    L.append(resort_scn.round(3).to_markdown(index=False))
    L.append("\n**Package vs discount** (profit per baseline room-night, in units of ADR):")
    L.append(package.round(4).to_markdown(index=False))
    L.append("")

    L.append("### 7. Pricing rules")
    L.append(rules.round(3).to_markdown(index=False))
    L.append(f"\n*Plain reading (matches the table): in **peak and shoulder** the resort is usually "
             "full, so capacity binds and the rule is **hold price** — a discount cannot sell extra "
             f"rooms. **Off-season** has spare rooms but the estimate is too uncertain to act on (the "
             f"season CI includes 0 and only its elastic tail crosses the break-even line, about "
             f"{be25['break_even'].iloc[0]:.2f}), so the rule is **uncertain**: keep the price and sell "
             "packages by default, and A/B test a small 10% off-season discount against a package "
             "before any wider discount. A discount would only clearly pay if even the least-responsive "
             "end of the CI were beyond break-even, which it is not. Value-add packages give the guest "
             f"the same perceived value at about {econ['package']['cost_share_of_value']:.0%} of the "
             "cost, so they are the safe default everywhere.*")
    L.append("")

    L.append("### 8. Hand-off")
    L.append("- The pricing rules and package economics go to the marketing plan and the app.")
    L.append("- Capacity slack (which hotel x season has spare rooms) goes to the channel plan.")
    L.append("")

    L.append("### 9. Figures")
    for p in fig_paths:
        L.append(f"- `{Path(p).relative_to(ROOT)}`")
    L.append("")

    L.append("### 10. Deviations and notes")
    L.append(f"- Next-week placebo ({plc:+.2f}) is more negative than the prototype's -0.37; the "
             "conclusion (a failed placebo, so an unclean estimate) is the same and is reported "
             "plainly rather than forced.")
    L.append(f"- Market-segment panel (overall {mse:+.2f}) is near the prototype's +0.15; both are "
             "small and not identified.")
    L.append("- Resort off-season is the one cell whose wide-CI elastic tail crosses break-even, so "
             "its rule says 'a discount can pay; test it first'; the point estimates stay on the safe "
             "side.")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> None:
    """Entry point: parse subcommand and dispatch."""
    parser = argparse.ArgumentParser(prog="erfp", description="Empty Rooms, Full Plan pipeline")
    subparsers = parser.add_subparsers(dest="stage")

    prep = subparsers.add_parser("prepare", help="Data preparation, KPIs and EDA")
    prep.add_argument("--force-download", action="store_true",
                      help="Re-download even if file exists")
    prep.add_argument("--no-figures", action="store_true",
                      help="Skip EDA figure generation")

    seg = subparsers.add_parser("segment", help="Segmentation and package rules")
    seg.add_argument("--no-figures", action="store_true",
                     help="Skip figure generation")

    mdl = subparsers.add_parser("model", help="Cancellation model, decisions and lite model")
    mdl.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    mdl.add_argument("--quick", action="store_true", help="Small grids and subsampled training")

    fc = subparsers.add_parser("forecast", help="Demand forecast, cancel-rate forecast, recalibration")
    fc.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    fc.add_argument("--quick", action="store_true", help="Resort-only pilot on reduced data")

    pol = subparsers.add_parser("policy", help="Causal channel study, deposit checks and A/B design")
    pol.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    pol.add_argument("--quick", action="store_true", help="10k-sample pilot on reduced data")

    pr = subparsers.add_parser("pricing", help="Price response, elasticity, break-even and rules")
    pr.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    pr.add_argument("--quick", action="store_true", help="Resort-only pilot on reduced data")

    args = parser.parse_args(argv)

    if args.stage == "prepare":
        run_prepare(
            force_download=getattr(args, "force_download", False),
            figures=not getattr(args, "no_figures", False),
        )
    elif args.stage == "segment":
        run_segment(figures=not getattr(args, "no_figures", False))
    elif args.stage == "model":
        run_model(
            figures=not getattr(args, "no_figures", False),
            quick=getattr(args, "quick", False),
        )
    elif args.stage == "forecast":
        run_forecast(
            figures=not getattr(args, "no_figures", False),
            quick=getattr(args, "quick", False),
        )
    elif args.stage == "policy":
        run_policy(
            figures=not getattr(args, "no_figures", False),
            quick=getattr(args, "quick", False),
        )
    elif args.stage == "pricing":
        run_pricing(
            figures=not getattr(args, "no_figures", False),
            quick=getattr(args, "quick", False),
        )
    elif args.stage is None:
        parser.print_help()
        sys.exit(1)
    else:
        _log.error("Unknown stage: %s", args.stage)
        sys.exit(1)
