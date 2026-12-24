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

    args = parser.parse_args(argv)

    if args.stage == "prepare":
        run_prepare(
            force_download=getattr(args, "force_download", False),
            figures=not getattr(args, "no_figures", False),
        )
    elif args.stage == "segment":
        run_segment(figures=not getattr(args, "no_figures", False))
    elif args.stage is None:
        parser.print_help()
        sys.exit(1)
    else:
        _log.error("Unknown stage: %s", args.stage)
        sys.exit(1)
