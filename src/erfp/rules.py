"""Basket building, association rule mining and package proposals."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from erfp.config import get_logger, load_config

_log = get_logger(__name__)

# Item group membership — built once at module import
ITEM_GROUPS: dict[str, str] = {
    "meal_BB": "meal",
    "meal_HB": "meal",
    "meal_FB": "meal",
    "meal_SC": "meal",
    "parking": "parking",
    "req_0": "requests",
    "req_1": "requests",
    "req_2plus": "requests",
    "short_stay": "stay_length",
    "medium_stay": "stay_length",
    "long_stay": "stay_length",
    "weekend_stay": "weekend",
    "solo": "party",
    "couple": "party",
    "family": "party",
    "group_adults": "party",
    "peak": "season",
    "shoulder": "season",
    "off": "season",
    "resort": "hotel",
    "city": "hotel",
    "room_A": "room",
    "room_D": "room",
    "room_E": "room",
    "room_other": "room",
}


# ---------------------------------------------------------------------------
# Basket building
# ---------------------------------------------------------------------------

def build_baskets(df: pd.DataFrame) -> pd.DataFrame:
    """Return boolean item matrix for stayed, non-day-use bookings."""
    cfg = load_config()
    # Non-cancelled, non-day-use
    stayed = df[(df["is_canceled"] == 0) & (df["total_nights"] > 0)].copy()
    _log.info("build_baskets: %d stayed non-day-use bookings", len(stayed))

    b = pd.DataFrame(index=stayed.index)
    b["booking_id"] = stayed["booking_id"].to_numpy()

    # meal
    meal_s = stayed["meal"].astype(str)
    b["meal_BB"] = (meal_s == "BB").to_numpy()
    b["meal_HB"] = (meal_s == "HB").to_numpy()
    b["meal_FB"] = (meal_s == "FB").to_numpy()
    b["meal_SC"] = (meal_s == "SC").to_numpy()

    # parking
    b["parking"] = (stayed["required_car_parking_spaces"] > 0).to_numpy()

    # requests
    req = stayed["total_of_special_requests"].to_numpy()
    b["req_0"] = req == 0
    b["req_1"] = req == 1
    b["req_2plus"] = req >= 2

    # stay length
    nights = stayed["total_nights"].to_numpy()
    b["short_stay"] = (nights >= 1) & (nights <= 2)
    b["medium_stay"] = (nights >= 3) & (nights <= 4)
    b["long_stay"] = nights >= 5

    # weekend
    b["weekend_stay"] = (stayed["stays_in_weekend_nights"] > 0).to_numpy()

    # party
    adults = stayed["adults"].to_numpy()
    children = stayed["children"].to_numpy()
    babies = stayed["babies"].to_numpy()
    has_child = (children > 0) | (babies > 0)
    b["solo"] = (adults == 1) & ~has_child
    b["couple"] = (adults == 2) & ~has_child
    b["family"] = has_child
    b["group_adults"] = (adults >= 3) & ~has_child

    # season
    season_s = stayed["season"].astype(str)
    b["peak"] = (season_s == "peak").to_numpy()
    b["shoulder"] = (season_s == "shoulder").to_numpy()
    b["off"] = (season_s == "off").to_numpy()

    # hotel
    hotel_s = stayed["hotel"].astype(str)
    b["resort"] = (hotel_s == "Resort Hotel").to_numpy()
    b["city"] = (hotel_s == "City Hotel").to_numpy()

    # room
    room_s = stayed["reserved_room_type"].astype(str)
    b["room_A"] = (room_s == "A").to_numpy()
    b["room_D"] = (room_s == "D").to_numpy()
    b["room_E"] = (room_s == "E").to_numpy()
    b["room_other"] = ~room_s.isin(["A", "D", "E"]).to_numpy()

    # Sanity: multi-item (mutually exclusive) groups must sum to exactly 1 per
    # row; single-item groups (parking, weekend) are present/absent so must sum
    # to 0 or 1. Any violation is a data bug and raises.
    for group_name, items in _group_items().items():
        present = [c for c in items if c in b.columns]
        row_sum = b[present].sum(axis=1)
        if len(present) == 1:
            n_bad = int((~row_sum.isin([0, 1])).sum())
            if n_bad > 0:
                raise ValueError(
                    f"Single-item group '{group_name}': {n_bad} rows with sum "
                    f"not in {{0, 1}}"
                )
        else:
            n_bad = int((row_sum != 1).sum())
            if n_bad > 0:
                raise ValueError(
                    f"Multi-item group '{group_name}': {n_bad} rows with sum != 1 "
                    f"(items must be mutually exclusive and exhaustive)"
                )

    return b.reset_index(drop=True)


def _group_items() -> dict[str, list[str]]:
    """Return group_name -> [items] from ITEM_GROUPS."""
    groups: dict[str, list[str]] = {}
    for item, grp in ITEM_GROUPS.items():
        groups.setdefault(grp, []).append(item)
    return groups


# ---------------------------------------------------------------------------
# Support sweep
# ---------------------------------------------------------------------------

def support_sweep(baskets: pd.DataFrame) -> pd.DataFrame:
    """Run Apriori and FP-Growth at each swept support; return comparison table."""
    cfg = load_config()
    rules_cfg = cfg["rules"]
    item_cols = [c for c in baskets.columns if c != "booking_id"]
    bm = baskets[item_cols].astype(bool)

    rows = []
    for sup in rules_cfg["min_support_sweep"]:
        t0 = time.perf_counter()
        fi_ap = apriori(bm, min_support=sup, use_colnames=True, verbose=0)
        t_ap = time.perf_counter() - t0

        t0 = time.perf_counter()
        fi_fp = fpgrowth(bm, min_support=sup, use_colnames=True, verbose=0)
        t_fp = time.perf_counter() - t0

        n_ap = len(fi_ap)
        n_fp = len(fi_fp)
        # Count general rules at this support
        if n_ap > 0:
            gen = association_rules(fi_ap, metric="confidence", min_threshold=0.0,
                                    num_itemsets=len(bm))
            n_rules = len(gen)
        else:
            n_rules = 0

        rows.append({
            "min_support": sup,
            "n_itemsets_apriori": n_ap,
            "n_itemsets_fpgrowth": n_fp,
            "n_rules": n_rules,
            "time_apriori_s": round(t_ap, 2),
            "time_fpgrowth_s": round(t_fp, 2),
            "apriori_eq_fpgrowth": n_ap == n_fp,
        })
        _log.info("support=%.2f  itemsets_ap=%d  itemsets_fp=%d  rules=%d", sup, n_ap, n_fp, n_rules)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Mine rules
# ---------------------------------------------------------------------------

def mine_rules(baskets: pd.DataFrame, min_support: float) -> pd.DataFrame:
    """Mine Apriori itemsets and generate association rules; drop same-group rules."""
    cfg = load_config()
    rules_cfg = cfg["rules"]
    max_ant_len = rules_cfg["max_antecedent_len"]

    item_cols = [c for c in baskets.columns if c != "booking_id"]
    bm = baskets[item_cols].astype(bool)

    fi = apriori(bm, min_support=min_support, use_colnames=True, verbose=0)
    # Filter itemsets by antecedent length (keep only sets up to max_ant_len+1 to form rules)
    fi = fi[fi["itemsets"].apply(lambda s: len(s) <= max_ant_len + 1)]

    if len(fi) == 0:
        _log.warning("No frequent itemsets found at support=%.2f", min_support)
        return pd.DataFrame()

    rules = association_rules(fi, metric="confidence", min_threshold=0.0,
                              num_itemsets=len(bm))

    # Filter antecedent length
    rules = rules[rules["antecedents"].apply(lambda s: len(s) <= max_ant_len)]

    # Add group columns
    rules["antecedent_groups"] = rules["antecedents"].apply(
        lambda s: frozenset(ITEM_GROUPS.get(i, "unknown") for i in s)
    )
    rules["consequent_group"] = rules["consequents"].apply(
        lambda s: ITEM_GROUPS.get(next(iter(s)), "unknown") if len(s) == 1
        else "multi"
    )

    # Drop rules where antecedent and consequent share a group
    def _shares_group(row) -> bool:
        return bool(row["antecedent_groups"] & {row["consequent_group"]})

    rules = rules[~rules.apply(_shares_group, axis=1)].copy()

    # Readable string columns
    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))

    keep_cols = ["antecedents", "consequents", "support", "confidence", "lift",
                 "leverage", "conviction", "antecedent_groups", "consequent_group"]
    rules = rules[keep_cols].reset_index(drop=True)
    _log.info("mine_rules: %d rules after same-group filter", len(rules))
    return rules


# ---------------------------------------------------------------------------
# General and upsell rule filters
# ---------------------------------------------------------------------------

def _drop_redundant(rules: pd.DataFrame) -> pd.DataFrame:
    """Drop rule if same consequent + subset antecedent exists with lift within 5%."""
    if len(rules) == 0:
        return rules

    keep = []
    rules_sorted = rules.sort_values("lift", ascending=False).reset_index(drop=True)

    for i, row in rules_sorted.iterrows():
        ant_set = frozenset(row["antecedents"].split(", "))
        cons = row["consequents"]
        lift_i = row["lift"]

        is_redundant = False
        for j in keep:
            other = rules_sorted.loc[j]
            other_ant = frozenset(other["antecedents"].split(", "))
            other_cons = other["consequents"]
            other_lift = other["lift"]

            if (other_cons == cons
                    and other_ant < ant_set          # other has strictly smaller antecedent
                    and abs(other_lift - lift_i) / max(other_lift, 1e-9) <= 0.05):
                is_redundant = True
                break
        if not is_redundant:
            keep.append(i)

    return rules_sorted.loc[keep].reset_index(drop=True)


def general_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Return non-redundant general rules meeting confidence and lift thresholds."""
    cfg = load_config()
    gen_cfg = cfg["rules"]["general"]
    filtered = rules[
        (rules["confidence"] >= gen_cfg["min_confidence"]) &
        (rules["lift"] >= gen_cfg["min_lift"])
    ].copy()
    return _drop_redundant(filtered)


def upsell_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Return non-redundant upsell rules (single consequent in upsell_items)."""
    cfg = load_config()
    upsell_cfg = cfg["rules"]["upsell"]
    upsell_items = set(cfg["rules"]["upsell_items"])

    filtered = rules[
        (rules["consequents"].isin(upsell_items)) &
        (rules["confidence"] >= upsell_cfg["min_confidence"]) &
        (rules["lift"] >= upsell_cfg["min_lift"])
    ].copy()
    return _drop_redundant(filtered)


# ---------------------------------------------------------------------------
# Rules by season and segment
# ---------------------------------------------------------------------------

def rules_by_group(baskets: pd.DataFrame, segments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return top 3 non-redundant upsell rules by lift within each season and segment."""
    cfg = load_config()
    min_sup = cfg["rules"]["min_support"]
    item_cols = [c for c in baskets.columns if c != "booking_id"]

    rows_out = []

    def _top3(sub_baskets: pd.DataFrame, group_type: str, group_val: str) -> None:
        bm = sub_baskets[item_cols].astype(bool)
        if len(bm) < 50:
            return
        fi = apriori(bm, min_support=min_sup, use_colnames=True, verbose=0)
        if len(fi) == 0:
            return
        try:
            r = association_rules(fi, metric="confidence", min_threshold=0.0,
                                  num_itemsets=len(bm))
        except Exception:
            return
        r["antecedent_groups"] = r["antecedents"].apply(
            lambda s: frozenset(ITEM_GROUPS.get(i, "unknown") for i in s)
        )
        r["consequent_group"] = r["consequents"].apply(
            lambda s: ITEM_GROUPS.get(next(iter(s)), "unknown") if len(s) == 1 else "multi"
        )
        r = r[~r.apply(lambda row: bool(row["antecedent_groups"] & {row["consequent_group"]}), axis=1)]
        upsell_items = set(cfg["rules"]["upsell_items"])
        upsell_cfg = cfg["rules"]["upsell"]
        r = r[
            r["consequents"].apply(lambda s: next(iter(s)) if len(s) == 1 else "").isin(upsell_items) &
            (r["confidence"] >= upsell_cfg["min_confidence"]) &
            (r["lift"] >= upsell_cfg["min_lift"])
        ]
        r["antecedents_str"] = r["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        r["consequents_str"] = r["consequents"].apply(lambda s: ", ".join(sorted(s)))
        r2 = r[["antecedents_str", "consequents_str", "support", "confidence", "lift"]].copy()
        r2 = _drop_redundant(
            r2.rename(columns={"antecedents_str": "antecedents", "consequents_str": "consequents"})
        ).head(3)
        for _, row in r2.iterrows():
            rows_out.append({
                "group_type": group_type,
                "group_value": group_val,
                "antecedents": row["antecedents"],
                "consequents": row["consequents"],
                "support": round(row["support"], 4),
                "confidence": round(row["confidence"], 4),
                "lift": round(row["lift"], 4),
            })

    # By season
    for season_name in ["peak", "shoulder", "off"]:
        idx = baskets[season_name] if season_name in baskets.columns else None
        if idx is not None:
            _top3(baskets[idx], "season", season_name)

    # By segment (if provided)
    if segments is not None:
        merged = baskets.merge(segments[["booking_id", "segment_id"]], on="booking_id", how="inner")
        for seg_id in sorted(merged["segment_id"].unique()):
            if seg_id == -1:
                continue
            sub = merged[merged["segment_id"] == seg_id].drop(columns=["booking_id", "segment_id"])
            _top3(sub, "segment", str(seg_id))

    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------
# Package proposals
# ---------------------------------------------------------------------------

def propose_packages(upsell: pd.DataFrame) -> pd.DataFrame:
    """Return one package per distinct added item (best rule by lift for each).

    At most one package per consequent (added item), so no added item is sold
    twice. Capped at rules.n_packages, which is set to the number of distinct
    upsell items that have a qualifying rule.
    """
    cfg = load_config()
    rules_cfg = cfg["rules"]
    n_packages = rules_cfg["n_packages"]
    min_sup = rules_cfg["min_support"]

    candidates = upsell[upsell["support"] >= min_sup].copy()
    if len(candidates) == 0:
        _log.warning("No upsell rules with support >= %.2f", min_sup)
        return pd.DataFrame()

    candidates = candidates.sort_values("lift", ascending=False).reset_index(drop=True)

    # One package per distinct consequent: keep the highest-lift rule per item.
    selected = []
    seen_cons: set = set()
    for _, row in candidates.iterrows():
        cons = row["consequents"]
        if cons in seen_cons:
            continue
        selected.append(row)
        seen_cons.add(cons)
        if len(selected) >= n_packages:
            break

    rows_out = []
    for row in selected:
        ant = row["antecedents"]
        cons = row["consequents"]
        name = _make_package_name(ant, cons)
        adds = cons
        override = rules_cfg.get("package_labels", {}).get(cons)
        if override:
            name = override.get("name", name)
            adds = override.get("adds", adds)
        rows_out.append({
            "package_name": name,
            "target": ant,
            "adds": adds,
            "support": round(row["support"], 4),
            "confidence": round(row["confidence"], 4),
            "lift": round(row["lift"], 4),
        })

    _log.info(
        "propose_packages: %d packages for distinct items %s",
        len(rows_out), sorted(seen_cons),
    )
    return pd.DataFrame(rows_out)


def package_segments(
    packages: pd.DataFrame, baskets: pd.DataFrame, df_seg: pd.DataFrame
) -> pd.DataFrame:
    """Return, per package, the share of each segment's Resort Hotel bookings that
    match the package target, plus the top_segment (highest-matching segment)."""
    if len(packages) == 0:
        return pd.DataFrame()

    keys = df_seg[["booking_id", "segment_id", "segment_name", "hotel"]].copy()
    keys["hotel"] = keys["hotel"].astype(str)
    merged = baskets.merge(keys, on="booking_id", how="inner")
    resort = merged[(merged["hotel"] == "Resort Hotel") & (merged["segment_id"] != -1)]

    seg_order = (
        resort[["segment_id", "segment_name"]]
        .drop_duplicates()
        .sort_values("segment_id")
    )
    seg_names = list(seg_order["segment_name"])

    rows_out = []
    for _, pkg in packages.iterrows():
        items = [x.strip() for x in str(pkg["target"]).split(",")]
        match = pd.Series(True, index=resort.index)
        for item in items:
            if item in resort.columns:
                match &= resort[item].astype(bool)
        resort_match = resort.assign(_match=match.to_numpy())
        shares = (
            resort_match.groupby("segment_name", observed=True)["_match"].mean()
        )
        row = {"package_name": pkg["package_name"], "adds": pkg["adds"]}
        for name in seg_names:
            row[name] = round(float(shares.get(name, 0.0)), 4)
        row["top_segment"] = max(seg_names, key=lambda n: shares.get(n, 0.0))
        rows_out.append(row)

    return pd.DataFrame(rows_out)


def _make_package_name(antecedents: str, consequent: str) -> str:
    """Generate a readable package name from antecedent and consequent strings."""
    _READABLE = {
        "peak": "Peak",
        "shoulder": "Shoulder",
        "off": "Off-peak",
        "resort": "Resort",
        "city": "City",
        "long_stay": "Long-stay",
        "medium_stay": "Mid-stay",
        "short_stay": "Short-stay",
        "weekend_stay": "Weekend",
        "meal_HB": "Half board",
        "meal_FB": "Full board",
        "meal_BB": "B&B",
        "meal_SC": "Self-catering",
        "parking": "Parking",
        "req_2plus": "High requests",
        "req_1": "1 request",
        "solo": "Solo",
        "couple": "Couple",
        "family": "Family",
        "group_adults": "Group",
        "room_A": "Room A",
        "room_D": "Room D",
        "room_E": "Room E",
    }
    ant_parts = [_READABLE.get(x.strip(), x.strip().replace("_", " ").title())
                 for x in antecedents.split(",")]
    cons_part = _READABLE.get(consequent.strip(), consequent.strip().replace("_", " ").title())
    return f"{' '.join(ant_parts)} + {cons_part}"
