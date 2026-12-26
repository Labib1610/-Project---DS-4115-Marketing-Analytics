"""Raw data download, validation and auditing."""

from __future__ import annotations

import datetime
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import requests

from erfp.config import (
    ROOT,
    get_logger,
    load_config,
    resolve,
    save_json,
)

_log = get_logger(__name__)

EXPECTED_COLUMNS = [
    "hotel", "is_canceled", "lead_time", "arrival_date_year",
    "arrival_date_month", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "meal", "country", "market_segment", "distribution_channel",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "reserved_room_type", "assigned_room_type", "booking_changes", "deposit_type",
    "agent", "company", "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
    "reservation_status", "reservation_status_date",
]


def sha256(path: Path | str) -> str:
    """Return hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(force: bool = False) -> Path:
    """Download raw CSV; skip if already present with matching SHA-256."""
    cfg = load_config()
    dest = resolve(cfg["data"]["raw_file"])
    expected_sha = cfg["data"]["expected_sha256"]

    if dest.exists() and not force:
        actual = sha256(dest)
        if actual == expected_sha:
            _log.info("Raw file already present with matching SHA-256; skipping download.")
            _write_manifest(dest, actual, expected_sha)
            return dest
        else:
            _log.warning("SHA-256 mismatch on existing file — re-downloading.")

    url = cfg["data"]["url"]
    _log.info("Downloading raw data from %s", url)
    success = False

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp_path = Path(tmp.name)

    try:
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
        actual = sha256(tmp_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(tmp_path), str(dest))
        success = True
        _log.info("Downloaded  %s  SHA-256=%s", dest, actual)
    except Exception as exc:
        _log.warning("HTTP download failed: %s", exc)
        tmp_path.unlink(missing_ok=True)

    if not success:
        kaggle_ds = cfg["data"]["kaggle_dataset"]
        kaggle_ok = (
            shutil.which("kaggle") is not None
            and Path.home().joinpath(".kaggle", "kaggle.json").exists()
        )
        if kaggle_ok:
            _log.info("Trying Kaggle CLI fallback for %s", kaggle_ds)
            try:
                subprocess.run(
                    ["kaggle", "datasets", "download", "-d", kaggle_ds,
                     "-p", str(dest.parent), "--unzip"],
                    check=True, timeout=120,
                )
                success = True
                actual = sha256(dest)
            except Exception as exc2:
                _log.warning("Kaggle download failed: %s", exc2)

    if not success:
        raise RuntimeError(
            f"Could not download the dataset. Please download hotel_bookings.csv "
            f"from https://www.kaggle.com/datasets/{cfg['data']['kaggle_dataset']} "
            f"and place it in {dest.parent}/"
        )

    actual = sha256(dest)
    if actual != expected_sha:
        # Load to verify shape and columns before warning
        df_check = pd.read_csv(dest, nrows=5)
        if list(df_check.columns) == EXPECTED_COLUMNS:
            _log.warning(
                "SHA-256 mismatch (got %s, expected %s) but shape/columns OK — continuing.",
                actual, expected_sha,
            )
        else:
            _log.warning("SHA-256 mismatch and columns differ from expected.")

    _write_manifest(dest, actual, expected_sha)
    return dest


def _write_manifest(dest: Path, actual_sha: str, expected_sha: str) -> None:
    """Write the manifest only when it is missing or the SHA-256 changed.

    Normal reruns (same file, same SHA) leave the existing MANIFEST.json untouched,
    so they do not churn the tracked file with a new timestamp.
    """
    cfg = load_config()
    manifest_path = resolve(cfg["data"]["manifest"])
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text())
            if existing.get("sha256") == actual_sha:
                return
        except (ValueError, OSError):
            pass  # unreadable manifest -> rewrite it

    df = pd.read_csv(dest, nrows=0)  # just get columns
    n_rows = sum(1 for _ in open(dest)) - 1  # fast line count
    manifest = {
        "source": "TidyTuesday / Kaggle Hotel Booking Demand",
        "url": cfg["data"]["url"],
        "sha256": actual_sha,
        "rows": n_rows,
        "columns": len(df.columns),
        "downloaded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sha_matches_config": actual_sha == expected_sha,
    }
    save_json(manifest, manifest_path)


def load_raw() -> pd.DataFrame:
    """Read raw CSV with default NA handling and return DataFrame."""
    cfg = load_config()
    path = resolve(cfg["data"]["raw_file"])
    df = pd.read_csv(path)
    _log.info("Loaded raw data: %d rows × %d columns", *df.shape)
    return df


def validate_raw(df: pd.DataFrame) -> dict:
    """Validate shape, columns and hotel counts; raise ValueError on critical failures."""
    cfg = load_config()
    checks: dict[str, bool | str] = {}

    expected_rows = cfg["data"]["expected_rows"]
    expected_cols = cfg["data"]["expected_cols"]
    actual_rows, actual_cols = df.shape

    if actual_rows != expected_rows or actual_cols != expected_cols:
        raise ValueError(
            f"Shape mismatch: expected ({expected_rows}, {expected_cols}), "
            f"got ({actual_rows}, {actual_cols})"
        )
    checks["shape"] = True

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Column mismatch. Missing: {set(EXPECTED_COLUMNS) - set(df.columns)}"
        )
    checks["columns"] = True

    resort_count = (df["hotel"] == "Resort Hotel").sum()
    city_count = (df["hotel"] == "City Hotel").sum()
    checks["resort_count"] = int(resort_count)
    checks["city_count"] = int(city_count)
    checks["hotel_counts_ok"] = (resort_count == 40060 and city_count == 79330)

    _log.info("Raw validation: %s", checks)
    return checks


def audit_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column audit: dtype, missing, unique, min, max, example."""
    rows = []
    for col in df.columns:
        s = df[col]
        n_miss = int(s.isna().sum())
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "n_missing": n_miss,
            "pct_missing": round(n_miss / len(s) * 100, 4),
            "n_unique": int(s.nunique(dropna=False)),
            "min": s.min() if pd.api.types.is_numeric_dtype(s) else None,
            "max": s.max() if pd.api.types.is_numeric_dtype(s) else None,
            "example": s.dropna().iloc[0] if n_miss < len(s) else None,
        })
    return pd.DataFrame(rows)
