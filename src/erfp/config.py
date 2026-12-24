"""Configuration loading, path resolution, I/O helpers and logging."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Root discovery
# ---------------------------------------------------------------------------

def _find_root() -> Path:
    """Walk up from this file until pyproject.toml is found."""
    p = Path(__file__).resolve()
    for parent in p.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Cannot find repo root (no pyproject.toml in any parent).")


ROOT: Path = _find_root()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _assert_no_bool(obj: Any, path: str = "config") -> None:
    """Raise if any dict key or list item anywhere in obj is a bool.

    Catches YAML pitfalls such as unquoted `off`/`on`/`yes`/`no` being parsed
    as booleans instead of strings.
    """
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, bool):
                raise ValueError(
                    f"Boolean key {key!r} at {path} — likely an unquoted YAML keyword "
                    f"(off/on/yes/no/true/false). Quote it in config.yaml."
                )
            _assert_no_bool(key, f"{path} (key)")
            _assert_no_bool(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            if isinstance(item, bool):
                raise ValueError(
                    f"Boolean list item {item!r} at {path}[{i}] — likely an unquoted "
                    f"YAML keyword (off/on/yes/no/true/false). Quote it in config.yaml."
                )
            _assert_no_bool(item, f"{path}[{i}]")


@functools.lru_cache(maxsize=1)
def load_config() -> dict:
    """Return the parsed config.yaml (cached after first call)."""
    with open(ROOT / "config.yaml", "r") as fh:
        cfg = yaml.safe_load(fh)
    _assert_no_bool(cfg)
    return cfg


def resolve(rel: str) -> Path:
    """Return absolute path of rel under ROOT."""
    return ROOT / rel


def out_dir(kind: str) -> Path:
    """Return and create the output directory for kind."""
    cfg = load_config()
    valid = {"processed", "tables", "figures", "sheets", "models"}
    if kind not in valid:
        raise ValueError(f"out_dir: kind must be one of {valid}, got {kind!r}")
    if kind == "processed":
        path = ROOT / cfg["paths"]["processed"]
    else:
        path = ROOT / cfg["paths"][kind]
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

_logger = logging.getLogger(__name__)


def save_csv(df: pd.DataFrame, path: Path | str, index: bool = False) -> None:
    """Write df to CSV; create parent dirs; log path and row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    _logger.info("Saved CSV  %s  (%d rows)", path, len(df))


def save_parquet(df: pd.DataFrame, path: Path | str) -> None:
    """Write df to Parquet; create parent dirs; log path and row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    _logger.info("Saved Parquet  %s  (%d rows)", path, len(df))


def read_parquet(path: Path | str) -> pd.DataFrame:
    """Read a Parquet file and return a DataFrame."""
    path = Path(path)
    df = pd.read_parquet(path)
    _logger.info("Read Parquet  %s  (%d rows)", path, len(df))
    return df


def save_json(obj: Any, path: Path | str) -> None:
    """Serialise obj to JSON; create parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    _logger.info("Saved JSON  %s", path)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a logger with a standard format, configured once."""
    logger = logging.getLogger(name)
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

TIMINGS: dict[str, float] = {}


@contextlib.contextmanager
def timed(step: str):
    """Context manager that logs step duration and stores it in TIMINGS."""
    log = get_logger("erfp.timing")
    t0 = time.perf_counter()
    log.info("START  %s", step)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        TIMINGS[step] = elapsed
        log.info("END    %s  (%.2f s)", step, elapsed)
