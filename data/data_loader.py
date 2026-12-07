"""Loaders for the real-world case studies (Section 6): member forecasts and targets.

The forecast series are the ones published by the authors (adaptive_ensemble and hurricast
repositories on GitHub); they are downloaded once into a cache outside the repository.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path("/tmp/adaptive_ensemble_cache")
ADAPTIVE_RAW = "https://raw.githubusercontent.com/leobix/adaptive_ensemble/main/data/"
HURRICAST_RAW = "https://raw.githubusercontent.com/leobix/hurricast/master/results/"
SAFI_FILES = ("X_test_speed_adaptive_out1.csv", "y_test_speed_adaptive_out1.csv")
ENERGY_FILES = ("energy_predictions_test_val2.csv", "energy_y_test_val.csv")


def _fetch(base: str, name: str) -> pd.DataFrame | bytes:
    """Download `base + name` to the cache (once) and return its raw bytes."""
    path = CACHE_DIR / name
    if not path.exists():
        resp = requests.get(base + name, timeout=120)
        resp.raise_for_status()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    return path.read_bytes()


def load_safi() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Safi wind speed (m/s): 8,494 hourly one-hour-lead forecasts of 6 models and the measured speed."""
    X = pd.read_csv(io.BytesIO(_fetch(ADAPTIVE_RAW, SAFI_FILES[0])), index_col=0)
    y = pd.read_csv(io.BytesIO(_fetch(ADAPTIVE_RAW, SAFI_FILES[1])), index_col=0)["speed"]
    assert len(X) == len(y), "forecast and target series differ in length"
    assert X.notna().all().all() and y.notna().all()
    return X.to_numpy(float), y.to_numpy(float), list(X.columns)


def load_energy() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Appliance energy (Wh): out-of-sample forecasts of the 10 linear members and the target."""
    X = pd.read_csv(io.BytesIO(_fetch(ADAPTIVE_RAW, ENERGY_FILES[0])), index_col=0)
    y = pd.read_csv(io.BytesIO(_fetch(ADAPTIVE_RAW, ENERGY_FILES[1])), header=None)[0]
    n = min(len(X), len(y))
    return X.to_numpy(float)[:n], y.to_numpy(float)[:n], list(X.columns)


def load_hurricane(basin: str) -> pd.DataFrame:
    """Hurricast 24-hour-lead intensity forecasts (test years 2016-2019) of one basin ('NA' or 'EP')."""
    assert basin in ("NA", "EP")
    df = pd.read_csv(io.BytesIO(_fetch(HURRICAST_RAW, f"{basin}_BOXPLOT_with_CONSENSUS.csv")), index_col=0)
    assert "TRUTH" in df.columns
    return df
