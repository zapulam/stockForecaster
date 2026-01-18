"""
Utility functions shared across scripts.
"""

import json
import numpy as np
import pandas as pd
import os
import re

# Get project root (directory containing utils.py)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes and cleans a raw ticker dataframe.
    Expected headers: date, open, high, low, close, volume (case-insensitive).
    """
    cols = colmap(df)  # lower -> actual
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in cols]
    if missing:
        raise ValueError(f"Missing columns {missing}. Found={list(df.columns)}")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[cols["date"]], errors="coerce")
    out["open"] = to_float_series(df[cols["open"]])
    out["high"] = to_float_series(df[cols["high"]])
    out["low"] = to_float_series(df[cols["low"]])
    out["close"] = to_float_series(df[cols["close"]])
    out["volume"] = to_float_series(df[cols["volume"]])

    # Drop rows with no date or no close/open/high/low
    out = out.dropna(subset=["date", "open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)

    # Log requires positive prices
    out = out[(out["close"] > 0) & (out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0)]

    return out


def colmap(df: pd.DataFrame) -> dict:
    """
    Map lower-case -> actual column name.
    """
    return {c.lower(): c for c in df.columns}


def get_tickers():
    """
    Get list of tickers from listings CSV.
    """
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "_nasdaq.csv"))
    return df['Symbol'].dropna().unique().tolist()


def load_config():
    """
    Load configuration from config.json in project root.
    """
    config_path = os.path.join(PROJECT_ROOT, "config.json")
    with open(config_path) as f:
        return json.load(f)


def load_skipped_tickers(skipped_file):
    """
    Load list of skipped tickers from file.
    """
    if not os.path.exists(skipped_file):
        return []
    with open(skipped_file, "r") as f:
        return [line.strip() for line in f if line.strip()]


def to_float_series(s: pd.Series) -> pd.Series:
    """
    Converts strings like "$10.31", "6,432", "N/A" to floats (NaN when invalid).
    """
    s = s.astype(str).str.strip()
    s = s.replace(
        {
            "": np.nan,
            "nan": np.nan,
            "None": np.nan,
            "null": np.nan,
            "NULL": np.nan,
            "N/A": np.nan,
            "NA": np.nan,
        }
    )
    s = s.str.replace(re.compile(r"[,\$\s]"), "", regex=True)
    return pd.to_numeric(s, errors="coerce")


CONFIG = load_config()
