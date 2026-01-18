"""
"""

import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from utils import CONFIG, colmap

config = CONFIG["features"]


def build_features_for_stock(
        df: pd.DataFrame,
        ticker: str
    ) -> pd.DataFrame:
    """
    Builds features for single stock's df.
    """
    def _turn_of_month_flags(dates: pd.Series) -> pd.DataFrame:
        g = dates.dt.to_period("M")
        idx_in_month = dates.groupby(g).cumcount()
        size_in_month = dates.groupby(g).transform("size")
        first_3 = (idx_in_month < 3).astype(np.int8)
        last_3 = (idx_in_month >= (size_in_month - 3)).astype(np.int8)
        return pd.DataFrame({"tom_first3": first_3, "tom_last3": last_3})

    def _rolling_zscore(s: pd.Series, window: int) -> pd.Series:
        m = s.rolling(window, min_periods=window).mean()
        sd = s.rolling(window, min_periods=window).std(ddof=0)
        return (s - m) / sd

    def _true_range(high: pd.Series, low: pd.Series, prev_close: pd.Series) -> pd.Series:
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
    out = df.copy()
    out["ticker"] = ticker

    # Basic returns
    out["log_close"] = np.log(out["close"].astype(float))
    out["r1"] = out["log_close"].diff()
    out["intraday_r"] = np.log(out["close"] / out["open"])
    out["overnight_r"] = np.log(out["open"] / out["close"].shift(1))
    out["gap"] = (out["open"] - out["close"].shift(1)) / out["close"].shift(1)

    # Lagged daily returns
    for k in range(1, config["lag_returns"] + 1):
        out[f"r1_lag{k}"] = out["r1"].shift(k)

    # Cumulative returns windows
    for k in config["cumret_windows"]:
        out[f"cumret_{k}"] = out["log_close"].diff(k)

    # Range / volatility
    out["range_hl"] = (out["high"] - out["low"]) / out["close"]

    prev_close = out["close"].shift(1)
    out["tr"] = _true_range(out["high"], out["low"], prev_close)

    atr_w = int(config["atr_window"])
    out[f"atr_{atr_w}"] = out["tr"].rolling(atr_w, min_periods=atr_w).mean()
    out[f"natr_{atr_w}"] = out[f"atr_{atr_w}"] / out["close"]

    for w in config["vol_windows"]:
        w = int(w)
        out[f"vol_r1_{w}"] = out["r1"].rolling(w, min_periods=w).std(ddof=0)

    # Parkinson proxy
    with np.errstate(divide="ignore", invalid="ignore"):
        hl_log = np.log(out["high"] / out["low"])
    hl_log2 = hl_log ** 2
    const = 1.0 / (4.0 * np.log(2.0))
    for w in (21, 63):
        out[f"parkinson_{w}"] = np.sqrt(const * hl_log2.rolling(w, min_periods=w).mean())

    # Trend: SMA distances and slopes
    for w in config["sma_windows"]:
        w = int(w)
        sma = out["close"].rolling(w, min_periods=w).mean()
        out[f"sma_{w}"] = sma
        out[f"dist_sma_{w}"] = (out["close"] - sma) / sma
        out[f"sma_slope_{w}"] = sma.diff(1)

    out["sma_20_50_spread"] = (out.get("sma_20") - out.get("sma_50")) / out["close"]
    out["sma_50_200_spread"] = (out.get("sma_50") - out.get("sma_200")) / out["close"]

    # Mean reversion
    for w in config["z_windows"]:
        w = int(w)
        out[f"z_close_{w}"] = _rolling_zscore(out["close"], w)
        out[f"z_r1_{w}"] = _rolling_zscore(out["r1"], w)

    # Position in range + breakouts
    for w in config["range_windows"]:
        w = int(w)
        hh = out["high"].rolling(w, min_periods=w).max()
        ll = out["low"].rolling(w, min_periods=w).min()
        denom = (hh - ll)
        out[f"pos_range_{w}"] = np.where(denom > 0, (out["close"] - ll) / denom, np.nan)
        out[f"dist_hh_{w}"] = (out["close"] / hh) - 1.0
        out[f"dist_ll_{w}"] = (out["close"] / ll) - 1.0
        out[f"break_hh_{w}"] = (out["close"] > hh.shift(1)).astype("float")
        out[f"break_ll_{w}"] = (out["close"] < ll.shift(1)).astype("float")

    peak_252 = out["close"].rolling(252, min_periods=252).max()
    out["drawdown_252"] = (out["close"] / peak_252) - 1.0

    # Direction fraction
    up = (out["r1"] > 0).astype(float)
    for w in config["upfrac_windows"]:
        w = int(w)
        out[f"upfrac_{w}"] = up.rolling(w, min_periods=w).mean()

    # Calendar
    out["date"] = pd.to_datetime(out["date"])
    out["dow"] = out["date"].dt.dayofweek.astype("int8")
    out["month"] = out["date"].dt.month.astype("int8")
    out = pd.concat([out, _turn_of_month_flags(out["date"])], axis=1)

    # Targets
    for name, h in config["horizons"].items():
        h = int(h)
        out[f"y_{name}"] = out["log_close"].shift(-h) - out["log_close"]

    # Shift features to avoid leakage
    feature_cols = [c for c in out.columns if c not in ["date", "ticker"] and not c.startswith("y_")]
    shift_days = int(config.get("feature_shift_days", 1))
    if shift_days != 0:
        out[feature_cols] = out[feature_cols].shift(shift_days)

    # Drop rows without targets
    target_cols = [f"y_{k}" for k in config["horizons"].keys()]
    out = out.dropna(subset=target_cols)

    return out


def build_features(args):
    data_dir = Path(args.data_dir)
    meta_path = Path(args.meta_path) if args.meta_path else (data_dir / "_nasdaq.csv")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    meta = pd.read_csv(meta_path)
    meta_cols = colmap(meta)
    for c in ["symbol", "sector", "industry"]:
        if c not in meta_cols:
            raise ValueError(f"Metadata file must have columns Symbol, Sector, Industry. Found={list(meta.columns)}")
    meta = meta.rename(columns={
        meta_cols["symbol"]: "Symbol",
        meta_cols["sector"]: "Sector",
        meta_cols["industry"]: "Industry",
    })
    meta["Symbol"] = meta["Symbol"].astype(str).str.upper().str.strip()
    meta = meta.drop_duplicates(subset=["Symbol"], keep="last")

    files = sorted([p for p in data_dir.glob("*.csv") if p.name.lower() != "_nasdaq.csv"])
    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    all_frames = []
    skipped = 0
    processed = 0

    pbar = tqdm(files, total=len(files), desc="Tickers", unit="file", dynamic_ncols=True)
    for p in pbar:
        ticker = p.stem.upper()
        try:
            df = pd.read_csv(p)

            if len(df) < args.min_rows:
                skipped += 1
                pbar.set_postfix(processed=processed, skipped=skipped)
                continue

            feats = build_features_for_stock(df, ticker)

            row = meta.loc[meta["Symbol"] == ticker]
            if len(row) == 1:
                feats["Sector"] = row["Sector"].iloc[0]
                feats["Industry"] = row["Industry"].iloc[0]
            else:
                feats["Sector"] = np.nan
                feats["Industry"] = np.nan

            all_frames.append(feats)
            processed += 1
            pbar.set_postfix(processed=processed, skipped=skipped)

        except Exception as e:
            skipped += 1
            # log without breaking the progress bar
            tqdm.write(f"[skip] {ticker}: {e}")
            pbar.set_postfix(processed=processed, skipped=skipped)
            continue

    if not all_frames:
        raise RuntimeError("No training data produced. Check input files/columns and --min_rows.")

    data = pd.concat(all_frames, axis=0, ignore_index=True)

    data["ticker"] = data["ticker"].astype("category")
    data["Sector"] = data["Sector"].astype("category")
    data["Industry"] = data["Industry"].astype("category")

    data = data.sort_values(["ticker", "date"]).reset_index(drop=True)

    out_path = Path(args.out_path)
    if args.format == "parquet":
        data.to_parquet(out_path, index=False)
    else:
        data.to_csv(out_path, index=False)

    print(f"Done. Rows={len(data):,} Tickers={data['ticker'].nunique():,} SkippedFiles={skipped:,} Output={out_path}")


def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="data/prices")
    parser.add_argument("--meta_path", default="data/_nasdaq.csv")
    parser.add_argument("--out_path", default="data/dataset.csv")
    parser.add_argument("--format", choices=["parquet", "csv"], default="csv")
    parser.add_argument("--min_rows", type=int, default=400, help="Minimum usable rows AFTER cleaning")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_features(args)
