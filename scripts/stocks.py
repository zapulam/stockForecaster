"""
3. Download NASDAQ stock data.
"""

import argparse
import os
import pandas as pd
import requests
import time
import sys
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Add project root to path for utils import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import CONFIG, get_tickers, load_skipped_tickers, PROJECT_ROOT, clean_ohlcv

config = CONFIG["scraping"]


def fetch_historical_data(ticker, session):
    url = f"https://api.nasdaq.com/api/quote/{ticker}/historical"
    params = {
        "assetclass": "stocks",
        "fromdate": config["fromdate"],
        "todate": config["todate"],
        "limit": config["limit"]
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    }
    
    delay = config["backoff_start"]
    for attempt in range(config["max_retries"]):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=config["timeout"])
            if resp.status_code == 200:
                data = resp.json()
                if data and 'data' in data and data['data'] and 'tradesTable' in data['data']:
                    rows = data['data']['tradesTable']['rows']
                    if rows:
                        return pd.DataFrame(rows)
        except Exception as e:
            pass
        
        if attempt < config["max_retries"] - 1:
            time.sleep(delay)
            delay *= config["backoff_factor"]
    return None


def download_ticker(ticker, skip_lock, skipped_file):
    """Worker function to download a single ticker."""
    output_path = os.path.join(PROJECT_ROOT, config["output_dir"], "prices", f"{ticker}.csv")
    
    # Skip if file already exists
    if config.get("skip_existing") and os.path.exists(output_path):
        return (ticker, "skipped", False)
    
    # Create session for this thread
    session = requests.Session()
    
    # Download data
    df = fetch_historical_data(ticker, session)
    
    if df is not None and not df.empty:
        # Clean the data (convert types, remove invalid rows)
        df = clean_ohlcv(df)
        
        # Write cleaned data to file (atomic operation)
        temp_path = output_path + ".tmp"
        df.to_csv(temp_path, index=False)
        os.replace(temp_path, output_path)
        time.sleep(config.get("request_delay") * 0.2)
        return (ticker, "success", False)
    else:
        # Track skipped ticker
        with skip_lock:
            with open(skipped_file, "a") as f:
                f.write(f"{ticker}\n")
        return (ticker, "failed", True)


def get_stocks(args):    
    # Setup skipped tickers file
    skipped_file = os.path.join(config["output_dir"], "skipped", "tickers.txt")
    skip_lock = threading.Lock()
    
    # Get tickers
    if args.retry_skipped:
        tickers = load_skipped_tickers(skipped_file)
        if not tickers:
            tqdm.write("No skipped tickers found to retry.")
            return
        tqdm.write(f"Retrying {len(tickers)} skipped tickers")
        # Clear the skipped file for fresh tracking
        if os.path.exists(skipped_file):
            os.remove(skipped_file)
    else:
        tickers = get_tickers()
    
    # Handle start-ticker argument
    if args.start_ticker:
        start_ticker = args.start_ticker.upper()
        try:
            start_index = tickers.index(start_ticker)
            tickers = tickers[start_index:]
            tqdm.write(f"Resuming from ticker: {start_ticker} ({start_index} tickers skipped)")
        except ValueError:
            tqdm.write(f"Error: Ticker '{start_ticker}' not found in the ticker list.")
            sys.exit(1)
    
    # Filter out already-downloaded tickers if skip_existing is enabled
    if config.get("skip_existing"):
        original_count = len(tickers)
        tickers = [
            ticker for ticker in tickers
            if not os.path.exists(os.path.join(PROJECT_ROOT, config["output_dir"], f"{ticker}.csv"))
        ]
        skipped_count = original_count - len(tickers)
        if skipped_count > 0:
            tqdm.write(f"Skipping {skipped_count} already-downloaded files")
    
    if not tickers:
        tqdm.write("No tickers to download.")
        return
    
    # Process tickers in parallel
    max_workers = config.get("max_workers")
    tqdm.write(f"Downloading {len(tickers)} tickers with {max_workers} workers")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_ticker = {
            executor.submit(download_ticker, ticker, skip_lock, skipped_file): ticker
            for ticker in tickers
        }
        
        # Process results as they complete
        with tqdm(total=len(tickers), desc="Downloading") as pbar:
            for future in as_completed(future_to_ticker):
                ticker, status, was_skipped = future.result()
                if status == "failed":
                    tqdm.write(f"Skipped {ticker}: All retry attempts failed")
                elif status == "skipped":
                    pass  # Already exists, silently skip
                pbar.update(1)
    

def parse_args():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Download NASDAQ stock data")
    parser.add_argument("--start-ticker", "-s",type=str,help="Start downloading from this ticker symbol (resume capability)")
    parser.add_argument("--retry-skipped",action="store_true",help="Retry only tickers that were previously skipped")
    args = parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    get_stocks(args)
