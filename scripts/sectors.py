"""
2. Scrape sector and industry data from NASDAQ stock pages.
"""

import argparse
import os
import pandas as pd
import requests
import time
import sys
import threading

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Add project root to path for utils import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import CONFIG, get_tickers, load_skipped_tickers, PROJECT_ROOT

config = CONFIG["scraping"]


def scrape_sector_industry(ticker):
    """
    Get sector and industry from Nasdaq API.
    """
    symbol = ticker.upper().strip()
    api_url = f"https://api.nasdaq.com/api/company/{symbol}/company-profile"
    referer = f"https://www.nasdaq.com/market-activity/stocks/{symbol.lower()}"
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": referer,
        "Origin": "https://www.nasdaq.com",
        "Connection": "keep-alive",
    }
    
    # Create session with retry logic
    session = requests.Session()
    retry = Retry(
        total=6, connect=6, read=6, status=6,
        backoff_factor=0.8,
        status_forcelist=(403, 429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    
    try:
        timeout = (10, config.get("timeout"))
        r = session.get(api_url, headers=headers, timeout=timeout)
        r.raise_for_status()
        
        payload = r.json()
        data = payload.get("data", {})
        sector = (data.get("Sector") or {}).get("value") or 'N/A'
        industry = (data.get("Industry") or {}).get("value") or 'N/A'
        
        return {'Symbol': symbol, 'Sector': sector, 'Industry': industry}
    except Exception:
        return None


def merge_sectors_into_listings():
    """
    Merge sector/industry data into listings CSV.
    """
    listings_file = os.path.join(PROJECT_ROOT, "data", "_nasdaq.csv")
    sector_file = os.path.join(PROJECT_ROOT, config["output_dir"], "_sectors.csv")
    
    listings_df = pd.read_csv(listings_file)
    sector_df = pd.read_csv(sector_file)
    
    listings_df = listings_df.merge(
        sector_df[['Symbol', 'Sector', 'Industry']],
        on='Symbol',
        how='left'
    )
    
    listings_df['Sector'] = listings_df['Sector'].fillna('N/A')
    listings_df['Industry'] = listings_df['Industry'].fillna('N/A')
    listings_df.to_csv(listings_file, index=False)
    tqdm.write("Merged sector and industry data into listings")


def scrape_ticker(ticker, output_file, skipped_file, data_lock, skip_lock, existing_symbols):
    """
    Worker function to scrape a single ticker.
    """
    if ticker in existing_symbols:
        return
    
    result = scrape_sector_industry(ticker)
    if result:
        with data_lock:
            df_new = pd.DataFrame([result])
            df_new.to_csv(output_file, mode='a', header=False, index=False)
        time.sleep(config.get("request_delay") * 0.2)
    else:
        with skip_lock:
            with open(skipped_file, "a") as f:
                f.write(f"{ticker}\n")


def get_sectors(args):
    """
    Get sectors and industry for NASDAQ stocks.
    """
    os.makedirs(os.path.join(PROJECT_ROOT, config["output_dir"]), exist_ok=True)
    
    output_file = os.path.join(PROJECT_ROOT, config["output_dir"], "_sector.csv")
    skipped_file = os.path.join(PROJECT_ROOT, config["output_dir"], "skipped", "sector.txt")
    data_lock = threading.Lock()
    skip_lock = threading.Lock()
    
    # Load existing data
    if os.path.exists(output_file):
        existing_df = pd.read_csv(output_file)
        existing_symbols = set(existing_df['Symbol'].tolist())
    else:
        pd.DataFrame(columns=['Symbol', 'Sector', 'Industry']).to_csv(output_file, index=False)
        existing_symbols = set()
    
    # Get tickers
    if args.retry_skipped:
        tickers = load_skipped_tickers(skipped_file)
        if not tickers:
            tqdm.write("No skipped tickers found to retry.")
            return
        tqdm.write(f"Retrying {len(tickers)} skipped tickers")
        if os.path.exists(skipped_file):
            os.remove(skipped_file)
    else:
        tickers = get_tickers()
    
    # Handle start-ticker argument
    if args.start_ticker:
        start_ticker = args.start_ticker.upper()
        start_index = tickers.index(start_ticker)
        tickers = tickers[start_index:]
        tqdm.write(f"Resuming from ticker: {start_ticker} ({start_index} tickers skipped)")
    
    # Filter out already-processed tickers
    if config.get("skip_existing"):
        tickers = [ticker for ticker in tickers if ticker not in existing_symbols]
    
    # Process tickers in parallel
    max_workers = config.get("max_workers")
    tqdm.write(f"Scraping {len(tickers)} tickers with {max_workers} workers")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(scrape_ticker, ticker, output_file, skipped_file, data_lock, skip_lock, existing_symbols) for ticker in tickers]
        
        with tqdm(total=len(tickers), desc="Scraping") as pbar:
            for future in as_completed(futures):
                future.result()
                pbar.update(1)
    
    merge_sectors_into_listings()


def parse_args():
    """
    Parse command line args.
    """
    parser = argparse.ArgumentParser(description="Scrape sector and industry data from NASDAQ stock pages")
    parser.add_argument("--start-ticker", "-s", type=str, help="Start scraping from this ticker symbol")
    parser.add_argument("--retry-skipped", action="store_true", help="Retry only tickers that were previously skipped")
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_args()
    get_sectors(args)
