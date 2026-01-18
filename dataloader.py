"""
Run complete NASDAQ data download pipeline.
Orchestrates downloading listings, scraping sectors/industries, and downloading historical data.
"""

import argparse

from tqdm import tqdm

# Import script modules
from scripts.listings import get_listings
from scripts.sectors import get_sectors
from scripts.stocks import get_stocks


def run(args):
    """Run all download steps in sequence."""
    success = True
    
    # Step 1: Download listings
    if not args.skip_listings:
        tqdm.write("\n" + "="*60)
        tqdm.write("STEP 1: Downloading NASDAQ Listings")
        tqdm.write("="*60)
        get_listings()
    else:
        tqdm.write("\nSkipping listings download")
    
    # Step 2: Scrape sectors/industries
    if not args.skip_sectors:
        tqdm.write("\n" + "="*60)
        tqdm.write("STEP 2: Scraping Sector and Industry Data")
        tqdm.write("="*60)
        get_sectors(args)
    else:
        tqdm.write("\nSkipping sector/industry scraping")
    
    # Step 3: Download historical data
    if not args.skip_prices:
        tqdm.write("\n" + "="*60)
        tqdm.write("STEP 3: Downloading Historical Stock Data")
        tqdm.write("="*60)
        get_stocks(args)
    else:
        tqdm.write("\nSkipping historical data download")
    
    tqdm.write("\n" + "="*60)
    tqdm.write("All steps completed!")
    tqdm.write("="*60)
    
    return success


def main():
    parser = argparse.ArgumentParser(description="Run complete NASDAQ data download pipeline")
    parser.add_argument("--skip-listings", action="store_true", help="Skip downloading listings CSV")
    parser.add_argument("--skip-sectors", action="store_true", help="Skip scraping sector/industry data")
    parser.add_argument("--skip-prices", action="store_true", help="Skip downloading historical stock data")
    parser.add_argument("--retry-skipped", action="store_true", help="Retry skipped items")
    parser.add_argument("--start-ticker", "-s", type=str, help="Start from this ticker symbol")
    
    args = parser.parse_args()
    
    run(args)


if __name__ == "__main__":
    main()
