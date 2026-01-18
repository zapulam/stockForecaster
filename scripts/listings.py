"""
1. Download NASDAQ listings CSV file.
"""

import os
import pandas as pd
import sys

# Add project root to path for utils import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import CONFIG, PROJECT_ROOT

config = CONFIG["scraping"]


def get_listings():
    """Download the listings CSV file."""
    os.makedirs(os.path.join(PROJECT_ROOT, "data"), exist_ok=True)
    output_path = os.path.join(PROJECT_ROOT, "data", "_nasdaq.csv")
    df = pd.read_csv(config["listings_url"])
    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    get_listings()
