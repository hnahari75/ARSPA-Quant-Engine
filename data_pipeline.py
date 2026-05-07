import os
import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Optional

class MarketDataEngine:
    """
    A professional-grade data ingestion engine designed for quantitative backtesting.
    Handles multi-asset downloading, calendar alignment to a master anchor (SPY),
    vectorized log-return transformations, and local Parquet caching to prevent API throttling.
    """

    def __init__(self, target_tickers: List[str], start_date: str, cache_dir: str = "data_cache"):
        """
        Initializes the engine with state pre-declaration.

        Args:
            target_tickers: List of equity/ETF symbols.
            start_date: YYYY-MM-DD start boundary.
            cache_dir: Directory to store the local Parquet database.
        """
        self.tickers: List[str] = target_tickers
        self.date: str = start_date
        self.cache_dir: str = cache_dir

        # Ensure the local database directory exists
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

        # --- Strict State Declaration ---
        self.raw_data: Optional[pd.DataFrame] = None
        self.clean_prices: Optional[pd.DataFrame] = None
        self.cleaned_returns: Optional[pd.DataFrame] = None

        print(f"{'='*50}")
        print(f"SYSTEM ONLINE | TARGET ASSETS: {self.tickers}")
        print(f"BOUNDARY: {self.date} TO PRESENT")
        print(f"{'='*50}")

    def _pull_from_yahoo(self) -> pd.DataFrame:
        """Private: Downloads adjusted close prices from Yahoo Finance API."""
        print(f"[*] Connecting to Exchange... Downloading {len(self.tickers)} assets.")
        return yf.download(self.tickers, start=self.date, auto_adjust=True)['Close']

    def _scrub_data(self, raw_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Private: Aligns all assets to the SPY calendar to prevent time-step 
        hallucinations and volatility spikes in cross-border assets.
        """
        print("[*] Scrubbing Matrix: Aligning to SPY Anchor Calendar.")
        anchor = 'SPY'

        if anchor not in raw_matrix.columns:
            raise ValueError(f"CRITICAL ERROR: Anchor '{anchor}' missing from dataset.")

        # Extract US Trading Schedule
        master_calendar = raw_matrix[anchor].dropna().index

        # Reindex, Forward-Fill gaps (limit 5 days), and drop pre-inception bottlenecks
        clean_matrix = raw_matrix.reindex(master_calendar).ffill(limit=5).dropna()
        return clean_matrix

    def fetch_data(self, force_refresh: bool = False) -> None:
        """
        Public: Orchestrates the ingestion and cleaning process.
        Implements a local Parquet cache to bypass API limits and accelerate boot times.
        """
        cache_file = os.path.join(self.cache_dir, "scrubbed_prices.parquet")

        # Check if we already have the data saved locally
        if os.path.exists(cache_file) and not force_refresh:
            print("[*] Local Parquet Database found. Loading into RAM...")
            self.clean_prices = pd.read_parquet(cache_file)
            print(f"[OK] Data Engine Loaded from Cache. Matrix Shape: {self.clean_prices.shape}")

        # If no cache exists (or we force a refresh), reach out to the exchange
        else:
            raw = self._pull_from_yahoo()
            self.raw_data = raw
            clean = self._scrub_data(raw)
            self.clean_prices = clean

            # Save the scrubbed matrix to the hard drive for next time
            print("[*] Writing scrubbed matrix to local Parquet Database...")
            self.clean_prices.to_parquet(cache_file)
            print(f"[OK] Data Engine Loaded via API. Matrix Shape: {self.clean_prices.shape}")

    def get_log_returns(self) -> pd.DataFrame:
        """
        Public: Calculates time-additive log returns via NumPy vectorization.
        Formula: r = ln(P_t / P_{t-1})
        """
        print("[*] Vectorizing Log Returns...")

        if self.clean_prices is None:
            raise ValueError("State Error: Must execute fetch_data() before returns.")

        # Calculate log returns and drop the initial NaN row
        self.cleaned_returns = np.log(self.clean_prices / self.clean_prices.shift(1)).dropna()

        print("[OK] Returns Vectorized.")
        return self.cleaned_returns

# --- LOCAL MODULE TEST ---
if __name__ == "__main__":
    # Added UPRO and TQQQ to the universe.
    # Shifted start date to 2010 to prevent dropna() from wiping out the matrix due to ETF inception dates.
    engine = MarketDataEngine(
        target_tickers=['SPY', 'VGK', 'EEM', 'TLT', 'GLD', 'SHY', 'UPRO', 'TQQQ'],
        start_date="2010-06-01" 
    )

    print("\n--- FIRST RUN ---")
    engine.fetch_data(force_refresh=True) # Forced refresh to grab the new tickers

    returns = engine.get_log_returns()

    print(f"\nHEAD OF CLEANED RETURNS:\n{returns.head(3)}")
    print(f"\n{'='*50}\nTEST COMPLETE\n{'='*50}")
