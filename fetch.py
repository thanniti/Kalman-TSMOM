"""
fetch.py
--------
Downloads, aligns, and validates price data for the TSMOM universe.

Design principles (no look-ahead bias):
- All data stored as adjusted closing prices only
- Forward-fill limited to 5 days max (handles holidays/early closes)
- Returns computed AFTER alignment — never from raw misaligned series
- Source data never mutated; processed copies used downstream
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from universe import UNIVERSE, CONFIG

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
#  Download
# ─────────────────────────────────────────────

def download_prices(
    tickers: list[str],
    start: str,
    end: str,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Download adjusted closing prices for all tickers.
    Uses a local parquet cache to avoid repeated API calls.

    Returns
    -------
    pd.DataFrame  shape (T, N) — Date x Ticker, adjusted close prices
    """
    cache_file = CACHE_DIR / f"prices_{start}_{end}.parquet"

    if use_cache and cache_file.exists():
        logger.info("Loading prices from cache: %s", cache_file)
        return pd.read_parquet(cache_file)

    logger.info("Downloading %d tickers from yfinance...", len(tickers))
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,       # adjusted for splits and dividends
        progress=False,
        threads=True,
    )

    # Extract 'Close' prices only
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"][tickers]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.sort_index()
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"

    if use_cache:
        prices.to_parquet(cache_file)
        logger.info("Prices cached to %s", cache_file)

    return prices


# ─────────────────────────────────────────────
#  Alignment & Cleaning
# ─────────────────────────────────────────────

def align_prices(prices: pd.DataFrame, max_ffill: int = 5) -> pd.DataFrame:
    """
    Align all price series to a common business-day calendar.

    Steps:
    1. Reindex to NYSE-like business day calendar
    2. Forward-fill gaps up to max_ffill days (holidays, early closes)
    3. Drop tickers with >10% missing data AFTER forward-fill
    4. Drop leading NaN rows (before any ticker has data)

    Parameters
    ----------
    prices     : raw price DataFrame (Date x Ticker)
    max_ffill  : max consecutive days to forward-fill (default 5 = 1 week)

    Returns
    -------
    pd.DataFrame : cleaned, aligned price DataFrame
    """
    # Business day calendar
    bday_index = pd.bdate_range(start=prices.index.min(), end=prices.index.max())
    prices = prices.reindex(bday_index)
    prices.index.name = "date"

    # Forward-fill (limited — prevents stale price propagation)
    prices = prices.ffill(limit=max_ffill)

    # Drop tickers with excessive missing data
    missing_pct = prices.isna().mean()
    bad_tickers = missing_pct[missing_pct > 0.10].index.tolist()
    if bad_tickers:
        logger.warning("Dropping tickers with >10%% missing data: %s", bad_tickers)
        prices = prices.drop(columns=bad_tickers)

    # Drop rows where ALL tickers are NaN (e.g. early rows before listings)
    prices = prices.dropna(how="all")

    logger.info(
        "Aligned price matrix: %d dates x %d tickers",
        len(prices), len(prices.columns)
    )
    return prices


# ─────────────────────────────────────────────
#  Returns Computation
# ─────────────────────────────────────────────

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple daily returns from aligned price series.

    IMPORTANT: Returns at time t represent the change from t-1 to t.
    Any signal using returns[:t] is therefore safe — it sees only
    price changes up to and including day t.

    Returns
    -------
    pd.DataFrame : daily returns (first row is NaN, dropped internally)
    """
    returns = prices.pct_change()
    returns = returns.iloc[1:]  # drop first NaN row

    # Winsorise extreme returns (>30% daily) — likely data errors
    returns = returns.clip(lower=-0.30, upper=0.30)

    # Sanity checks
    _validate_returns(returns)

    logger.info("Returns computed: %d observations, %d assets", *returns.shape)
    return returns


def _validate_returns(returns: pd.DataFrame) -> None:
    """Raise or warn on suspicious data quality issues."""
    # Check for duplicate dates
    if returns.index.duplicated().any():
        raise ValueError("Duplicate dates found in returns index.")

    # Check for monotonically increasing index
    if not returns.index.is_monotonic_increasing:
        raise ValueError("Returns index is not sorted in ascending order.")

    # Warn on any remaining NaNs
    nan_count = returns.isna().sum().sum()
    if nan_count > 0:
        logger.warning("%d NaN values remain in returns after cleaning.", nan_count)


# ─────────────────────────────────────────────
#  Master Loader
# ─────────────────────────────────────────────

def load_data(config: dict = CONFIG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full data pipeline: download → align → validate → compute returns.

    Returns
    -------
    prices  : pd.DataFrame (T x N) aligned adjusted close prices
    returns : pd.DataFrame (T x N) daily simple returns
    """
    tickers = list(UNIVERSE.keys())

    prices_raw = download_prices(
        tickers=tickers,
        start=config["start_date"],
        end=config["end_date"],
    )

    prices = align_prices(prices_raw)
    returns = compute_returns(prices)

    # Ensure returns and prices share the same tickers
    common_tickers = prices.columns.intersection(returns.columns)
    prices = prices[common_tickers]
    returns = returns[common_tickers]

    return prices, returns