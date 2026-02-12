"""Load the Kaggle Stock Market Dataset.

Dataset: https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset/data
Contains historical daily stock prices for S&P 500 companies.

To use this dataset, you need to:
1. Download from Kaggle (requires Kaggle API authentication)
2. Extract to data/stock_market_dataset/
3. The dataset will be automatically converted to text format for vectorization
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd


_DEFAULT_DATA_DIR = "data/stock_market_dataset"


def download_stock_market_dataset(
    data_dir: str | Path = _DEFAULT_DATA_DIR,
    force: bool = False,
) -> Path:
    """Download the stock market dataset from Kaggle using the Kaggle API.

    Args:
        data_dir: Target directory for downloaded files.
        force: Whether to re-download if files already exist.

    Returns:
        Path to the data directory.

    Raises:
        ImportError: If kaggle package is not installed.
        OSError: If Kaggle credentials are not configured.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise ImportError(
            "Please install kaggle package: pip install kaggle\n"
            "Or: uv add kaggle"
        )

    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Check if data already exists
    if not force and list(target_dir.glob("*.csv")):
        print(f"Dataset files already exist in {target_dir}")
        return target_dir

    print(f"Downloading stock market dataset to {target_dir}...")
    api = KaggleApi()
    api.authenticate()

    # Download and unzip the dataset
    api.dataset_download_files(
        "jacksoncrow/stock-market-dataset",
        path=str(target_dir),
        unzip=True,
    )

    print(f"Downloaded dataset to {target_dir}")
    return target_dir


def _read_stock_csv(file_path: Path) -> pd.DataFrame:
    """Read a single stock CSV file and add company ticker."""
    ticker = file_path.stem  # filename without extension
    df = pd.read_csv(file_path)

    # Add ticker column
    df["ticker"] = ticker

    return df


def _stock_row_to_text(row: pd.Series) -> str:
    """Convert a stock price row to descriptive text for vectorization.

    Args:
        row: A pandas Series with stock price data.

    Returns:
        Descriptive text about the stock's daily performance.
    """
    ticker = row.get("ticker", "Unknown")
    date = row.get("Date", "Unknown Date")
    open_price = row.get("Open", 0)
    high_price = row.get("High", 0)
    low_price = row.get("Low", 0)
    close_price = row.get("Close", 0)
    volume = row.get("Volume", 0)

    # Calculate daily change and percent change
    change = close_price - open_price
    pct_change = (change / open_price * 100) if open_price > 0 else 0

    direction = "increased" if change > 0 else "decreased" if change < 0 else "remained flat"

    text = (
        f"On {date}, {ticker} stock {direction} from ${open_price:.2f} to ${close_price:.2f}, "
        f"a change of {pct_change:+.2f}%. The stock reached a high of ${high_price:.2f} and "
        f"a low of ${low_price:.2f} during the day. Trading volume was {volume:,} shares."
    )

    return text


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize stock market data to standard schema.

    Converts OHLCV data to text format and creates standard columns:
    text, title, date, category
    """
    df = df.copy()

    # Generate descriptive text for each row
    df["text"] = df.apply(_stock_row_to_text, axis=1)

    # Create title
    df["title"] = df.apply(
        lambda row: f"{row.get('ticker', 'Stock')} Daily Price - {row.get('Date', '')}",
        axis=1,
    )

    # Use Date column as date
    df["date"] = df.get("Date", "").fillna("")

    # Use ticker as category
    df["category"] = df.get("ticker", "").fillna("")

    return df


def load_stock_market_data(
    data_dir: str | Path = _DEFAULT_DATA_DIR,
    tickers: Iterable[str] | None = None,
    limit: int | None = None,
    auto_download: bool = False,
) -> pd.DataFrame:
    """Load stock market data from CSV files.

    Args:
        data_dir: Directory containing stock CSV files.
        tickers: Specific tickers to load (e.g., ['AAPL', 'GOOGL']).
                If None, loads all available tickers.
        limit: Optional max number of rows to return across all files.
        auto_download: Whether to download from Kaggle if files don't exist.

    Returns:
        DataFrame with standardized columns: text, title, date, category.

    Note:
        The dataset contains daily OHLCV data that is converted into
        descriptive text suitable for RAG applications.
    """
    data_path = Path(data_dir)

    # Auto-download if requested and directory is empty
    if auto_download and (not data_path.exists() or not list(data_path.glob("*.csv"))):
        try:
            download_stock_market_dataset(data_path)
        except Exception as e:
            print(f"Warning: Auto-download failed: {e}")
            print("Please download manually from Kaggle and extract to", data_path)
            raise

    if not data_path.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_path}\n"
            f"Please download the dataset from Kaggle:\n"
            f"  kaggle datasets download -d jacksoncrow/stock-market-dataset\n"
            f"And extract to {data_path}/"
        )

    # Find all CSV files
    csv_files = sorted(data_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_path}\n"
            f"Please download and extract the dataset."
        )

    # Filter by tickers if specified
    if tickers is not None:
        ticker_set = {t.upper() for t in tickers}
        csv_files = [f for f in csv_files if f.stem.upper() in ticker_set]

        if not csv_files:
            raise ValueError(f"No files found for tickers: {tickers}")

    print(f"Loading {len(csv_files)} stock ticker(s) from {data_path}...")

    frames: list[pd.DataFrame] = []
    total_rows = 0

    for csv_file in csv_files:
        print(f"  Loading {csv_file.name}...")
        df = _read_stock_csv(csv_file)
        df = _normalize_columns(df)

        # Filter out rows with missing essential data
        df = df[df["text"].astype(str).str.strip().ne("")]

        frames.append(df)
        total_rows += len(df)

        if limit is not None and total_rows >= limit:
            break

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if limit is not None and len(combined) > limit:
        combined = combined.head(limit)

    print(f"Loaded {len(combined)} stock price records")
    print(f"Columns: {combined.columns.tolist()}")

    return combined


if __name__ == "__main__":
    # Example usage
    df = load_stock_market_data(limit=100)
    print("\nSample record:")
    print(df.iloc[0].to_dict())
