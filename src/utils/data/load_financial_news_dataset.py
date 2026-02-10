"""Load the Yahoo Finance financial news dataset from GitHub.

Dataset repo:
https://github.com/felixdrinkall/financial-news-dataset
"""

from __future__ import annotations

import json
import lzma
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import pandas as pd


_DEFAULT_YEARS = list(range(2017, 2024))
_BASE_URL = (
    "https://github.com/felixdrinkall/financial-news-dataset/raw/main/data"
)


def _year_file_name(year: int) -> str:
    return f"{year}_processed.json.xz"


def download_financial_news_dataset(
    data_dir: str | Path = "data/financial_news_dataset",
    years: Iterable[int] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Download the Yahoo Finance dataset files to a local folder.

    Args:
        data_dir: Target directory for downloaded files.
        years: Years to download (defaults to 2017-2023).
        overwrite: Whether to re-download existing files.

    Returns:
        List of downloaded file paths.
    """
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    years_to_download = list(years) if years is not None else _DEFAULT_YEARS
    downloaded_files: list[Path] = []

    for year in years_to_download:
        file_name = _year_file_name(year)
        file_path = target_dir / file_name
        if file_path.exists() and not overwrite:
            downloaded_files.append(file_path)
            continue

        url = f"{_BASE_URL}/{file_name}"
        print(f"Downloading {url} -> {file_path}")
        urlretrieve(url, file_path)
        downloaded_files.append(file_path)

    return downloaded_files


def _load_json_xz(file_path: Path) -> list[dict]:
    with lzma.open(file_path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dataset columns to standard names used in the pipeline."""
    text_col = "maintext" if "maintext" in df.columns else "description"
    df = df.copy()

    df["text"] = df.get(text_col, "").fillna("")

    title_col = "title"
    if title_col not in df.columns:
        title_col = "title_rss" if "title_rss" in df.columns else "title_page"

    df["title"] = df.get(title_col, "").fillna("")
    df["date"] = df.get("date_publish", df.get("date_download", "")).fillna("")

    if "news_outlet" in df.columns:
        df["category"] = df["news_outlet"].fillna("")
    elif "source_domain" in df.columns:
        df["category"] = df["source_domain"].fillna("")
    else:
        df["category"] = ""

    return df


def load_financial_news_data(
    data_dir: str | Path = "data/financial_news_dataset",
    years: Iterable[int] | None = None,
    limit: int | None = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load Yahoo Finance financial news articles into a DataFrame.

    Args:
        data_dir: Directory containing .json.xz files.
        years: Years to load (defaults to 2017-2023).
        limit: Optional max number of articles across all years.
        auto_download: Whether to download missing files automatically.

    Returns:
        DataFrame with standardized columns: text, title, date, category.
    """
    data_path = Path(data_dir)
    years_to_load = list(years) if years is not None else _DEFAULT_YEARS

    if auto_download:
        download_financial_news_dataset(data_path, years_to_load)

    frames: list[pd.DataFrame] = []
    total_rows = 0

    for year in years_to_load:
        file_path = data_path / _year_file_name(year)
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing dataset file: {file_path}. "
                "Run download_financial_news_dataset() first."
            )

        print(f"Loading {file_path}...")
        records = _load_json_xz(file_path)
        df = pd.DataFrame.from_records(records)
        df = _normalize_columns(df)

        # Filter empty text rows
        df = df[df["text"].astype(str).str.strip().ne("")]
        frames.append(df)
        total_rows += len(df)

        if limit is not None and total_rows >= limit:
            break

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if limit is not None and len(combined) > limit:
        combined = combined.head(limit)

    print(f"Loaded {len(combined)} articles")
    print(f"Columns: {combined.columns.tolist()}")
    return combined


if __name__ == "__main__":
    df = load_financial_news_data(limit=100)
    print(df.head(1).to_dict(orient="records")[0])
