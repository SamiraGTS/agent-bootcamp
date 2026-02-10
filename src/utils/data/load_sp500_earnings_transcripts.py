"""Load the SP500 earnings transcripts dataset from HuggingFace.

Dataset:
https://huggingface.co/datasets/kurry/sp500_earnings_transcripts
"""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Iterable

import pandas as pd
from datasets import load_dataset


def download_sp500_earnings_transcripts(
    data_dir: str | Path = "data/sp500_earnings_transcripts",
    split: str = "train",
    overwrite: bool = False,
) -> Path:
    """Download the SP500 earnings transcripts dataset to a local parquet file.

    Args:
        data_dir: Target directory for the parquet file.
        split: Dataset split to download.
        overwrite: Whether to overwrite an existing parquet file.

    Returns:
        Path to the downloaded parquet file.
    """
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"sp500_earnings_transcripts_{split}.parquet"

    if output_path.exists() and not overwrite:
        return output_path

    dataset = load_dataset("kurry/sp500_earnings_transcripts", split=split)
    try:
        dataset.to_parquet(str(output_path))
    except Exception:
        df = dataset.to_pandas()
        df.to_parquet(output_path, index=False)

    return output_path


def _concat_text(row: pd.Series, text_columns: list[str]) -> str:
    parts: list[str] = []
    for column in text_columns:
        value = row.get(column)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value).strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def load_sp500_earnings_transcripts(
    data_dir: str | Path = "data/sp500_earnings_transcripts",
    split: str = "train",
    limit: int | None = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load SP500 earnings transcripts into a DataFrame.

    Args:
        data_dir: Directory containing the parquet file.
        split: Dataset split to load.
        limit: Optional max number of rows to return.
        auto_download: Whether to download the dataset if missing.

    Returns:
        DataFrame with standardized columns: text, title, date, category.
    """
    data_path = Path(data_dir)
    parquet_path = data_path / f"sp500_earnings_transcripts_{split}.parquet"

    df: pd.DataFrame

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif auto_download:
        if limit is None:
            raise ValueError(
                "SP500 transcripts are large. Set a limit or download locally "
                "with download_sp500_earnings_transcripts()."
            )
        dataset = load_dataset(
            "kurry/sp500_earnings_transcripts",
            split=split,
            streaming=True,
        )
        records = list(islice(dataset, limit))
        df = pd.DataFrame.from_records(records)
    else:
        raise FileNotFoundError(
            f"Missing dataset file: {parquet_path}. "
            "Run download_sp500_earnings_transcripts() first."
        )

    text_columns = [
        col
        for col in [
            "transcript",
            "content",
            "text",
            "prepared_remarks",
            "question_and_answer",
        ]
        if col in df.columns
    ]

    if "text" in df.columns and "text" not in text_columns:
        text_columns.append("text")

    if text_columns:
        df["text"] = df.apply(lambda row: _concat_text(row, text_columns), axis=1)
    elif "text" not in df.columns:
        raise ValueError(
            "No transcript text columns found in dataset. "
            f"Available columns: {df.columns.tolist()}"
        )

    if "title" not in df.columns:
        title_parts: list[str] = []
        if "company" in df.columns:
            title_parts.append(df["company"].astype(str))
        if "ticker" in df.columns:
            title_parts.append("(" + df["ticker"].astype(str) + ")")
        if "quarter" in df.columns:
            title_parts.append(df["quarter"].astype(str))
        if title_parts:
            df["title"] = title_parts[0]
            for part in title_parts[1:]:
                df["title"] = df["title"].astype(str) + " " + part.astype(str)
        else:
            df["title"] = "SP500 earnings transcript"

    if "date" not in df.columns:
        for candidate in ["date", "call_date", "fiscal_date", "report_date"]:
            if candidate in df.columns:
                df["date"] = df[candidate]
                break
        if "date" not in df.columns:
            df["date"] = ""

    if "category" not in df.columns:
        df["category"] = "earnings_transcript"

    if limit is not None and len(df) > limit:
        df = df.head(limit)

    print(f"Loaded {len(df)} transcripts")
    print(f"Columns: {df.columns.tolist()}")
    return df


if __name__ == "__main__":
    df = load_sp500_earnings_transcripts(limit=100)
    print(df.head(1).to_dict(orient="records")[0])
