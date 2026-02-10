# Dataset Loading Issues - Troubleshooting Guide

## Problem

The Bloomberg Financial News dataset (`danidanou/Bloomberg_Financial_News`) has a known issue with its parquet file compression format. The file has a `.parquet.gzip` extension but is actually an uncompressed Parquet file, causing loading errors:

```
gzip.BadGzipFile: Not a gzipped file (b'PA')
```

## Solutions

### Option 1: Use Sample Data (RECOMMENDED FOR TESTING)

Generate synthetic financial news data for testing the pipeline:

```bash
# Run full workflow with sample data
uv run --env-file .env python workflow.py full 100 --sample

# Or generate sample data separately
uv run --env-file .env python workflow.py sample 100
```

**Pros:**
- Works immediately
- Good for testing the pipeline
- Realistic structure and content
- No external dependencies

**Cons:**
- Not real Bloomberg data
- Limited historical accuracy

### Option 2: Direct Parquet Reading

The updated `load_bloomberg_dataset.py` attempts to:
1. Download the file using `huggingface_hub`
2. Read it directly as Parquet (ignoring the .gzip extension)

```python
from src.utils.data.load_bloomberg_dataset import load_bloomberg_data

df = load_bloomberg_data(limit=100)
```

This should work if `huggingface_hub` and `pyarrow` are properly installed.

### Option 3: Manual Download

1. Go to https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News
2. Click "Files and versions"
3. Download `bloomberg_financial_data.parquet.gzip`
4. Rename to `bloomberg_financial_data.parquet` (remove .gzip)
5. Read with pandas:

```python
import pandas as pd
df = pd.read_parquet("bloomberg_financial_data.parquet")
```

### Option 4: Use Alternative Financial News Dataset

Consider these alternatives:

- **Financial PhraseBank**: `financial_phrasebank` - sentiment-labeled financial news
- **Reuters Financial News**: Various Reuters datasets on HuggingFace
- **FiQA**: Financial opinion mining dataset
- **Your own data**: Any CSV/JSON with text, date, title columns

### Option 5: Yahoo Finance Financial News Dataset

We added a Yahoo Finance dataset (2017-2023) loader that downloads
compressed .xz files into `data/financial_news_dataset/` and normalizes
columns to `text`, `title`, `date`, `category`.

```bash
# Run the full workflow with Yahoo Finance data
uv run --env-file .env python workflow.py full 100 --dataset yahoo

# Or just load the dataset
uv run --env-file .env python workflow.py step1 --dataset yahoo
```

### Option 6: SP500 Earnings Transcripts Dataset

This dataset is large. The loader can stream a limited number of rows directly from
HuggingFace, or you can download the full split to a local parquet file.

```bash
uv run --env-file .env python workflow.py full 100 --dataset sp500
```

To download the full split locally:

```bash
uv run --env-file .env python -c "from src.utils.data.load_sp500_earnings_transcripts import download_sp500_earnings_transcripts; download_sp500_earnings_transcripts()"
```

### Option 7: Combined Bloomberg + Yahoo Finance + SP500 Dataset

You can build a single combined corpus that merges Bloomberg (2006-2013)
and Yahoo Finance (2017-2023). This requires both datasets to be available.

```bash
uv run --env-file .env python workflow.py full 100 --dataset combined
```

To use alternative data, modify the text_column in preprocessing:

```python
preprocessor.preprocess_to_vectors(
    df,
    text_column="your_text_column_name",
    metadata_columns=["date", "title"]
)
```

## Verification

After loading data successfully, verify with:

```python
print(f"Rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(f"Sample:\n{df.iloc[0]}")
```

Expected output:
- Should have text/content column
- Optional: date, title, category columns
- At least 1 row

## Getting Help

If none of these solutions work:

1. Check HuggingFace dataset page for updates
2. Report issue on the dataset's discussion page
3. Use sample data for development and testing
4. Contact the dataset maintainer

## Updated Files

The following files have been updated to handle this issue:

- `src/utils/data/load_bloomberg_dataset.py` - Multi-method loading with fallbacks
- `src/utils/data/generate_sample_data.py` - Synthetic data generator
- `workflow.py` - Added `--sample` flag for sample data
- `QUICK_REFERENCE.md` - Updated with sample data commands
