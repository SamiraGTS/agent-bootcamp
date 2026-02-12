#!/usr/bin/env python3
"""
Prepare datasets for upload to HuggingFace or Kaggle.

This script:
1. Loads the preprocessed parquet files
2. Removes the embedding vectors (to reduce size)
3. Keeps the "text" field and all metadata
4. Saves as clean parquet files ready for upload

After running this script, you can:
- Upload the generated files to HuggingFace Hub
- Upload the generated files to Kaggle
- Share the link with the dataset team for Weaviate setup
"""

import pandas as pd
from pathlib import Path
from typing import Literal


def prepare_dataset_for_upload(
    input_file: str,
    output_file: str | None = None,
    dataset_name: str = "dataset",
) -> pd.DataFrame:
    """Prepare a dataset for upload by removing embeddings.
    
    Args:
        input_file: Path to the preprocessed parquet file (with embeddings)
        output_file: Path to save the upload-ready file (without embeddings)
        dataset_name: Name of the dataset for display
    
    Returns:
        DataFrame ready for upload
    """
    print(f"\n{'='*70}")
    print(f"Preparing {dataset_name} for upload")
    print(f"{'='*70}")
    
    # Load the preprocessed data
    print(f"Loading {input_file}...")
    df = pd.read_parquet(input_file)
    
    print(f"✅ Loaded {len(df)} rows")
    print(f"   Columns: {list(df.columns)}")
    
    # Verify required field
    if 'text' not in df.columns:
        raise ValueError(f"Missing required 'text' field in {input_file}")
    
    print(f"✅ Verified 'text' field exists")
    
    # Remove embedding column to reduce size
    upload_df = df.copy()
    if 'embedding' in upload_df.columns:
        embedding_size = upload_df['embedding'].iloc[0].shape[0] if len(upload_df) > 0 else 0
        upload_df = upload_df.drop(columns=['embedding'])
        print(f"✅ Removed embedding column ({embedding_size} dimensions)")
    
    # Show final schema
    print(f"\n📋 Upload-ready schema:")
    print(f"   Rows: {len(upload_df)}")
    print(f"   Columns: {list(upload_df.columns)}")
    
    # Show sample
    if len(upload_df) > 0:
        print(f"\n📝 Sample row:")
        sample = upload_df.iloc[0].to_dict()
        for key, value in sample.items():
            if key == 'text':
                print(f"   {key}: {str(value)[:100]}...")
            else:
                print(f"   {key}: {value}")
    
    # Save if output path provided
    if output_file:
        print(f"\n💾 Saving to {output_file}...")
        upload_df.to_parquet(output_file, index=False)
        
        # Show file size
        file_size = Path(output_file).stat().st_size / (1024 * 1024)  # MB
        print(f"✅ Saved {file_size:.2f} MB")
    
    return upload_df


def prepare_all_datasets():
    """Prepare all available datasets for upload."""
    print("\n" + "="*70)
    print("DATASET PREPARATION FOR UPLOAD")
    print("="*70)
    print("\nThis script prepares datasets for HuggingFace/Kaggle upload.")
    print("The datasets will have:")
    print("  ✅ 'text' field (required for vectorization)")
    print("  ✅ All metadata fields")
    print("  ❌ Embedding vectors removed (to reduce size)")
    
    datasets_to_prepare = [
        {
            "input": "financial_news_vectors.parquet",
            "output": "upload_ready/yahoo_finance_news_dataset.parquet",
            "name": "Yahoo Finance News (2017-2023)",
            "description": "Financial news articles from Yahoo Finance with text and metadata",
        },
        {
            "input": "bloomberg_vectors.parquet",
            "output": "upload_ready/bloomberg_financial_news_dataset.parquet",
            "name": "Bloomberg Financial News (2006-2013)",
            "description": "Bloomberg financial news articles with text and metadata",
        },
        {
            "input": "sp500_earnings_vectors.parquet",
            "output": "upload_ready/sp500_earnings_transcripts_dataset.parquet",
            "name": "SP500 Earnings Transcripts",
            "description": "S&P 500 earnings call transcripts with text and metadata",
        },
        {
            "input": "stock_market_vectors.parquet",
            "output": "upload_ready/stock_market_dataset.parquet",
            "name": "Stock Market Daily Prices",
            "description": "S&P 500 daily OHLCV data converted to descriptive text",
        },
        {
            "input": "financial_news_combined_vectors.parquet",
            "output": "upload_ready/financial_combined_dataset.parquet",
            "name": "Combined Financial Dataset",
            "description": "Combined Bloomberg + Yahoo + SP500 + Stock Market data",
        },
    ]
    
    # Create output directory
    Path("upload_ready").mkdir(exist_ok=True)
    
    prepared_datasets = []
    
    for dataset_info in datasets_to_prepare:
        input_file = dataset_info["input"]
        
        # Check if file exists
        if not Path(input_file).exists():
            print(f"\n⏭️  Skipping {dataset_info['name']} - file not found: {input_file}")
            continue
        
        try:
            df = prepare_dataset_for_upload(
                input_file=input_file,
                output_file=dataset_info["output"],
                dataset_name=dataset_info["name"],
            )
            
            prepared_datasets.append({
                **dataset_info,
                "rows": len(df),
                "columns": list(df.columns),
            })
            
        except Exception as e:
            print(f"\n❌ Error preparing {dataset_info['name']}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY - DATASETS READY FOR UPLOAD")
    print("="*70)
    
    if not prepared_datasets:
        print("\n⚠️  No datasets were prepared. Run the workflow first to generate data.")
        print("\nExample:")
        print("  python workflow.py full 100 --dataset yahoo")
        return
    
    for dataset in prepared_datasets:
        print(f"\n📦 {dataset['name']}")
        print(f"   File: {dataset['output']}")
        print(f"   Rows: {dataset['rows']:,}")
        print(f"   Columns: {', '.join(dataset['columns'])}")
        print(f"   Description: {dataset['description']}")
        
        file_size = Path(dataset["output"]).stat().st_size / (1024 * 1024)
        print(f"   Size: {file_size:.2f} MB")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\n1️⃣  Upload to HuggingFace:")
    print("   - Install: pip install huggingface_hub")
    print("   - Login: huggingface-cli login")
    print("   - Upload: See upload_to_huggingface.py")
    
    print("\n2️⃣  Upload to Kaggle:")
    print("   - Install: pip install kaggle")
    print("   - Setup credentials: ~/.kaggle/kaggle.json")
    print("   - Create dataset via Kaggle website, then upload files")
    
    print("\n3️⃣  Share the dataset link with the dataset team")
    print("   They will set up the Weaviate instance and provide credentials")
    
    print("\n" + "="*70)


def create_huggingface_upload_script():
    """Create a helper script for uploading to HuggingFace."""
    script_content = '''#!/usr/bin/env python3
"""
Upload prepared datasets to HuggingFace Hub.

Prerequisites:
    pip install huggingface_hub datasets
    huggingface-cli login

Usage:
    python upload_to_huggingface.py <parquet_file> <dataset_name>
    
Example:
    python upload_to_huggingface.py upload_ready/yahoo_finance_news_dataset.parquet \\
        your-username/yahoo-finance-news
"""

import sys
from pathlib import Path
from datasets import Dataset
from huggingface_hub import HfApi


def upload_to_huggingface(parquet_file: str, dataset_repo_id: str):
    """Upload a parquet file to HuggingFace Hub.
    
    Args:
        parquet_file: Path to the parquet file
        dataset_repo_id: HuggingFace repo ID (e.g., "username/dataset-name")
    """
    print(f"Loading dataset from {parquet_file}...")
    
    # Load parquet file as HuggingFace dataset
    dataset = Dataset.from_parquet(parquet_file)
    
    print(f"✅ Loaded {len(dataset)} rows")
    print(f"   Features: {dataset.features}")
    
    # Push to HuggingFace Hub
    print(f"\\nUploading to HuggingFace: {dataset_repo_id}...")
    dataset.push_to_hub(dataset_repo_id, private=False)
    
    print(f"\\n✅ Successfully uploaded to https://huggingface.co/datasets/{dataset_repo_id}")
    print(f"\\n📋 Share this link with the dataset team:")
    print(f"   https://huggingface.co/datasets/{dataset_repo_id}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python upload_to_huggingface.py <parquet_file> <dataset_repo_id>")
        print("\\nExample:")
        print("  python upload_to_huggingface.py upload_ready/yahoo_finance_news_dataset.parquet \\\\")
        print("      your-username/yahoo-finance-news")
        sys.exit(1)
    
    parquet_file = sys.argv[1]
    dataset_repo_id = sys.argv[2]
    
    if not Path(parquet_file).exists():
        print(f"❌ File not found: {parquet_file}")
        sys.exit(1)
    
    upload_to_huggingface(parquet_file, dataset_repo_id)
'''
    
    with open("upload_to_huggingface.py", "w") as f:
        f.write(script_content)
    
    print("✅ Created upload_to_huggingface.py helper script")


if __name__ == "__main__":
    prepare_all_datasets()
    create_huggingface_upload_script()
