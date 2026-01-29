"""Explore the Bloomberg Financial News dataset from HuggingFace."""

from datasets import load_dataset
import pandas as pd

# Load the dataset
print("Loading Bloomberg Financial News dataset...")
dataset = load_dataset("danidanou/Bloomberg_Financial_News")

# Display dataset info
print("\n" + "="*80)
print("DATASET STRUCTURE")
print("="*80)
print(f"Dataset splits: {list(dataset.keys())}")

for split_name, split_data in dataset.items():
    print(f"\n{split_name.upper()} split:")
    print(f"  - Number of samples: {len(split_data)}")
    print(f"  - Features: {split_data.features}")
    print(f"  - Column names: {split_data.column_names}")

# Show sample records
print("\n" + "="*80)
print("SAMPLE RECORDS")
print("="*80)

for split_name, split_data in dataset.items():
    print(f"\n{split_name.upper()} - First 3 records:")
    for i in range(min(3, len(split_data))):
        print(f"\nRecord {i+1}:")
        record = split_data[i]
        for key, value in record.items():
            if isinstance(value, str) and len(value) > 200:
                print(f"  {key}: {value[:200]}... (truncated)")
            else:
                print(f"  {key}: {value}")
    
# Statistics
print("\n" + "="*80)
print("STATISTICS")
print("="*80)

for split_name, split_data in dataset.items():
    df = split_data.to_pandas()
    print(f"\n{split_name.upper()}:")
    
    # Text column statistics (assume there's a 'text' or similar column)
    text_columns = [col for col in df.columns if 'text' in col.lower() or 'content' in col.lower() or 'article' in col.lower()]
    
    if text_columns:
        for col in text_columns:
            if df[col].dtype == 'object':
                print(f"\n  {col} column:")
                print(f"    - Average length: {df[col].str.len().mean():.0f} characters")
                print(f"    - Min length: {df[col].str.len().min():.0f} characters")
                print(f"    - Max length: {df[col].str.len().max():.0f} characters")
                print(f"    - Null values: {df[col].isna().sum()}")
    
    # Show all columns info
    print(f"\n  DataFrame Info:")
    print(df.info())
    
    print(f"\n  Sample statistics:")
    print(df.describe(include='all'))

print("\n" + "="*80)
print("DATASET EXPLORATION COMPLETE")
print("="*80)
