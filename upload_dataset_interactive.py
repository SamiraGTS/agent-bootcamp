#!/usr/bin/env python3
"""
Interactive HuggingFace Dataset Upload Script

This script will guide you through uploading your combined financial dataset
to HuggingFace Hub.
"""

import os
from pathlib import Path
from datasets import Dataset
from huggingface_hub import HfApi, login
import pandas as pd


def upload_combined_dataset():
    """Upload the combined financial dataset to HuggingFace."""
    
    print("="*70)
    print("HUGGINGFACE DATASET UPLOAD")
    print("="*70)
    
    # Check for the combined dataset
    dataset_file = Path("upload_ready/financial_combined_dataset.parquet")
    
    if not dataset_file.exists():
        print(f"\n❌ Dataset file not found: {dataset_file}")
        print("   Run prepare_datasets_for_upload.py first")
        return
    
    # Load and preview the dataset
    print(f"\n📊 Loading dataset from {dataset_file}...")
    df = pd.read_parquet(dataset_file)
    
    print(f"✅ Loaded {len(df):,} records")
    print(f"   Columns: {', '.join(df.columns)}")
    print(f"   Has 'text' field: {'text' in df.columns}")
    
    # Show distribution
    print(f"\n📈 Dataset distribution:")
    print(df['dataset_source'].value_counts().to_string())
    
    # Login to HuggingFace
    print("\n" + "="*70)
    print("HUGGINGFACE LOGIN")
    print("="*70)
    
    print("\nYou need a HuggingFace account and token to upload.")
    print("Get your token from: https://huggingface.co/settings/tokens")
    print("\nOptions:")
    print("  1. Enter token now")
    print("  2. Login via terminal first: huggingface-cli login")
    
    token_input = input("\nEnter your HuggingFace token (or press Enter to skip): ").strip()
    
    if token_input:
        print("\n🔐 Logging in with provided token...")
        try:
            login(token=token_input)
            print("✅ Successfully logged in!")
        except Exception as e:
            print(f"❌ Login failed: {e}")
            return
    else:
        print("\n⏭️  Skipping manual login (assuming already logged in via CLI)")
    
    # Check authentication
    try:
        api = HfApi()
        user_info = api.whoami()
        username = user_info['name']
        print(f"\n✅ Authenticated as: @{username}")
    except Exception as e:
        print(f"\n❌ Not authenticated: {e}")
        print("\nPlease login first:")
        print("  huggingface-cli login")
        return
    
    # Get dataset repository name
    print("\n" + "="*70)
    print("DATASET REPOSITORY")
    print("="*70)
    
    print(f"\nYour HuggingFace username: @{username}")
    print("\nSuggested repository names:")
    print(f"  • {username}/financial-knowledge-base-rag")
    print(f"  • {username}/financial-news-combined")
    print(f"  • {username}/multi-source-financial-data")
    
    repo_name = input(f"\nEnter repository name (without username): ").strip()
    
    if not repo_name:
        repo_name = "financial-knowledge-base-rag"
        print(f"Using default: {repo_name}")
    
    repo_id = f"{username}/{repo_name}"
    
    # Convert to HuggingFace Dataset
    print("\n" + "="*70)
    print("UPLOADING DATASET")
    print("="*70)
    
    print(f"\n📤 Uploading to: {repo_id}")
    print("   This may take a few moments...")
    
    try:
        # Convert pandas DataFrame to HuggingFace Dataset
        dataset = Dataset.from_pandas(df)
        
        # Upload to HuggingFace Hub
        dataset.push_to_hub(
            repo_id,
            private=False,
            commit_message="Upload combined financial dataset with text field for RAG"
        )
        
        print("\n" + "="*70)
        print("✅ UPLOAD SUCCESSFUL!")
        print("="*70)
        
        dataset_url = f"https://huggingface.co/datasets/{repo_id}"
        
        print(f"\n🎉 Your dataset is now live at:")
        print(f"   {dataset_url}")
        
        print(f"\n📋 Share this link with the dataset team:")
        print(f"   {dataset_url}")
        
        print(f"\n📊 Dataset summary:")
        print(f"   • Name: {repo_id}")
        print(f"   • Records: {len(df):,}")
        print(f"   • Sources: {df['dataset_source'].nunique()}")
        print(f"   • Features: {len(df.columns)} columns")
        print(f"   • Has 'text' field: ✅")
        
        print(f"\n📝 Next steps:")
        print(f"   1. Share the link with the dataset team")
        print(f"   2. They will set up the Weaviate instance")
        print(f"   3. They will provide you with Weaviate credentials")
        
        # Save the URL for reference
        with open("huggingface_dataset_url.txt", "w") as f:
            f.write(dataset_url)
        
        print(f"\n💾 Dataset URL saved to: huggingface_dataset_url.txt")
        
    except Exception as e:
        print(f"\n❌ Upload failed: {e}")
        import traceback
        traceback.print_exc()
        
        print(f"\n💡 Troubleshooting:")
        print(f"   • Make sure you're logged in: huggingface-cli login")
        print(f"   • Check your internet connection")
        print(f"   • Verify your token has write permissions")


if __name__ == "__main__":
    upload_combined_dataset()
