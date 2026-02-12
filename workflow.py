"""
Complete workflow script for Financial News Agent setup.

This script demonstrates the full pipeline:
1. Load Bloomberg dataset
2. Preprocess to vectors
3. Upload to Weaviate
4. Run agent queries

Run this step-by-step or use individual functions as needed.
"""

import asyncio
import logging
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv

# Ensure environment is loaded
load_dotenv(verbose=True)
logging.basicConfig(level=logging.INFO)


# ============================================================================
# STEP 1: Load Dataset
# ============================================================================

def step1_load_dataset(
    limit: int | None = 100,
    use_sample_data: bool = False,
    dataset_source: Literal["bloomberg", "yahoo", "sp500", "stock_market", "combined"] = "bloomberg",
):
    """Load a financial news dataset.
    
    Args:
        limit: Number of articles to load (None for all ~446K)
        use_sample_data: If True, generate synthetic sample data instead
    
    Returns:
        DataFrame with articles
    """
    print("\n" + "="*70)
    print("STEP 1: LOADING DATASET")
    print("="*70)
    
    if use_sample_data:
        print("Using sample synthetic data for testing...")
        from src.utils.data.generate_sample_data import generate_sample_financial_news
        df = generate_sample_financial_news(num_articles=limit or 100)
        print(f"\nGenerated {len(df)} sample articles")
        print(f"Columns: {df.columns.tolist()}")
        
        if len(df) > 0:
            print("\nSample record:")
            print(df.iloc[0])
        
        return df
    
    try:
        if dataset_source == "bloomberg":
            from src.utils.data.load_bloomberg_dataset import load_bloomberg_data

            df = load_bloomberg_data(limit=limit)
        elif dataset_source == "yahoo":
            from src.utils.data.load_financial_news_dataset import (
                load_financial_news_data,
            )

            df = load_financial_news_data(limit=limit)
        elif dataset_source == "sp500":
            from src.utils.data.load_sp500_earnings_transcripts import (
                load_sp500_earnings_transcripts,
            )

            df = load_sp500_earnings_transcripts(limit=limit)
        elif dataset_source == "stock_market":
            from src.utils.data.load_stock_market_dataset import (
                load_stock_market_data,
            )

            df = load_stock_market_data(limit=limit)
        elif dataset_source == "combined":
            from src.utils.data.load_bloomberg_dataset import load_bloomberg_data
            from src.utils.data.load_financial_news_dataset import (
                load_financial_news_data,
            )
            from src.utils.data.load_sp500_earnings_transcripts import (
                load_sp500_earnings_transcripts,
            )

            bloomberg_df = load_bloomberg_data(limit=limit)
            bloomberg_df = bloomberg_df.copy()
            bloomberg_df["dataset_source"] = "bloomberg"

            yahoo_df = load_financial_news_data(limit=limit)
            yahoo_df = yahoo_df.copy()
            yahoo_df["dataset_source"] = "yahoo"

            sp500_df = load_sp500_earnings_transcripts(limit=limit)
            sp500_df = sp500_df.copy()
            sp500_df["dataset_source"] = "sp500_earnings"

            from src.utils.data.load_stock_market_dataset import (
                load_stock_market_data,
            )

            stock_df = load_stock_market_data(limit=limit)
            stock_df = stock_df.copy()
            stock_df["dataset_source"] = "stock_market"

            df = pd.concat([bloomberg_df, yahoo_df, sp500_df, stock_df], ignore_index=True)
        else:
            raise ValueError(f"Unsupported dataset source: {dataset_source}")
        print(f"\nLoaded {len(df)} articles")
        print(f"Columns: {df.columns.tolist()}")
        
        # Show sample
        if len(df) > 0:
            print("\nSample record:")
            print(df.iloc[0])
        
        return df
    
    except Exception as e:
        dataset_name = {
            "bloomberg": "Bloomberg",
            "yahoo": "Yahoo Finance",
            "sp500": "SP500 Earnings Transcripts",
            "stock_market": "Kaggle Stock Market Dataset",
            "combined": "Combined (Bloomberg + Yahoo + SP500 + Stock Market)",
        }.get(dataset_source, dataset_source)
        print(f"\n{'!'*70}")
        print(f"ERROR: Unable to load {dataset_name} dataset")
        print(f"{'!'*70}")
        print(f"Error: {e}")
        if dataset_source == "bloomberg":
            print("\nThe Bloomberg dataset has known compression issues.")
        elif dataset_source == "yahoo":
            print("\nThe Yahoo Finance dataset requires .xz files to be downloaded.")
        elif dataset_source == "sp500":
            print("\nThe SP500 dataset is loaded from HuggingFace.")
        elif dataset_source == "stock_market":
            print("\nThe Stock Market dataset requires download from Kaggle.")
            print("See src/utils/data/load_stock_market_dataset.py for details.")
        else:
            print("\nAll datasets must be available to build a combined corpus.")
        print("\nOPTIONS:")
        print("1. Use sample data for testing:")
        print("   python workflow.py full 100 --sample")
        print("2. Use a different financial news dataset")
        print("3. Manually download and provide local parquet file")
        print(f"{'!'*70}")
        raise


# ============================================================================
# STEP 2: Preprocess to Vectors
# ============================================================================

async def step2_preprocess(
    df: pd.DataFrame,
    output_path: str = "bloomberg_vectors.parquet",
    batch_size: int = 100,
):
    """Chunk text and generate embeddings.
    
    Args:
        df: Input dataframe
        output_path: Where to save processed data
    
    Returns:
        DataFrame with chunks and embeddings
    """
    print("\n" + "="*70)
    print("STEP 2: PREPROCESSING TO VECTORS")
    print("="*70)
    
    from src.utils.data.preprocess_to_vectors import FinancialNewsPreprocessor
    
    # Preprocessor uses embedding config from environment variables
    preprocessor = FinancialNewsPreprocessor(
        chunk_size=512,
        chunk_overlap=128
    )
    
    # Detect text column
    text_column = None
    for col in ['text', 'content', 'article', 'body', 'maintext']:
        if col in df.columns:
            text_column = col
            break
    
    if text_column is None:
        raise ValueError(f"No text column found. Available: {df.columns.tolist()}")
    
    print(f"Using '{text_column}' as text column")
    
    # Detect metadata columns
    metadata_cols = []
    for col in [
        'date',
        'title',
        'category',
        'author',
        'authors',
        'source_domain',
        'news_outlet',
        'url',
        'mentioned_companies',
        'ticker',
        'company',
        'quarter',
        'year',
        'fiscal_year',
        'fiscal_quarter',
        'dataset_source',
    ]:
        if col in df.columns:
            metadata_cols.append(col)
    
    print(f"Metadata columns: {metadata_cols}")
    
    # Process
    processed_df = await preprocessor.preprocess_to_vectors(
        df,
        text_column=text_column,
        metadata_columns=metadata_cols if metadata_cols else None,
        output_path=output_path,
        batch_size=batch_size,
    )
    
    print(f"\nProcessed {len(processed_df)} chunks")
    print(f"Saved to: {output_path}")
    
    return processed_df


# ============================================================================
# STEP 3: Upload to Weaviate
# ============================================================================

async def step3_upload(
    data_path: str = "bloomberg_vectors.parquet",
    collection_name: str = "bloomberg_financial_news",
    delete_existing: bool = True,
    metadata_fields: list[str] | None = None,
    collection_description: str | None = None,
):
    """Upload preprocessed data to Weaviate.
    
    Args:
        data_path: Path to processed parquet file
        collection_name: Weaviate collection name
        delete_existing: Whether to delete existing collection
    """
    print("\n" + "="*70)
    print("STEP 3: UPLOADING TO WEAVIATE")
    print("="*70)
    
    from src.utils.data.upload_to_weaviate import WeaviateUploader
    
    # Load processed data
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} chunks from {data_path}")
    
    try:
        # Upload
        async with WeaviateUploader(
            collection_name=collection_name,
            metadata_fields=metadata_fields,
            collection_description=collection_description,
        ) as uploader:
            # Create collection
            await uploader.create_collection(delete_existing=delete_existing)
            
            # Upload data
            await uploader.upload_dataframe(df, batch_size=100)
            
            # Verify
            stats = await uploader.verify_collection()
            
            print("\nUpload complete!")
            print(f"Collection: {stats['collection_name']}")
            print(f"Total objects: {stats['total_objects']}")
    
    except Exception as e:
        if "InsufficientPermissionsError" in str(type(e).__name__) or "403" in str(e):
            print("\n" + "!"*70)
            print("WEAVIATE PERMISSIONS ERROR")
            print("!"*70)
            print("Your Weaviate account doesn't have permissions to create collections.")
            print("\nYou can still:")
            print("1. Use the existing Wikipedia collection for agent testing")
            print("2. Save the preprocessed data for later use")
            print(f"3. The data is saved in: {data_path}")
            print("\nSkipping Weaviate upload and continuing with agent testing...")
            print("!"*70)
        else:
            raise


# ============================================================================
# STEP 4: Test Agent
# ============================================================================

async def step4_test_agent(queries: list[str] | None = None):
    """Test the financial news agent.
    
    Args:
        queries: List of test queries
    """
    print("\n" + "="*70)
    print("STEP 4: TESTING AGENT")
    print("="*70)
    print("NOTE: Using existing Wikipedia collection (enwiki_20250520)")
    print("      Financial news collection requires admin permissions")
    print("="*70)
    
    # Use the basic ReAct agent with Wikipedia instead
    from src.utils.client_manager import AsyncClientManager
    import agents
    
    # Disable tracing for test
    agents.set_tracing_disabled(disabled=True)
    
    # Default test queries for Wikipedia
    if queries is None:
        queries = [
            "What is Toronto known for?",
            "Tell me about artificial intelligence",
        ]
    
    # Initialize client manager (uses Wikipedia collection)
    client_manager = AsyncClientManager()
    
    try:
        for i, query in enumerate(queries, 1):
            print(f"\n{'='*70}")
            print(f"Query {i}: {query}")
            print(f"{'='*70}\n")
            
            # Use Wikipedia knowledge base
            results = await client_manager.knowledgebase.search_knowledgebase(query)
            
            print(f"Found {len(results)} results:")
            for j, result in enumerate(results[:2], 1):
                print(f"\n{j}. {result.source.title}")
                if result.source.section:
                    print(f"   Section: {result.source.section}")
                print(f"   {result.highlight.text[0][:200]}...")
    
    finally:
        await client_manager.close()
    
    print("\n" + "="*70)
    print("AGENT TEST COMPLETE")
    print("="*70)
    print("\nTo test with financial news:")
    print("1. Get Weaviate admin permissions to create collections")
    print("2. Or use a local Weaviate instance")
    print("3. Preprocessed data is saved in bloomberg_vectors.parquet")


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

async def run_full_pipeline(
    num_articles: int = 100,
    skip_steps: list[int] | None = None,
    use_sample_data: bool = False,
    dataset_source: Literal["bloomberg", "yahoo", "sp500", "combined"] = "bloomberg",
):
    """Run the complete pipeline.
    
    Args:
        num_articles: Number of articles to process (use smaller for testing)
        skip_steps: List of step numbers to skip (e.g., [1, 2] to skip loading/preprocessing)
        use_sample_data: Use synthetic sample data instead of Bloomberg dataset
    """
    skip_steps = skip_steps or []
    
    print("\n" + "="*70)
    print("FINANCIAL NEWS AGENT - COMPLETE WORKFLOW")
    print("="*70)
    print(f"Processing {num_articles} articles")
    print(f"Using sample data: {use_sample_data}")
    print(f"Skipping steps: {skip_steps if skip_steps else 'None'}")
    
    # Step 1: Load
    if 1 not in skip_steps:
        df = step1_load_dataset(
            limit=num_articles,
            use_sample_data=use_sample_data,
            dataset_source=dataset_source,
        )
    else:
        print("\nSkipping Step 1 (loading)")
        df = None
    
    # Step 2: Preprocess
    output_path = "bloomberg_vectors.parquet"
    collection_name = "bloomberg_financial_news"
    metadata_fields = None
    collection_description = None
    batch_size = 100
    batch_size = 100

    if dataset_source == "yahoo":
        output_path = "financial_news_vectors.parquet"
        collection_name = "financial_news_yahoo"
        metadata_fields = [
            "title",
            "date",
            "category",
            "source_domain",
            "news_outlet",
            "url",
            "mentioned_companies",
        ]
        collection_description = "Yahoo Finance news articles (2017-2023)"
        batch_size = 25
    elif dataset_source == "sp500":
        output_path = "sp500_earnings_vectors.parquet"
        collection_name = "sp500_earnings_transcripts"
        metadata_fields = [
            "title",
            "date",
            "category",
            "ticker",
            "company",
            "quarter",
            "year",
            "dataset_source",
        ]
        collection_description = "SP500 earnings call transcripts"
        batch_size = 25
    elif dataset_source == "stock_market":
        output_path = "stock_market_vectors.parquet"
        collection_name = "stock_market_data"
        metadata_fields = [
            "title",
            "date",
            "category",
            "ticker",
        ]
        collection_description = "S&P 500 daily stock prices from Kaggle"
        batch_size = 25
    elif dataset_source == "combined":
        output_path = "financial_news_combined_vectors.parquet"
        collection_name = "financial_news_combined"
        metadata_fields = [
            "title",
            "date",
            "category",
            "source_domain",
            "news_outlet",
            "url",
            "mentioned_companies",
            "ticker",
            "company",
            "quarter",
            "year",
            "dataset_source",
        ]
        collection_description = (
            "Combined Bloomberg (2006-2013) + Yahoo Finance (2017-2023) + "
            "SP500 earnings transcripts + Stock Market data"
        )
        batch_size = 25

    if 2 not in skip_steps:
        if df is None:
            raise ValueError("Cannot preprocess without data. Remove step 1 from skip_steps.")
        processed_df = await step2_preprocess(
            df,
            output_path=output_path,
            batch_size=batch_size,
        )
    else:
        print("\nSkipping Step 2 (preprocessing)")
    
    # Step 3: Upload
    if 3 not in skip_steps:
        await step3_upload(
            data_path=output_path,
            collection_name=collection_name,
            metadata_fields=metadata_fields,
            collection_description=collection_description,
        )
    else:
        print("\nSkipping Step 3 (upload)")
    
    # Step 4: Test
    if 4 not in skip_steps:
        await step4_test_agent()
    else:
        print("\nSkipping Step 4 (testing)")
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("1. Run the Gradio app: uv run --env-file .env gradio src/financial_news_agent.py")
    print("2. Or use CLI: uv run --env-file .env python src/financial_news_agent.py cli")


# ============================================================================
# INDIVIDUAL STEP RUNNERS
# ============================================================================

async def run_step(step_num: int, dataset_source: Literal["bloomberg", "yahoo", "sp500", "combined"]):
    """Run a single step of the pipeline.
    
    Args:
        step_num: Step number (1-4)
    """
    output_path = "bloomberg_vectors.parquet"
    collection_name = "bloomberg_financial_news"
    metadata_fields = None
    collection_description = None

    if dataset_source == "yahoo":
        output_path = "financial_news_vectors.parquet"
        collection_name = "financial_news_yahoo"
        metadata_fields = [
            "title",
            "date",
            "category",
            "source_domain",
            "news_outlet",
            "url",
            "mentioned_companies",
        ]
        collection_description = "Yahoo Finance news articles (2017-2023)"
        batch_size = 25
    elif dataset_source == "sp500":
        output_path = "sp500_earnings_vectors.parquet"
        collection_name = "sp500_earnings_transcripts"
        metadata_fields = [
            "title",
            "date",
            "category",
            "ticker",
            "company",
            "quarter",
            "year",
            "dataset_source",
        ]
        collection_description = "SP500 earnings call transcripts"
        batch_size = 25
    elif dataset_source == "combined":
        output_path = "financial_news_combined_vectors.parquet"
        collection_name = "financial_news_combined"
        metadata_fields = [
            "title",
            "date",
            "category",
            "source_domain",
            "news_outlet",
            "url",
            "mentioned_companies",
            "ticker",
            "company",
            "quarter",
            "year",
            "dataset_source",
        ]
        collection_description = (
            "Combined Bloomberg (2006-2013) + Yahoo Finance (2017-2023) + "
            "SP500 earnings transcripts"
        )
        batch_size = 25

    if step_num == 1:
        step1_load_dataset(limit=100, dataset_source=dataset_source)
    elif step_num == 2:
        # Need to load data first
        df = step1_load_dataset(limit=100, dataset_source=dataset_source)
        await step2_preprocess(
            df,
            output_path=output_path,
            batch_size=batch_size,
        )
    elif step_num == 3:
        await step3_upload(
            data_path=output_path,
            collection_name=collection_name,
            metadata_fields=metadata_fields,
            collection_description=collection_description,
        )
    elif step_num == 4:
        await step4_test_agent()
    else:
        print(f"Invalid step number: {step_num}. Choose 1-4.")


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def _parse_dataset_arg(args: list[str]) -> Literal["bloomberg", "yahoo", "sp500", "stock_market", "combined"]:
    if "--dataset" in args:
        idx = args.index("--dataset")
        if idx + 1 < len(args):
            value = args[idx + 1].lower()
            if value in {"bloomberg", "yahoo", "sp500", "stock_market", "combined"}:
                return value  # type: ignore[return-value]
    if "--yahoo" in args:
        return "yahoo"
    if "--sp500" in args:
        return "sp500"
    if "--stock-market" in args or "--stock_market" in args:
        return "stock_market"
    if "--combined" in args:
        return "combined"
    return "bloomberg"


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        dataset_source = _parse_dataset_arg(sys.argv)
        
        if command == "step1":
            step1_load_dataset(limit=100, dataset_source=dataset_source)
        
        elif command == "step2":
            df = step1_load_dataset(limit=100, dataset_source=dataset_source)
            output_path = (
                "financial_news_vectors.parquet"
                if dataset_source == "yahoo"
                else "bloomberg_vectors.parquet"
            )
            if dataset_source == "combined":
                output_path = "financial_news_combined_vectors.parquet"
            if dataset_source == "sp500":
                output_path = "sp500_earnings_vectors.parquet"
            if dataset_source == "stock_market":
                output_path = "stock_market_vectors.parquet"

            batch_size = 25 if dataset_source in {"yahoo", "sp500", "stock_market", "combined"} else 100
            asyncio.run(
                step2_preprocess(
                    df,
                    output_path=output_path,
                    batch_size=batch_size,
                )
            )
        
        elif command == "step3":
            output_path = (
                "financial_news_vectors.parquet"
                if dataset_source == "yahoo"
                else "bloomberg_vectors.parquet"
            )
            if dataset_source == "combined":
                output_path = "financial_news_combined_vectors.parquet"
            if dataset_source == "sp500":
                output_path = "sp500_earnings_vectors.parquet"
            if dataset_source == "stock_market":
                output_path = "stock_market_vectors.parquet"

            collection_name = (
                "financial_news_yahoo"
                if dataset_source == "yahoo"
                else "bloomberg_financial_news"
            )
            metadata_fields = None
            collection_description = None
            if dataset_source == "yahoo":
                metadata_fields = [
                    "title",
                    "date",
                    "category",
                    "source_domain",
                    "news_outlet",
                    "url",
                    "mentioned_companies",
                ]
                collection_description = "Yahoo Finance news articles (2017-2023)"
            elif dataset_source == "sp500":
                collection_name = "sp500_earnings_transcripts"
                metadata_fields = [
                    "title",
                    "date",
                    "category",
                    "ticker",
                    "company",
                    "quarter",
                    "year",
                    "dataset_source",
                ]
                collection_description = "SP500 earnings call transcripts"
            elif dataset_source == "stock_market":
                collection_name = "stock_market_data"
                metadata_fields = [
                    "title",
                    "date",
                    "category",
                    "ticker",
                    "dataset_source",
                ]
                collection_description = "S&P 500 daily stock prices from Kaggle"
            elif dataset_source == "combined":
                collection_name = "financial_news_combined"
                metadata_fields = [
                    "title",
                    "date",
                    "category",
                    "source_domain",
                    "news_outlet",
                    "url",
                    "mentioned_companies",
                    "ticker",
                    "company",
                    "quarter",
                    "year",
                    "dataset_source",
                ]
                collection_description = (
                    "Combined Bloomberg (2006-2013) + Yahoo Finance (2017-2023) + "
                    "SP500 earnings transcripts + Stock Market data"
                )

            asyncio.run(
                step3_upload(
                    data_path=output_path,
                    collection_name=collection_name,
                    metadata_fields=metadata_fields,
                    collection_description=collection_description,
                )
            )
        
        elif command == "step4":
            asyncio.run(step4_test_agent())
        
        elif command == "full":
            # Run full pipeline with limited data
            num = int(sys.argv[2]) if len(sys.argv) > 2 else 100
            use_sample = "--sample" in sys.argv or "-s" in sys.argv
            asyncio.run(
                run_full_pipeline(
                    num_articles=num,
                    use_sample_data=use_sample,
                    dataset_source=dataset_source,
                )
            )
        
        elif command == "sample":
            # Generate sample data
            from src.utils.data.generate_sample_data import save_sample_data
            num = int(sys.argv[2]) if len(sys.argv) > 2 else 100
            save_sample_data(num_articles=num)
        
        else:
            print("Usage:")
            print("  python workflow.py step1      # Load dataset")
            print("  python workflow.py step2      # Preprocess to vectors")
            print("  python workflow.py step3      # Upload to Weaviate")
            print("  python workflow.py step4      # Test agent")
            print("  python workflow.py full [N]   # Run full pipeline with N articles")
            print("  python workflow.py full [N] --dataset yahoo")
            print("  python workflow.py full [N] --dataset sp500")
            print("  python workflow.py full [N] --dataset stock_market")
            print("  python workflow.py full [N] --dataset combined")
    
    else:
        # Interactive mode
        print("Financial News Agent - Workflow Script")
        print("="*70)
        print("\nAvailable commands:")
        print("  python workflow.py step1        # Load dataset")
        print("  python workflow.py step2        # Preprocess to vectors")
        print("  python workflow.py step3        # Upload to Weaviate")
        print("  python workflow.py step4        # Test agent")
        print("  python workflow.py full [N]     # Run full pipeline")
        print("  python workflow.py full N --sample  # Use sample data")
        print("  python workflow.py full [N] --dataset yahoo")
        print("  python workflow.py full [N] --dataset sp500")
        print("  python workflow.py full [N] --dataset stock_market")
        print("  python workflow.py full [N] --dataset combined")
        print("  python workflow.py sample [N]   # Generate sample data only")
        print("\nOr import functions in Python:")
        print("  from workflow import step1_load_dataset, step2_preprocess, ...")
