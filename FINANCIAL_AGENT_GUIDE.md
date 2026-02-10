# Financial News Agent - Build Guide

This guide walks through building a ReAct agent for financial news analysis using the Bloomberg Financial News dataset. It also supports the Yahoo Finance dataset (2017-2023), SP500 earnings transcripts, and a combined corpus using the same pipeline.

## Quick Start

```bash
# Run the complete workflow (100 articles for testing)
uv run --env-file .env python workflow.py full 100

# Run the workflow with Yahoo Finance data
uv run --env-file .env python workflow.py full 100 --dataset yahoo

# Run the workflow with SP500 earnings transcripts
uv run --env-file .env python workflow.py full 100 --dataset sp500

# Run the workflow with combined Bloomberg + Yahoo data
uv run --env-file .env python workflow.py full 100 --dataset combined

# Or run individual steps
uv run --env-file .env python workflow.py step1  # Load data
uv run --env-file .env python workflow.py step2  # Preprocess
uv run --env-file .env python workflow.py step3  # Upload to Weaviate
uv run --env-file .env python workflow.py step4  # Test agent

# Launch web interface
uv run --env-file .env gradio src/financial_news_agent.py
```

## Overview

**Dataset:** Bloomberg Financial News (danidanou/Bloomberg_Financial_News)
- 446,762 articles from 2006-2013
- Covers major financial events, market movements, and economic news

**Alternative Dataset:** Yahoo Finance Financial News (felixdrinkall/financial-news-dataset)
- 51,272 articles from 2017-2023
- Yahoo Finance articles with rich metadata

**Alternative Dataset:** SP500 Earnings Transcripts (kurry/sp500_earnings_transcripts)
- Earnings call transcripts for SP500 companies
- Useful for company-specific Q&A and guidance

**Combined Dataset:** Bloomberg + Yahoo Finance + SP500
- Merges all datasets into one corpus
- Adds a `dataset_source` column for traceability

**Architecture:**
1. **Data Loading** → Load dataset from HuggingFace
2. **Preprocessing** → Chunk text and generate embeddings
3. **Vector Storage** → Upload to Weaviate database
4. **ReAct Agent** → Search and analyze news

## Pipeline Steps

### Step 1: Load Bloomberg Dataset

```python
# Load dataset (with streaming for large data)
from src.utils.data.load_bloomberg_dataset import load_bloomberg_data

# Load sample for testing
df = load_bloomberg_data(limit=1000)

# Or load full dataset
df = load_bloomberg_data()  # All 446K articles
```

### Step 1b: Load Yahoo Finance Dataset

```python
from src.utils.data.load_financial_news_dataset import load_financial_news_data

# Download and load a sample
df = load_financial_news_data(limit=1000)
```

This loader downloads .xz files into `data/financial_news_dataset/` and normalizes
columns to `text`, `title`, `date`, `category`.

### Step 1c: Load SP500 Earnings Transcripts

```python
from src.utils.data.load_sp500_earnings_transcripts import load_sp500_earnings_transcripts

df = load_sp500_earnings_transcripts(limit=1000)
```

This loader streams a limited number of rows by default. To download the full split
locally as parquet, run:

```bash
uv run --env-file .env python -c "from src.utils.data.load_sp500_earnings_transcripts import download_sp500_earnings_transcripts; download_sp500_earnings_transcripts()"
```

### Step 1d: Load Combined Dataset

```bash
uv run --env-file .env python workflow.py step1 --dataset combined
```

**Key Features:**
- Streaming mode for large datasets
- Automatic fallback handling
- Column detection and exploration

### Step 2: Preprocess to Vectors

```python
# Generate chunks and embeddings
from src.utils.data.preprocess_to_vectors import FinancialNewsPreprocessor
import asyncio

async def preprocess():
    preprocessor = FinancialNewsPreprocessor(
        chunk_size=512,      # Max tokens per chunk
        chunk_overlap=128    # Overlap for context
    )
    
    processed_df = await preprocessor.preprocess_to_vectors(
        df,
        text_column="text",  # Adjust based on dataset structure
        metadata_columns=["date", "title", "category"],
        output_path="bloomberg_vectors.parquet"
    )
    
    return processed_df

processed_df = asyncio.run(preprocess())
```

**RAG Embeddings Logic:**
- **Chunking:** Splits long articles into manageable pieces (512 tokens)
- **Overlap:** 128 tokens overlap ensures context preservation
- **Embeddings:** Uses model from EMBEDDING_MODEL_NAME env var (default: @cf/baai/bge-m3)
- **Metadata:** Preserves doc_id, title, date, category for retrieval

**Note:** The embedding model is configured via environment variables:
- `EMBEDDING_MODEL_NAME`: Model to use (e.g., "@cf/baai/bge-m3")
- `EMBEDDING_API_KEY`: API key for embedding service
- `EMBEDDING_BASE_URL`: Base URL for embedding API

**Similar to Vector Institute's approach:**
- Document → Chunks → Embeddings → Vector DB
- See: [retrieval-augmented-generation](https://github.com/VectorInstitute/retrieval-augmented-generation/blob/main/implementations/document_search/document_search_langchain.ipynb)

### Step 3: Upload to Weaviate

```python
# Upload vectors to Weaviate
from src.utils.data.upload_to_weaviate import WeaviateUploader
import asyncio

async def upload():
    async with WeaviateUploader(collection_name="bloomberg_financial_news") as uploader:
        # Create collection
        await uploader.create_collection(delete_existing=True)
        
        # Upload data
        df = pd.read_parquet("bloomberg_vectors.parquet")
        await uploader.upload_dataframe(df, batch_size=100)
        
        # Verify
        stats = await uploader.verify_collection()
        print(stats)

asyncio.run(upload())
```

For Yahoo Finance, use:

```python
async with WeaviateUploader(collection_name="financial_news_yahoo") as uploader:
    await uploader.create_collection(delete_existing=True)
```

**Collection Schema:**
- `text`: Chunked article content
- `doc_id`: Original document identifier
- `chunk_index`: Position within document
- `title`, `date`, `category`: Metadata
- `vector`: Pre-computed embedding (1536-d)

### Step 4: Run the ReAct Agent

#### CLI Interface

```bash
# Run command-line demo
uv run --env-file .env python src/financial_news_agent.py cli
```

#### Web Interface (Gradio)

```bash
# Launch interactive web app
uv run --env-file .env gradio src/financial_news_agent.py
```

Access the Gradio app via the `gradio.live` URL printed in the terminal.

## ReAct Agent Structure

### Core Components

**1. Agent Instructions:**
```python
FINANCIAL_AGENT_INSTRUCTIONS = """
You are a financial news research assistant...
- Use search_financial_news tool to find relevant articles
- Cite specific articles and dates
- Provide balanced analysis from multiple sources
"""
```

**2. Search Tool:**
```python
@agents.function_tool
async def search_financial_news(keyword: str) -> str:
    """Search Bloomberg financial news archive.
    
    Args:
        keyword: Search query (companies, events, indicators)
    
    Returns:
        Relevant news excerpts
    """
    results = await knowledgebase.search_knowledgebase(keyword)
    return results
```

**3. Agent Loop (ReAct Pattern):**
```
User Query
    ↓
[REASON] Analyze question → Plan search
    ↓
[ACT] Execute search_financial_news(keyword)
    ↓
[OBSERVE] Review search results
    ↓
[REASON] Synthesize information → Need more data?
    ↓
[ACT] (Optional) Additional searches
    ↓
[RESPOND] Final answer with citations
```

### Example Interaction

**Query:** "What happened during the 2008 financial crisis?"

**Agent Reasoning:**
1. **Think:** Need to find articles about 2008 financial crisis
2. **Act:** `search_financial_news("2008 financial crisis")`
3. **Observe:** Found articles about Lehman Brothers, bailouts, market crashes
4. **Think:** Should get more specific information about key events
5. **Act:** `search_financial_news("Lehman Brothers collapse 2008")`
6. **Observe:** Detailed articles about September 2008 events
7. **Respond:** Synthesize timeline with citations

## Modifications You Can Try

### 1. Customize Chunking Strategy

```python
# Larger chunks for more context
preprocessor = FinancialNewsPreprocessor(
    chunk_size=1024,     # Double the tokens
    chunk_overlap=256    # More overlap
)
```

### 2. Different Embedding Models

```python
# Use larger embedding model
preprocessor = FinancialNewsPreprocessor(
    embedding_model="text-embedding-3-large"  # 3072 dimensions
)
```

### 3. Enhance Agent Instructions

```python
CUSTOM_INSTRUCTIONS = """
You are a financial analyst specializing in [specific area].
Focus on:
- Quantitative analysis
- Trend identification
- Risk assessment
...
"""
```

### 4. Add More Tools

```python
@agents.function_tool
async def get_company_mentions(company_name: str) -> dict:
    """Get all articles mentioning a specific company."""
    # Custom logic here
    ...

@agents.function_tool
async def analyze_sentiment(articles: list) -> str:
    """Analyze sentiment of articles."""
    # Sentiment analysis logic
    ...
```

### 5. Multi-Agent Architecture

```python
# Create specialized agents
researcher_agent = agents.Agent(
    name="News Researcher",
    instructions="Find relevant articles...",
    tools=[search_financial_news]
)

analyst_agent = agents.Agent(
    name="Financial Analyst",
    instructions="Analyze and synthesize findings...",
    tools=[analyze_sentiment, summarize_trends]
)

# Coordinate agents
# See: src/2_frameworks/2_multi_agent/
```

## Environment Setup

Required variables in `.env`:

```bash
# OpenAI API (or compatible)
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/

# Weaviate Vector Database
WEAVIATE_API_KEY=your_weaviate_key
WEAVIATE_HTTP_HOST=your-cluster.weaviate.cloud
WEAVIATE_GRPC_HOST=grpc-your-cluster.weaviate.cloud

# Embeddings (for vectorization)
EMBEDDING_API_KEY=your_embedding_key
EMBEDDING_BASE_URL=https://api.cloudflare.com/client/v4/accounts/YOUR_ID/ai/run
EMBEDDING_MODEL_NAME=@cf/baai/bge-m3

# Optional: Langfuse for tracing
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

## Testing

```bash
# Test Weaviate connection
uv run --env-file .env pytest -sv tests/tool_tests/test_weaviate.py

# Test full integration
uv run --env-file .env pytest -sv tests/tool_tests/test_integration.py
```

## Resources

- **Agent Bootcamp Examples:** [src/1_basics](../1_basics), [src/2_frameworks](../2_frameworks)
- **Vector Institute RAG:** [retrieval-augmented-generation](https://github.com/VectorInstitute/retrieval-augmented-generation)
- **Dataset:** [danidanou/Bloomberg_Financial_News](https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News)
- **OpenAI Agents SDK:** [openai/swarm](https://github.com/openai/swarm)

## Next Steps

1. ✅ Explore existing examples
2. ✅ Load Bloomberg dataset (D37/D38/D39)
3. ✅ Preprocess into vectors
4. ✅ Define ReAct agent structure

**During the meeting:**
- Run preprocessing pipeline on D37 and D39
- Test agent with real queries
- Refine search and reasoning strategies
- Evaluate performance on financial questions

## Files Created

- [workflow.py](workflow.py) - **Complete pipeline script**
- [load_bloomberg_dataset.py](src/utils/data/load_bloomberg_dataset.py) - Dataset loading
- [preprocess_to_vectors.py](src/utils/data/preprocess_to_vectors.py) - Chunking & embeddings
- [upload_to_weaviate.py](src/utils/data/upload_to_weaviate.py) - Vector storage
- [financial_news_agent.py](src/financial_news_agent.py) - ReAct agent implementation

## Summary: What We Built

### ✅ Completed Tasks

1. **Explored Agent Examples**
   - Reviewed basic ReAct implementation ([1_basics/1_react_rag](src/1_basics/1_react_rag))
   - Studied OpenAI SDK version ([2_frameworks/1_react_rag](src/2_frameworks/1_react_rag))
   - Understood agent loop: Reason → Act → Observe → Respond

2. **Dataset Loading (D37/D38/D39 → Bloomberg Financial News)**
   - Created `load_bloomberg_dataset.py` with streaming support
   - Handles 446K+ articles from HuggingFace
   - Automatic column detection and exploration

3. **Embeddings Preprocessing**
   - Implemented `preprocess_to_vectors.py` with RAG embeddings logic
   - Chunking strategy: 512 tokens with 128 overlap
   - Uses OpenAI embeddings (text-embedding-3-small)
   - Similar approach to Vector Institute's RAG bootcamp

4. **Vector Storage Integration**
   - Created `upload_to_weaviate.py` for batch uploads
   - Custom collection schema for financial news
   - Efficient batch processing (100 objects/batch)

5. **ReAct Agent Structure**
   - Built `financial_news_agent.py` with full ReAct loop
   - Custom `search_financial_news` tool
   - Domain-specific instructions for financial analysis
   - Both CLI and Gradio web interfaces

### 🎯 Meeting Objectives

**Pre-processing D37 and D39 into vectors:**
```bash
# Process Bloomberg dataset
python workflow.py full 1000  # Test with 1000 articles
python workflow.py full       # Full dataset (446K articles)
```

**Define the agent ReAct loop structure:**
```
User: "What happened during the 2008 financial crisis?"
  ↓
Agent REASONS: Need to search for 2008 financial crisis articles
  ↓
Agent ACTS: search_financial_news("2008 financial crisis")
  ↓
Agent OBSERVES: Found articles about Lehman, bailouts, crashes
  ↓
Agent REASONS: Need more specific information
  ↓
Agent ACTS: search_financial_news("Lehman Brothers collapse")
  ↓
Agent OBSERVES: Detailed September 2008 timeline
  ↓
Agent RESPONDS: Synthesizes comprehensive answer with citations
```

### 📊 Architecture Diagram

```
Bloomberg Dataset (HuggingFace)
         ↓
[load_bloomberg_dataset.py]
         ↓
    Raw Articles
         ↓
[preprocess_to_vectors.py]
    • Chunk text (512 tokens)
    • Generate embeddings
    • Preserve metadata
         ↓
bloomberg_vectors.parquet
         ↓
[upload_to_weaviate.py]
         ↓
Weaviate Vector DB
    Collection: bloomberg_financial_news
         ↓
[financial_news_agent.py]
    ReAct Agent Loop:
    • Reason about query
    • Search knowledge base
    • Synthesize answer
         ↓
    User Interface
    • CLI
    • Gradio Web App
```
