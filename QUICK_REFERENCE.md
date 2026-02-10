# Financial News Agent - Quick Reference

## 🚀 Quick Commands

```bash
# Complete workflow with SAMPLE data (recommended for testing)
uv run --env-file .env python workflow.py full 100 --sample

# Try with real Bloomberg dataset (may have loading issues)
uv run --env-file .env python workflow.py full 100

# Use Yahoo Finance dataset (2017-2023)
uv run --env-file .env python workflow.py full 100 --dataset yahoo

# Use SP500 earnings transcripts
uv run --env-file .env python workflow.py full 100 --dataset sp500

# Use combined dataset (Bloomberg + Yahoo Finance)
uv run --env-file .env python workflow.py full 100 --dataset combined

# Generate sample data only
uv run --env-file .env python workflow.py sample 100

# Individual steps
uv run --env-file .env python workflow.py step1  # Load
uv run --env-file .env python workflow.py step2  # Preprocess  
uv run --env-file .env python workflow.py step3  # Upload
uv run --env-file .env python workflow.py step4  # Test

# Individual steps with Yahoo dataset
uv run --env-file .env python workflow.py step1 --dataset yahoo
uv run --env-file .env python workflow.py step2 --dataset yahoo
uv run --env-file .env python workflow.py step3 --dataset yahoo

# Individual steps with SP500 dataset
uv run --env-file .env python workflow.py step1 --dataset sp500
uv run --env-file .env python workflow.py step2 --dataset sp500
uv run --env-file .env python workflow.py step3 --dataset sp500

# Individual steps with combined dataset
uv run --env-file .env python workflow.py step1 --dataset combined
uv run --env-file .env python workflow.py step2 --dataset combined
uv run --env-file .env python workflow.py step3 --dataset combined

# Launch web interface
uv run --env-file .env gradio src/financial_news_agent.py

# CLI demo
uv run --env-file .env python src/financial_news_agent.py cli
```

## 📁 Key Files

| File | Purpose |
|------|---------|
| `workflow.py` | Complete automation script |
| `src/financial_news_agent.py` | ReAct agent implementation |
| `src/utils/data/load_bloomberg_dataset.py` | Dataset loading |
| `src/utils/data/preprocess_to_vectors.py` | Chunking & embeddings |
| `src/utils/data/upload_to_weaviate.py` | Vector DB upload |
| `FINANCIAL_AGENT_GUIDE.md` | Full documentation |

## 🎯 Dataset Info

- **Bloomberg Financial News:** danidanou/Bloomberg_Financial_News (2006-2013)
- **Yahoo Finance Financial News:** felixdrinkall/financial-news-dataset (2017-2023)
- **SP500 Earnings Transcripts:** kurry/sp500_earnings_transcripts
- **Combined:** Bloomberg + Yahoo Finance + SP500

## 🔧 Python API

```python
# Load dataset
from src.utils.data.load_bloomberg_dataset import load_bloomberg_data
df = load_bloomberg_data(limit=1000)

# Load Yahoo Finance dataset
from src.utils.data.load_financial_news_dataset import load_financial_news_data
df = load_financial_news_data(limit=1000)

# Load SP500 earnings transcripts
from src.utils.data.load_sp500_earnings_transcripts import load_sp500_earnings_transcripts
df = load_sp500_earnings_transcripts(limit=1000)

# Preprocess
from src.utils.data.preprocess_to_vectors import FinancialNewsPreprocessor
preprocessor = FinancialNewsPreprocessor()
processed = await preprocessor.preprocess_to_vectors(df)

# Upload
from src.utils.data.upload_to_weaviate import WeaviateUploader
async with WeaviateUploader() as uploader:
    await uploader.create_collection()
    await uploader.upload_dataframe(processed)

# Use agent
from src.financial_news_agent import FinancialNewsAgent
agent = FinancialNewsAgent()
response = await agent.run_query("Your question here")
```

## 🔄 ReAct Loop

```
Query → REASON → ACT (search) → OBSERVE → REASON → ACT → ... → RESPOND
```

## 📊 Pipeline

```
HuggingFace → Load → Chunk → Embed → Weaviate → Agent → User
```

## ⚙️ Configuration

**Chunk size:** 512 tokens  
**Overlap:** 128 tokens  
**Embeddings:** Configured via EMBEDDING_MODEL_NAME env var  
**Vector DB:** Weaviate  
**Model:** gemini-2.5-flash (configurable)

## 🧪 Example Queries

- "What happened during the 2008 financial crisis?"
- "How did Apple perform from 2006-2013?"
- "Tell me about Federal Reserve policy decisions"
- "What were major events in the European debt crisis?"

## 📚 References

- [Full Guide](FINANCIAL_AGENT_GUIDE.md)
- [Agent Examples](src/2_frameworks/1_react_rag/)
- [Vector Institute RAG](https://github.com/VectorInstitute/retrieval-augmented-generation)
