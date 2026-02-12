"""Preprocess financial news datasets into vector embeddings.

This script demonstrates the RAG embeddings logic similar to:
https://github.com/VectorInstitute/retrieval-augmented-generation/blob/main/implementations/document_search/document_search_langchain.ipynb

Steps:
1. Load dataset (Bloomberg Financial News or similar)
2. Chunk text into manageable pieces
3. Generate embeddings using OpenAI or other embedding models
4. Store in vector database (Weaviate)
"""

import os
from typing import Literal

import pandas as pd
from datasets import load_dataset
from openai import AsyncOpenAI
from tqdm import tqdm
from transformers import AutoTokenizer

from src.utils.data.load_bloomberg_dataset import load_bloomberg_data


class FinancialNewsPreprocessor:
    """Preprocessor for financial news datasets to vector embeddings."""
    
    def __init__(
        self,
        embedding_model: str | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
    ):
        """Initialize the preprocessor.
        
        Args:
            embedding_model: Embedding model to use (defaults to env config)
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Number of overlapping tokens between chunks
        """
        # Use embedding-specific configuration from environment
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL_NAME", "@cf/baai/bge-m3")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        
        # Use separate embedding API configuration
        self.openai_client = AsyncOpenAI(
            api_key=os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("EMBEDDING_BASE_URL")
        )
    
    def chunk_text(self, text: str, metadata: dict | None = None) -> list[dict]:
        """Chunk a single text document into smaller pieces.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
        
        Returns:
            List of chunks with metadata
        """
        # Encode text to tokens
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(tokens):
            # Get chunk of tokens
            end_idx = min(start_idx + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start_idx:end_idx]
            
            # Decode back to text
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            
            # Create chunk with metadata
            chunk = {
                "text": chunk_text,
                "chunk_index": len(chunks),
                "start_token": start_idx,
                "end_token": end_idx,
            }
            
            # Add original metadata if provided
            if metadata:
                chunk.update(metadata)
            
            chunks.append(chunk)
            
            # Move to next chunk with overlap
            start_idx += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def chunk_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        metadata_columns: list[str] | None = None
    ) -> pd.DataFrame:
        """Chunk all documents in a dataframe.
        
        Args:
            df: DataFrame with documents
            text_column: Name of column containing text
            metadata_columns: Columns to preserve as metadata
        
        Returns:
            DataFrame with chunked documents
        """
        all_chunks = []
        
        print(f"Chunking {len(df)} documents...")
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            # Prepare metadata
            metadata = {"doc_id": idx}
            if metadata_columns:
                for col in metadata_columns:
                    if col in row:
                        metadata[col] = row[col]
            
            # Chunk the text
            chunks = self.chunk_text(row[text_column], metadata)
            all_chunks.extend(chunks)
        
        print(f"Created {len(all_chunks)} chunks from {len(df)} documents")
        return pd.DataFrame(all_chunks)
    
    async def generate_embeddings(
        self,
        texts: list[str],
        batch_size: int = 100
    ) -> list[list[float]]:
        """Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to embed in each API call
        
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        
        print(f"Generating embeddings for {len(texts)} texts...")
        for i in tqdm(range(0, len(texts), batch_size)):
            batch = texts[i:i + batch_size]
            
            # Call OpenAI embeddings API
            response = await self.openai_client.embeddings.create(
                model=self.embedding_model,
                input=batch
            )
            
            # Extract embeddings
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    async def preprocess_to_vectors(
        self,
        df: pd.DataFrame,
        text_column: str = "text",
        metadata_columns: list[str] | None = None,
        output_path: str | None = None,
        batch_size: int = 100,
    ) -> pd.DataFrame:
        """Complete preprocessing pipeline: chunk + embed.
        
        Args:
            df: Input dataframe
            text_column: Column containing text to process
            metadata_columns: Columns to preserve as metadata
            output_path: Optional path to save processed data
        
        Returns:
            DataFrame with chunks and embeddings
        """
        # Step 1: Chunk the documents
        chunked_df = self.chunk_dataframe(df, text_column, metadata_columns)
        
        # Step 2: Generate embeddings
        embeddings = await self.generate_embeddings(
            chunked_df["text"].tolist(),
            batch_size=batch_size,
        )
        chunked_df["embedding"] = embeddings
        
        # Step 3: Save if requested
        if output_path:
            print(f"Saving to {output_path}...")
            chunked_df.to_parquet(output_path, index=False)
            print(f"Saved {len(chunked_df)} chunks with embeddings")
        
        return chunked_df


async def main():
    """Example: Preprocess Bloomberg dataset."""
    from dotenv import load_dotenv
    load_dotenv()
    
    # Load Bloomberg dataset (limited sample for testing)
    print("Loading Bloomberg Financial News dataset...")
    df = load_bloomberg_data(limit=100)  # Start with 100 articles for testing
    
    # Initialize preprocessor (uses embedding config from environment)
    preprocessor = FinancialNewsPreprocessor(
        chunk_size=512,
        chunk_overlap=128
        # embedding_model is auto-detected from EMBEDDING_MODEL_NAME env var
    )
    
    # Determine text column (adjust based on actual dataset structure)
    # Common possibilities: 'text', 'content', 'article', 'body'
    text_column = None
    for col in ['text', 'content', 'article', 'body', 'headline']:
        if col in df.columns:
            text_column = col
            print(f"Using '{col}' as text column")
            break
    
    if text_column is None:
        print("Available columns:", df.columns.tolist())
        print("Please specify the correct text column name")
        return
    
    # Preprocess to vectors
    processed_df = await preprocessor.preprocess_to_vectors(
        df,
        text_column=text_column,
        metadata_columns=['date', 'title', 'category'] if any(c in df.columns for c in ['date', 'title', 'category']) else None,
        output_path="bloomberg_vectors.parquet"
    )
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
    print(f"Total chunks: {len(processed_df)}")
    print(f"Embedding dimension: {len(processed_df['embedding'].iloc[0])}")
    print(f"\nSample chunk:")
    print(processed_df.iloc[0][['text', 'chunk_index', 'doc_id']])


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
