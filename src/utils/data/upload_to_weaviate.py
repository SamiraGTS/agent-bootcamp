"""Upload preprocessed financial news data to Weaviate vector database.

This script creates a new Weaviate collection and uploads chunked/embedded documents.
"""

import asyncio
import json
import logging
import os
from typing import Any

import pandas as pd
import weaviate
from dotenv import load_dotenv
from tqdm import tqdm
from weaviate.classes.config import Configure, Property, DataType

from src.utils.env_vars import Configs
from src.utils.tools.kb_weaviate import get_weaviate_async_client


class WeaviateUploader:
    """Upload preprocessed documents to Weaviate."""
    
    def __init__(
        self,
        collection_name: str = "bloomberg_financial_news",
        embedding_dimension: int | None = None,
        metadata_fields: list[str] | None = None,
        collection_description: str | None = None,
    ):
        """Initialize uploader.
        
        Args:
            collection_name: Name for the Weaviate collection
            embedding_dimension: Dimension of embedding vectors (auto-detected if None)
        """
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension  # Will be set from data if None
        self.metadata_fields = metadata_fields or ["title", "date", "category"]
        self.collection_description = (
            collection_description
            or "Financial news articles from Bloomberg (2006-2013)"
        )
        self.logger = logging.getLogger(__name__)
        
        # Load configs
        self.configs = Configs()
        self.client = None
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.client = get_weaviate_async_client(self.configs)
        await self.client.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.client:
            await self.client.close()
    
    async def create_collection(self, delete_existing: bool = False) -> None:
        """Create a new Weaviate collection for financial news.
        
        Args:
            delete_existing: If True, delete existing collection with same name
        """
        if not self.client:
            raise RuntimeError("Client not initialized. Use async context manager.")
        
        # Check if collection exists
        if await self.client.collections.exists(self.collection_name):
            if delete_existing:
                self.logger.info(f"Deleting existing collection: {self.collection_name}")
                await self.client.collections.delete(self.collection_name)
            else:
                self.logger.info(f"Collection {self.collection_name} already exists")
                return
        
        # Create collection with schema
        self.logger.info(f"Creating collection: {self.collection_name}")

        properties = [
            Property(
                name="text",
                data_type=DataType.TEXT,
                description="Chunked article text",
            ),
            Property(
                name="doc_id",
                data_type=DataType.INT,
                description="Original document ID",
            ),
            Property(
                name="chunk_index",
                data_type=DataType.INT,
                description="Index of chunk within document",
            ),
        ]

        for field in self.metadata_fields:
            properties.append(
                Property(
                    name=field,
                    data_type=DataType.TEXT,
                    description=f"{field} metadata",
                    skip_vectorization=True,
                )
            )

        await self.client.collections.create(
            name=self.collection_name,
            description=self.collection_description,
            vectorizer_config=Configure.Vectorizer.none(),  # We provide pre-computed vectors
            properties=properties,
        )
        
        self.logger.info(f"Collection {self.collection_name} created successfully")
    
    async def upload_dataframe(
        self,
        df: pd.DataFrame,
        batch_size: int = 100
    ) -> None:
        """Upload dataframe with embeddings to Weaviate.
        
        Args:
            df: DataFrame with columns: text, embedding, and metadata
            batch_size: Number of objects to upload per batch
        """
        if not self.client:
            raise RuntimeError("Client not initialized. Use async context manager.")
        
        # Auto-detect embedding dimension if not set
        if self.embedding_dimension is None and len(df) > 0:
            sample_embedding = df["embedding"].iloc[0]
            if isinstance(sample_embedding, str):
                import json
                sample_embedding = json.loads(sample_embedding)
            self.embedding_dimension = len(sample_embedding)
            self.logger.info(f"Auto-detected embedding dimension: {self.embedding_dimension}")
        
        collection = self.client.collections.get(self.collection_name)
        
        self.logger.info(f"Uploading {len(df)} documents to {self.collection_name}")
        
        # Prepare objects for batch upload
        objects_to_upload = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preparing objects"):
            # Prepare properties (exclude embedding)
            properties = {
                "text": str(row.get("text", "")),
                "doc_id": int(row.get("doc_id", idx)),
                "chunk_index": int(row.get("chunk_index", 0)),
            }

            # Add optional metadata
            for field in self.metadata_fields:
                if field in row and pd.notna(row[field]):
                    properties[field] = _serialize_metadata_value(row[field])
            
            # Prepare vector
            vector = row["embedding"]
            if isinstance(vector, str):
                # If stored as string, parse it
                import json
                vector = json.loads(vector)
            
            objects_to_upload.append({
                "properties": properties,
                "vector": vector
            })
            
            # Upload in batches
            if len(objects_to_upload) >= batch_size:
                await self._upload_batch(collection, objects_to_upload)
                objects_to_upload = []
        
        # Upload remaining objects
        if objects_to_upload:
            await self._upload_batch(collection, objects_to_upload)
        
        self.logger.info(f"Upload complete! Total objects: {len(df)}")
    
    async def _upload_batch(self, collection, objects: list[dict]) -> None:
        """Upload a batch of objects to Weaviate.
        
        Args:
            collection: Weaviate collection
            objects: List of objects to upload
        """
        try:
            # Use batch insert for efficiency
            with collection.batch.dynamic() as batch:
                for obj in objects:
                    batch.add_object(
                        properties=obj["properties"],
                        vector=obj["vector"]
                    )
            
            self.logger.debug(f"Uploaded batch of {len(objects)} objects")
        
        except Exception as e:
            self.logger.error(f"Error uploading batch: {e}")
            raise
    
    async def verify_collection(self) -> dict[str, Any]:
        """Verify collection and get statistics.
        
        Returns:
            Dictionary with collection statistics
        """
        if not self.client:
            raise RuntimeError("Client not initialized. Use async context manager.")
        
        collection = self.client.collections.get(self.collection_name)
        
        # Get collection info
        config = await collection.config.get()
        
        # Count objects
        response = await collection.aggregate.over_all(total_count=True)
        total_count = response.total_count
        
        stats = {
            "collection_name": self.collection_name,
            "total_objects": total_count,
            "vectorizer": config.vectorizer.name if config.vectorizer else "none",
            "properties": [prop.name for prop in config.properties]
        }
        
        self.logger.info(f"Collection stats: {stats}")
        return stats


def _serialize_metadata_value(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=True)
    return str(value)


async def main():
    """Example: Upload processed Bloomberg data to Weaviate."""
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    
    # Load processed data (from preprocessing step)
    df = pd.read_parquet("bloomberg_vectors.parquet")
    
    print(f"Loaded {len(df)} chunks from bloomberg_vectors.parquet")
    print(f"Columns: {df.columns.tolist()}")
    
    # Upload to Weaviate
    async with WeaviateUploader(collection_name="bloomberg_financial_news") as uploader:
        # Create collection (delete if exists)
        await uploader.create_collection(delete_existing=True)
        
        # Upload data
        await uploader.upload_dataframe(df, batch_size=100)
        
        # Verify upload
        stats = await uploader.verify_collection()
        print("\n" + "="*60)
        print("UPLOAD COMPLETE")
        print("="*60)
        print(f"Collection: {stats['collection_name']}")
        print(f"Total objects: {stats['total_objects']}")
        print(f"Properties: {stats['properties']}")


if __name__ == "__main__":
    asyncio.run(main())
