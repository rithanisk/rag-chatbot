"""Weaviate vector store integration."""

import weaviate
import requests
from typing import List, Dict, Any, Optional
from weaviate.classes.config import Configure, Property, DataType
from src.config import Config
from src.embeddings import EmbeddingService


class VectorStore:
    """Weaviate vector store for storing and retrieving document embeddings."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        """
        Initialize the vector store.

        Args:
            collection_name: Name of the Weaviate collection
            embedding_service: Embedding service instance
        """
        self.collection_name = collection_name or Config.WEAVIATE_COLLECTION_NAME
        self.embedding_service = embedding_service or EmbeddingService()

        # Initialize Weaviate client (v4 API)
        try:
            if Config.WEAVIATE_API_KEY:
                # Parse URL for custom connection
                url_clean = Config.WEAVIATE_URL.replace("http://", "").replace(
                    "https://", ""
                )
                if ":" in url_clean:
                    host, port_str = url_clean.split(":")
                    port = int(port_str)
                else:
                    host = url_clean
                    port = 8080

                self.client = weaviate.connect_to_custom(
                    http_host=host,
                    http_port=port,
                    http_secure=Config.WEAVIATE_URL.startswith("https://"),
                    auth_credentials=weaviate.auth.AuthApiKey(
                        api_key=Config.WEAVIATE_API_KEY
                    ),
                    skip_init_checks=True,  # Skip gRPC health check
                )
            else:
                # Local connection without auth
                url_clean = Config.WEAVIATE_URL.replace("http://", "").replace(
                    "https://", ""
                )
                if ":" in url_clean:
                    host, port_str = url_clean.split(":")
                    port = int(port_str)
                else:
                    host = url_clean if url_clean else "localhost"
                    port = 8080

                self.client = weaviate.connect_to_local(
                    host=host,
                    port=port,
                    skip_init_checks=True,  # Skip gRPC health check
                )
        except Exception as e:
            # Fallback to simple connection
            raise ConnectionError(
                f"Failed to connect to Weaviate at {Config.WEAVIATE_URL}. "
                f"Make sure Weaviate is running. Error: {str(e)}"
            )

        # Get embedding dimension
        self.embedding_dim = self.embedding_service.get_embedding_dimension()

        # Create collection if it doesn't exist
        self._ensure_collection()

    def _ensure_collection(self):
        """Create the collection schema if it doesn't exist."""
        try:
            # Check if collection exists
            self.client.collections.get(self.collection_name)
            return
        except Exception:
            # Collection doesn't exist, create it
            pass

        # Define the collection schema
        self.client.collections.create(
            name=self.collection_name,
            properties=[
                Property(
                    name="text",
                    data_type=DataType.TEXT,
                    description="The text content of the chunk",
                ),
                Property(
                    name="source",
                    data_type=DataType.TEXT,
                    description="Source file name",
                ),
                Property(
                    name="file_path",
                    data_type=DataType.TEXT,
                    description="Full path to the source file",
                ),
                Property(
                    name="file_type",
                    data_type=DataType.TEXT,
                    description="Type of the source file",
                ),
                Property(
                    name="chunk_id",
                    data_type=DataType.INT,
                    description="Chunk index within the document",
                ),
                Property(
                    name="page_number",
                    data_type=DataType.INT,
                    description="Page number (for PDFs)",
                ),
            ],
            vectorizer_config=Configure.Vectorizer.none(),  # We provide our own vectors
            vector_index_config=Configure.VectorIndex.hnsw(distance_metric="cosine"),
        )

    def add_documents(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """
        Add document chunks to the vector store.

        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys

        Returns:
            List of document IDs
        """
        if not chunks:
            return []

        # Generate embeddings for all chunks
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_service.embed_batch(texts)

        # Prepare data for Weaviate
        document_ids = []

        # Use REST API directly to avoid gRPC hanging
        # Process in smaller batches to avoid overwhelming the server
        batch_size = 20

        print(f"Inserting {len(chunks)} chunks via REST API...")

        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]

            for chunk, embedding in zip(batch_chunks, batch_embeddings):
                try:
                    metadata = chunk.get("metadata", {})

                    # Prepare object for REST API
                    weaviate_object = {
                        "class": self.collection_name,
                        "properties": {
                            "text": chunk["text"],
                            "source": metadata.get("source", "unknown"),
                            "file_path": metadata.get("file_path", ""),
                            "file_type": metadata.get("file_type", "unknown"),
                            "chunk_id": metadata.get(
                                "chunk_index", chunk.get("chunk_id", 0)
                            ),
                            "page_number": metadata.get("page_number", 0),
                        },
                        "vector": embedding,
                    }

                    # Insert via REST API (Weaviate v1 format)
                    url = f"{Config.WEAVIATE_URL}/v1/objects"
                    response = requests.post(url, json=weaviate_object)

                    if response.status_code == 200:
                        result = response.json()
                        doc_id = result.get("id", "")
                        if doc_id:
                            document_ids.append(doc_id)
                        else:
                            print(
                                f"Warning: Insert returned 200 but no ID. Response: {result}"
                            )
                    else:
                        print(
                            f"Failed to insert chunk via REST: {response.status_code} - {response.text}"
                        )

                except Exception as e:
                    print(f"Error inserting chunk: {str(e)}")
                    continue

            # Progress update
            if (i + batch_size) % 100 == 0 or (i + batch_size) >= len(chunks):
                print(
                    f"Inserted {min(i + batch_size, len(chunks))}/{len(chunks)} chunks..."
                )

        print(f"Successfully inserted {len(document_ids)} chunks")
        return document_ids

    def search(
        self, query: str, top_k: Optional[int] = None, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents.

        Args:
            query: Query text
            top_k: Number of results to return (deprecated, use limit)
            limit: Number of results to return

        Returns:
            List of search results with text, metadata, and similarity score
        """
        k = limit or top_k or Config.TOP_K

        try:
            # Generate query embedding
            query_embedding = self.embedding_service.embed_text(query)

            # Search in Weaviate
            collection = self.client.collections.get(self.collection_name)

            # Try to use REST API if gRPC fails
            try:
                results = collection.query.near_vector(
                    near_vector=query_embedding,
                    limit=k,
                    return_metadata=["distance", "certainty"],
                )
            except Exception as grpc_error:
                # If gRPC fails, use GraphQL REST API (Weaviate v4)
                print(f"gRPC search failed, using GraphQL: {str(grpc_error)}")

                # Use GraphQL endpoint for Weaviate v4
                query_url = f"{Config.WEAVIATE_URL}/v1/graphql"

                # Build GraphQL query with variables (proper way to pass vector)
                graphql_query = f"""
                query GetNearVector($vector: [Float!]!) {{
                    Get {{
                        {self.collection_name}(
                            nearVector: {{
                                vector: $vector
                            }}
                            limit: {k}
                        ) {{
                            text
                            source
                            file_path
                            file_type
                            chunk_id
                            page_number
                            _additional {{
                                distance
                                certainty
                            }}
                        }}
                    }}
                }}
                """

                query_payload = {
                    "query": graphql_query,
                    "variables": {"vector": query_embedding},
                }
                response = requests.post(query_url, json=query_payload)

                if response.status_code != 200:
                    print(
                        f"GraphQL search failed: {response.status_code} - {response.text}"
                    )
                    return []

                data = response.json()

                # Format results from GraphQL
                formatted_results = []
                if "data" in data and "Get" in data["data"]:
                    collection_data = data["data"]["Get"].get(self.collection_name, [])
                    for result in collection_data:
                        additional = result.get("_additional", {})
                        formatted_results.append(
                            {
                                "text": result.get("text", ""),
                                "metadata": {
                                    "source": result.get("source", "unknown"),
                                    "file_path": result.get("file_path", ""),
                                    "file_type": result.get("file_type", "unknown"),
                                    "chunk_id": result.get("chunk_id", 0),
                                    "page_number": result.get("page_number", 0),
                                },
                                "score": 1 - additional.get("distance", 1.0),
                                "distance": additional.get("distance", 1.0),
                            }
                        )

                return formatted_results

            # Format results from gRPC/REST query
            formatted_results = []
            for result in results.objects:
                formatted_results.append(
                    {
                        "text": result.properties.get("text", ""),
                        "metadata": {
                            "source": result.properties.get("source", "unknown"),
                            "file_path": result.properties.get("file_path", ""),
                            "file_type": result.properties.get("file_type", "unknown"),
                            "chunk_id": result.properties.get("chunk_id", 0),
                            "page_number": result.properties.get("page_number", 0),
                        },
                        "score": 1 - result.metadata.distance
                        if hasattr(result.metadata, "distance")
                        else 0.0,
                        "distance": result.metadata.distance
                        if hasattr(result.metadata, "distance")
                        else 0.0,
                    }
                )

            return formatted_results

        except Exception as e:
            print(f"Search error: {str(e)}")
            return []  # Return empty list on error

    def delete_collection(self):
        """Delete the entire collection."""
        try:
            self.client.collections.delete(self.collection_name)
        except Exception:
            pass  # Collection doesn't exist

    def clear_collection(self):
        """Clear all documents from the collection."""
        collection = self.client.collections.get(self.collection_name)
        # Delete all objects
        collection.data.delete_many()

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        try:
            collection = self.client.collections.get(self.collection_name)
            # Get approximate count
            result = collection.aggregate.over_all(total_count=True)
            total = result.total_count if hasattr(result, "total_count") else 0
        except Exception:
            total = 0

        return {
            "name": self.collection_name,
            "total_objects": total,
        }
