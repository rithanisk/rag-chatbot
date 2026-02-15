"""RAG engine orchestrating retrieval and generation."""

from typing import List, Dict, Any, Optional, Iterator
from src.vector_store import VectorStore
from src.llm_client import LLMClient
from src.config import Config


class RAGEngine:
    """Orchestrates the RAG pipeline: retrieval and generation."""
    
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        llm_client: Optional[LLMClient] = None
    ):
        """
        Initialize the RAG engine.
        
        Args:
            vector_store: Vector store instance
            llm_client: LLM client instance
        """
        self.vector_store = vector_store or VectorStore()
        self.llm_client = llm_client or LLMClient()
        self.top_k = Config.TOP_K
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        Process a query through the RAG pipeline.
        
        Args:
            question: User's question
            top_k: Number of chunks to retrieve (overrides config)
            stream: Whether to stream the response
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        k = top_k or self.top_k
        
        # Step 1: Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(query=question, limit=k)
        
        if not retrieved_chunks:
            return {
                'answer': "I couldn't find any relevant information in the course notes to answer your question.",
                'sources': [],
                'metadata': {
                    'retrieved_chunks': 0,
                    'question': question,
                }
            }
        
        # Step 2: Filter chunks by similarity score (optional)
        # Keep chunks with score > 0.5 (adjustable threshold)
        filtered_chunks = [
            chunk for chunk in retrieved_chunks
            if chunk.get('score', 0) > 0.5
        ]
        
        if not filtered_chunks:
            filtered_chunks = retrieved_chunks[:3]  # Fallback to top 3
        
        # Step 3: Generate answer
        if stream:
            # For streaming, we'll handle it separately
            answer = ""
        else:
            answer = self.llm_client.generate(
                question=question,
                context_chunks=filtered_chunks,
                stream=False
            )
        
        # Step 4: Extract sources
        sources = self._extract_sources(filtered_chunks)
        
        return {
            'answer': answer,
            'sources': sources,
            'metadata': {
                'retrieved_chunks': len(retrieved_chunks),
                'used_chunks': len(filtered_chunks),
                'question': question,
            }
        }
    
    def query_stream(
        self,
        question: str,
        top_k: Optional[int] = None
    ) -> Iterator[str]:
        """
        Process a query with streaming response.
        
        Args:
            question: User's question
            top_k: Number of chunks to retrieve
            
        Yields:
            Chunks of the generated answer
        """
        k = top_k or self.top_k
        
        # Step 1: Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(query=question, limit=k)
        
        if not retrieved_chunks:
            yield "I couldn't find any relevant information in the course notes to answer your question."
            return
        
        # Step 2: Filter chunks
        filtered_chunks = [
            chunk for chunk in retrieved_chunks
            if chunk.get('score', 0) > 0.5
        ]
        
        if not filtered_chunks:
            filtered_chunks = retrieved_chunks[:3]
        
        # Step 3: Generate answer with streaming
        for chunk in self.llm_client.generate_stream(
            question=question,
            context_chunks=filtered_chunks
        ):
            yield chunk
    
    def _extract_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract unique sources from retrieved chunks.
        
        Args:
            chunks: List of retrieved chunks
            
        Returns:
            List of unique sources with metadata
        """
        sources_map = {}
        
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown')
            file_path = metadata.get('file_path', '')
            page_number = metadata.get('page_number', 0)
            
            if source not in sources_map:
                sources_map[source] = {
                    'source': source,
                    'file_path': file_path,
                    'pages': set(),
                }
            
            if page_number:
                sources_map[source]['pages'].add(page_number)
        
        # Convert sets to sorted lists
        sources = []
        for source_info in sources_map.values():
            sources.append({
                'source': source_info['source'],
                'file_path': source_info['file_path'],
                'pages': sorted(source_info['pages']) if source_info['pages'] else [],
            })
        
        return sources
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> List[str]:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            List of document IDs
        """
        return self.vector_store.add_documents(chunks)
    
    def clear_knowledge_base(self):
        """Clear all documents from the knowledge base."""
        self.vector_store.clear_collection()
    
    def get_knowledge_base_info(self) -> Dict[str, Any]:
        """Get information about the knowledge base."""
        return self.vector_store.get_collection_info()

