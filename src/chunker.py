"""Text chunking strategies for document processing."""

import re
from typing import List, Dict, Any
from src.document_loader import Document


class TextChunker:
    """Chunks text documents into smaller pieces for embedding."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_by_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting (can be improved with nltk)
        sentence_endings = re.compile(r'[.!?]+[\s\n]+')
        sentences = sentence_endings.split(text)
        # Filter out empty sentences
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk_document(self, document: Document) -> List[Dict[str, Any]]:
        """
        Chunk a document into smaller pieces with metadata.
        
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        text = document.content
        chunks = []
        
        # Strategy: Try to chunk by sentences first, then by fixed size
        sentences = self.chunk_by_sentences(text)
        
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            # If adding this sentence would exceed chunk size, save current chunk
            if len(current_chunk) + len(sentence) > self.chunk_size and current_chunk:
                chunks.append({
                    'text': current_chunk.strip(),
                    'chunk_id': chunk_id,
                    'metadata': {
                        **document.metadata,
                        'chunk_index': chunk_id,
                    }
                })
                chunk_id += 1
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0:
                    # Take last part of previous chunk for overlap
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'chunk_id': chunk_id,
                'metadata': {
                    **document.metadata,
                    'chunk_index': chunk_id,
                }
            })
        
        # Fallback: If no sentences found or chunks are too large, use fixed-size chunking
        if not chunks or any(len(chunk['text']) > self.chunk_size * 1.5 for chunk in chunks):
            return self.chunk_fixed_size(document)
        
        return chunks
    
    def chunk_fixed_size(self, document: Document) -> List[Dict[str, Any]]:
        """
        Chunk document using fixed-size chunks with overlap.
        
        This is a fallback method when sentence-based chunking doesn't work well.
        """
        text = document.content
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at word boundary
            if end < len(text):
                # Look for the last space before the end
                last_space = text.rfind(' ', start, end)
                if last_space > start:
                    end = last_space
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    'text': chunk_text,
                    'chunk_id': chunk_id,
                    'metadata': {
                        **document.metadata,
                        'chunk_index': chunk_id,
                    }
                })
                chunk_id += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end
        
        return chunks
    
    def chunk_documents(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Chunk multiple documents."""
        all_chunks = []
        for document in documents:
            chunks = self.chunk_document(document)
            all_chunks.extend(chunks)
        return all_chunks

