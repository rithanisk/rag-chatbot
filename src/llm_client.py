"""LLM client for Mistral AI API and Ollama."""

from typing import List, Dict, Any, Optional, Iterator
from src.config import Config


class LLMClient:
    """Client for interacting with Mistral LLM via API or Ollama."""
    
    def __init__(self):
        """Initialize the LLM client based on configuration."""
        self.config = Config.get_llm_config()
        self.provider = self.config["provider"]
        
        if self.provider == "ollama":
            self._init_ollama()
        else:
            self._init_mistral_api()
    
    def _init_ollama(self):
        """Initialize Ollama client."""
        try:
            import ollama
            self.client = ollama.Client(host=self.config["base_url"])
            self.model = self.config["model"]
        except ImportError:
            raise ImportError(
                "Ollama package not installed. Install with: pip install ollama"
            )
    
    def _init_mistral_api(self):
        """Initialize Mistral AI API client."""
        try:
            from mistralai import Mistral
            if not self.config.get("api_key"):
                raise ValueError("MISTRAL_API_KEY not set in environment variables")
            self.client = Mistral(api_key=self.config["api_key"])
            self.model = self.config["model"]
        except ImportError:
            raise ImportError(
                "Mistral AI package not installed. Install with: pip install mistralai"
            )
    
    def _format_rag_prompt(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]]
    ) -> str:
        """
        Format a RAG prompt with context and question.
        
        Args:
            question: User's question
            context_chunks: List of relevant document chunks with metadata
            
        Returns:
            Formatted prompt string
        """
        # Build context from chunks
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk.get('metadata', {}).get('source', 'Unknown')
            page = chunk.get('metadata', {}).get('page_number', '')
            page_info = f" (page {page})" if page else ""
            context_parts.append(
                f"[Source {i}: {source}{page_info}]\n{chunk.get('text', '')}"
            )
        
        context = "\n\n".join(context_parts)
        
        prompt = f"""You are a helpful assistant that answers questions based on the provided course notes context.

Context from course notes:
{context}

Question: {question}

Instructions:
- Answer the question based only on the provided context
- If the context doesn't contain enough information to answer the question, say so
- Cite your sources by mentioning the source name and page number when available
- Be concise but thorough
- Use clear and academic language

Answer:"""
        
        return prompt
    
    def generate(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        stream: bool = False
    ) -> str:
        """
        Generate an answer using the LLM.
        
        Args:
            question: User's question
            context_chunks: Relevant document chunks
            stream: Whether to stream the response
            
        Returns:
            Generated answer (or empty string if streaming)
        """
        prompt = self._format_rag_prompt(question, context_chunks)
        
        if self.provider == "ollama":
            return self._generate_ollama(prompt, stream)
        else:
            return self._generate_mistral_api(prompt, stream)
    
    def _generate_ollama(self, prompt: str, stream: bool) -> str:
        """Generate using Ollama."""
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            stream=stream,
            options={
                "temperature": self.config["temperature"],
                "num_predict": self.config["max_tokens"],
            }
        )
        
        if stream:
            # For streaming, return empty string (handled separately)
            return ""
        else:
            return response.get("response", "")
    
    def _generate_mistral_api(self, prompt: str, stream: bool) -> str:
        """Generate using Mistral AI API."""
        messages = [{"role": "user", "content": prompt}]
        
        if stream:
            # For streaming, return empty string (handled separately)
            return ""
        else:
            response = self.client.chat.complete(
                model=self.model,
                messages=messages,
                temperature=self.config["temperature"],
                max_tokens=self.config["max_tokens"],
            )
            return response.choices[0].message.content
    
    def generate_stream(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]]
    ) -> Iterator[str]:
        """
        Generate an answer with streaming.
        
        Args:
            question: User's question
            context_chunks: Relevant document chunks
            
        Yields:
            Chunks of the generated response
        """
        prompt = self._format_rag_prompt(question, context_chunks)
        
        if self.provider == "ollama":
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                stream=True,
                options={
                    "temperature": self.config["temperature"],
                    "num_predict": self.config["max_tokens"],
                }
            )
            for chunk in response:
                if "response" in chunk:
                    yield chunk["response"]
        else:
            messages = [{"role": "user", "content": prompt}]
            stream_response = self.client.chat.stream(
                model=self.model,
                messages=messages,
                temperature=self.config["temperature"],
                max_tokens=self.config["max_tokens"],
            )
            for chunk in stream_response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

