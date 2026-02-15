# Technical Documentation

## Architecture Overview

The RAG chatbot follows a modular architecture with clear separation of concerns:

```
┌─────────────────┐
│  Streamlit UI   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   RAG Engine     │ ◄── Orchestrates retrieval + generation
└────────┬─────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌─────────┐ ┌──────────┐
│ Vector  │ │   LLM    │
│ Store   │ │  Client  │
└────┬────┘ └──────────┘
     │
     ▼
┌─────────────┐
│  Weaviate   │
└─────────────┘
```

## Component Details

### 1. Document Loader (`src/document_loader.py`)

**Purpose**: Load documents from various file formats.

**Supported Formats**:
- PDF: Uses `pypdf` for text extraction with page-level metadata
- Text: Direct UTF-8/Latin-1 reading
- Markdown: Plain text reading (preserves markdown syntax)
- DOCX: Uses `python-docx` for paragraph extraction

**Key Methods**:
- `load_file(file_path)`: Load single file, returns list of Document objects
- `load_directory(directory_path)`: Recursively load all supported files

**Document Object**:
```python
Document(
    content: str,           # Text content
    metadata: dict {        # Metadata dictionary
        'source': str,      # Filename
        'file_path': str,   # Full path
        'file_type': str,   # pdf, text, markdown, docx
        'page_number': int  # For PDFs
    }
)
```

### 2. Text Chunker (`src/chunker.py`)

**Purpose**: Split documents into smaller chunks for embedding.

**Strategy**: Sentence-aware chunking with fallback to fixed-size:
1. Split text into sentences using regex
2. Group sentences into chunks up to `chunk_size`
3. Apply `chunk_overlap` between consecutive chunks
4. Fallback to fixed-size chunking if sentence splitting fails

**Configuration**:
- `chunk_size`: Target chunk size in characters (default: 512)
- `chunk_overlap`: Overlap between chunks (default: 50)

**Output**: List of dictionaries with:
- `text`: Chunk text
- `chunk_id`: Unique identifier
- `metadata`: Inherited from source document + chunk_index

### 3. Embedding Service (`src/embeddings.py`)

**Purpose**: Generate vector embeddings for text chunks.

**Implementation**: Uses LlamaIndex's HuggingFace embedding wrapper.

**Model**: `BAAI/bge-small-en-v1.5` (default)
- Dimension: 384
- Good balance of quality and speed
- No API key required (local model)

**Key Methods**:
- `embed_text(text)`: Single text embedding
- `embed_batch(texts)`: Batch embedding (more efficient)
- `get_embedding_dimension()`: Returns vector dimension

**Performance**: 
- Single embedding: ~50-100ms
- Batch of 10: ~200-300ms (much faster per item)

### 4. Vector Store (`src/vector_store.py`)

**Purpose**: Store and retrieve document embeddings using Weaviate.

**Schema**:
```python
Collection: "CourseNotes"
Properties:
  - text: TEXT (chunk content)
  - source: TEXT (filename)
  - file_path: TEXT (full path)
  - file_type: TEXT (pdf, text, etc.)
  - chunk_id: INT (chunk index)
  - page_number: INT (for PDFs)
Vector: 384 dimensions (from embedding model)
Index: HNSW with cosine distance
```

**Key Operations**:
- `add_documents(chunks)`: Batch insert with embeddings
- `search(query, limit=k)`: Semantic similarity search
- `clear_collection()`: Remove all documents
- `get_collection_info()`: Get document count

**Search Algorithm**:
1. Embed query text
2. Cosine similarity search in Weaviate
3. Return top-k results with scores
4. Results sorted by similarity (highest first)

### 5. LLM Client (`src/llm_client.py`)

**Purpose**: Interface with Mistral LLM (API or Ollama).

**Providers**:
1. **Mistral AI API**: Cloud-based, requires API key
   - Models: mistral-tiny, mistral-small, mistral-medium, mistral-large
   - Streaming support
   - Rate limits apply

2. **Ollama**: Local inference, free
   - Models: mistral, mistral:7b, mistral:13b
   - No API key needed
   - Requires local installation

**Prompt Template**:
```
You are a helpful assistant that answers questions based on the provided course notes context.

Context from course notes:
[Source 1: filename.pdf (page 1)]
Chunk text here...

[Source 2: notes.txt]
More chunk text...

Question: {user_question}

Instructions:
- Answer based only on provided context
- Cite sources when available
- Be concise but thorough

Answer:
```

**Configuration**:
- `temperature`: 0.0-1.0 (default: 0.7)
- `max_tokens`: Maximum response length (default: 1000)

### 6. RAG Engine (`src/rag_engine.py`)

**Purpose**: Orchestrate the complete RAG pipeline.

**Query Pipeline**:
1. **Retrieval**: 
   - Embed user question
   - Search Weaviate for top-k similar chunks
   - Filter by similarity score (>0.5 threshold)

2. **Generation**:
   - Format prompt with retrieved context
   - Send to LLM
   - Stream response (if enabled)

3. **Post-processing**:
   - Extract source citations
   - Format response with metadata

**Key Methods**:
- `query(question, top_k, stream)`: Synchronous query
- `query_stream(question, top_k)`: Streaming query (generator)
- `add_documents(chunks)`: Add to knowledge base
- `clear_knowledge_base()`: Remove all documents

**Error Handling**:
- No results: Returns helpful message
- Low similarity: Falls back to top-3 chunks
- API errors: Graceful degradation with error messages

### 7. Streamlit UI (`app.py`)

**Purpose**: User interface for document upload and chat.

**Components**:
- **Document Upload Tab**:
  - File uploader (multiple files)
  - Directory path input
  - Processing status indicators
  - Success/error feedback

- **Chat Tab**:
  - Message history display
  - Streaming response rendering
  - Source citations (expandable)
  - Chat input

- **Sidebar**:
  - Model configuration
  - Chunking settings (size, overlap)
  - Retrieval settings (top-k)
  - LLM settings (temperature)
  - Knowledge base info
  - Clear database button

**Session State**:
- `rag_engine`: RAG engine instance
- `messages`: Chat history
- `documents_loaded`: Flag for document status
- `processing_status`: Current processing state

## Data Flow

### Document Ingestion Flow

```
1. User uploads files
   ↓
2. DocumentLoader.load_file()
   → Extracts text + metadata
   ↓
3. TextChunker.chunk_document()
   → Splits into chunks with overlap
   ↓
4. EmbeddingService.embed_batch()
   → Generates vector embeddings
   ↓
5. VectorStore.add_documents()
   → Stores in Weaviate with metadata
```

### Query Flow

```
1. User asks question
   ↓
2. EmbeddingService.embed_text(question)
   → Query embedding vector
   ↓
3. VectorStore.search(query_embedding, top_k)
   → Retrieves similar chunks
   ↓
4. RAGEngine filters chunks (score > 0.5)
   → Selects best context
   ↓
5. LLMClient.generate(question, context_chunks)
   → Formats prompt, calls LLM
   ↓
6. Response + sources returned to UI
```

## Configuration System

### Environment Variables

All configuration via `.env` file:

```bash
# Weaviate
WEAVIATE_URL=http://localhost:8080
WEAVIATE_API_KEY=  # Optional for local

# Mistral
MISTRAL_API_KEY=  # Required if USE_OLLAMA=false
USE_OLLAMA=false  # true for local Ollama
OLLAMA_MODEL=mistral

# Embeddings
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# Chunking
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Retrieval
TOP_K=5

# LLM
TEMPERATURE=0.7
MAX_TOKENS=1000
```

### Configuration Loading

`src/config.py` uses `python-dotenv` to load variables:
- Defaults provided for all settings
- Validation on initialization
- Type conversion (int, float, bool)

## Performance Considerations

### Embedding Generation
- **Batch processing**: 10x faster than individual embeddings
- **Model size**: Smaller models (bge-small) faster but less accurate
- **GPU acceleration**: Set `device="cuda"` in embeddings.py if available

### Vector Search
- **HNSW index**: Fast approximate nearest neighbor search
- **Top-k limit**: Lower k = faster search
- **Collection size**: Performance degrades with very large collections (>1M docs)

### LLM Inference
- **Streaming**: Better UX, same total time
- **Context length**: More chunks = slower generation
- **Model size**: Larger models = slower but better quality

### Recommendations
- **Small datasets** (<1000 docs): Default settings work well
- **Medium datasets** (1K-10K docs): Increase chunk_size to 768
- **Large datasets** (>10K docs): Consider batch processing, larger chunk_size

## Error Handling

### Connection Errors
- Weaviate: Retry logic, clear error messages
- LLM API: Graceful fallback, user notification
- Embedding: Model download on first use

### Data Errors
- Invalid file formats: Skipped with warning
- Empty documents: Filtered out
- Encoding issues: Fallback to Latin-1

### User Feedback
- Processing progress bars
- Success/error messages
- Source citations for transparency

## API Specifications

### RAGEngine.query()

```python
def query(
    question: str,
    top_k: Optional[int] = None,
    stream: bool = False
) -> Dict[str, Any]:
    """
    Returns:
    {
        'answer': str,
        'sources': [
            {
                'source': str,
                'file_path': str,
                'pages': [int, ...]
            }
        ],
        'metadata': {
            'retrieved_chunks': int,
            'used_chunks': int,
            'question': str
        }
    }
    """
```

### VectorStore.search()

```python
def search(
    query: str,
    top_k: Optional[int] = None,
    limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Returns:
    [
        {
            'text': str,
            'metadata': {...},
            'score': float,  # Similarity score (0-1)
            'distance': float  # Cosine distance
        }
    ]
    """
```

## Future Enhancements

### Planned Features
1. **Hybrid Search**: Combine semantic + keyword search
2. **Conversation History**: Multi-turn conversations with context
3. **Advanced Chunking**: Semantic chunking, hierarchical chunks
4. **Multiple Embeddings**: Compare different embedding models
5. **Export Functionality**: Save chat history, export knowledge base

### Performance Optimizations
1. **Caching**: Cache embeddings for repeated queries
2. **Async Processing**: Background document processing
3. **Index Optimization**: Tune HNSW parameters for large datasets
4. **Model Quantization**: Reduce embedding model size

## Testing

### Unit Tests (Recommended)
- Document loader for each format
- Chunker with various text sizes
- Embedding service consistency
- Vector store CRUD operations

### Integration Tests
- End-to-end RAG pipeline
- Error handling scenarios
- UI interaction flows

### Performance Tests
- Large document processing
- Concurrent queries
- Memory usage profiling

## Deployment

### Local Development
```bash
streamlit run app.py
```

### Production Considerations
1. **Weaviate**: Use cloud instance or dedicated server
2. **LLM**: Consider API rate limits, caching
3. **Embeddings**: GPU acceleration recommended
4. **Streamlit**: Use Streamlit Cloud or containerize
5. **Security**: API key management, input validation

### Docker Deployment (Future)
```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app.py", "--server.port=8501"]
```

