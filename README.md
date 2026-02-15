# RAG Chatbot - Course Notes Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from course notes. This project demonstrates how to build a production-ready RAG system using modern AI tools.

## Features

- **Multiple Document Formats**: Supports PDF, text, markdown, and DOCX files
- **Intelligent Chunking**: Sentence-aware text chunking with configurable overlap
- **Local Embeddings**: Uses LlamaIndex with HuggingFace models (no API keys needed)
- **Vector Storage**: Weaviate vector database for efficient similarity search
- **Open-Source LLM**: Supports Mistral via API or Ollama (local)
- **Streamlit UI**: Beautiful, interactive web interface
- **Source Citations**: Answers include references to source documents and pages

## Architecture

```
User Uploads Documents → Document Loader → Text Chunker → Embeddings → Weaviate
                                                                           ↓
User Question → Query Embedding → Similarity Search → Retrieve Chunks → Mistral LLM → Answer
```

## Installation

### Prerequisites

- Python 3.8 or higher
- Docker (for Weaviate)
- (Optional) Ollama for local LLM inference

### Step 1: Clone and Install Dependencies

```bash
# Navigate to project directory
cd rag-chatbot

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Set Up Weaviate

**Option A: Local Weaviate (Recommended for development)**

```bash
# Run Weaviate in Docker
docker run -d \
  --name weaviate \
  -p 8080:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  semitechnologies/weaviate:latest
```

**Option B: Weaviate Cloud Services**

1. Sign up at [Weaviate Cloud Services](https://cloud.weaviate.io)
2. Create a cluster and get your API key
3. Update `.env` with your cluster URL and API key

### Step 3: Set Up Mistral LLM

Choose one of the following options:

**Option A: Mistral AI API (Cloud)**

1. Get an API key from [Mistral AI Console](https://console.mistral.ai)
2. Add to `.env`:
   ```
   MISTRAL_API_KEY=your_api_key_here
   USE_OLLAMA=false
   ```

**Option B: Ollama (Local, Free)**

1. Install Ollama from [ollama.ai](https://ollama.ai)
2. Pull the Mistral model:
   ```bash
   ollama pull mistral
   ```
3. Update `.env`:
   ```
   USE_OLLAMA=true
   OLLAMA_MODEL=mistral
   ```

### Step 4: Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
# At minimum, configure:
# - WEAVIATE_URL (default: http://localhost:8080)
# - MISTRAL_API_KEY or USE_OLLAMA=true
```

### Step 5: Prepare Course Notes

Place your course notes in the `data/` directory:

```bash
mkdir -p data
# Copy your PDF, text, or markdown files to data/
```

## Usage

### Start the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

### Using the Interface

1. **Upload Documents**:
   - Go to the "Upload Documents" tab
   - Upload PDF, text, or markdown files
   - Click "Process Documents"
   - Wait for processing to complete

2. **Ask Questions**:
   - Switch to the "Chat" tab
   - Type your question in the chat input
   - View the answer with source citations

3. **Adjust Settings**:
   - Use the sidebar to adjust:
     - Chunk size and overlap
     - Number of retrieved chunks (Top K)
     - LLM temperature
     - Model selection

## Configuration

Key configuration options in `.env`:

- `CHUNK_SIZE`: Size of text chunks (default: 512)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 50)
- `TOP_K`: Number of chunks to retrieve (default: 5)
- `TEMPERATURE`: LLM temperature (default: 0.7)
- `EMBEDDING_MODEL`: HuggingFace model for embeddings (default: BAAI/bge-small-en-v1.5)

## Project Structure

```
rag-chatbot/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration management
│   ├── document_loader.py     # Document loading
│   ├── chunker.py             # Text chunking
│   ├── embeddings.py          # Embedding generation
│   ├── vector_store.py        # Weaviate integration
│   ├── llm_client.py          # LLM client
│   └── rag_engine.py          # RAG orchestration
├── app.py                     # Streamlit application
├── requirements.txt           # Python dependencies
├── .env.example              # Environment template
├── README.md                 # This file
├── TECHNICAL.md              # Technical documentation
└── data/                     # Course notes directory
```

## Troubleshooting

### Weaviate Connection Error

- Ensure Docker is running
- Check that Weaviate is accessible at `http://localhost:8080`
- Verify `WEAVIATE_URL` in `.env`

### LLM Not Responding

- **Mistral API**: Verify `MISTRAL_API_KEY` is set correctly
- **Ollama**: Ensure Ollama is running (`ollama serve`) and model is pulled

### Embedding Model Download

- First run will download the embedding model (~400MB)
- Ensure stable internet connection
- Model is cached for future use

### Memory Issues

- Reduce `CHUNK_SIZE` for large documents
- Process documents in smaller batches
- Use smaller embedding models

## Dependencies

- **streamlit**: Web UI framework
- **llama-index**: Document processing and embeddings
- **weaviate-client**: Vector database client
- **mistralai**: Mistral AI API client
- **ollama**: Ollama client (for local LLM)
- **pypdf**: PDF parsing
- **python-docx**: DOCX parsing

See `requirements.txt` for complete list.

## License

This project is for educational purposes. Check individual dependency licenses.

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

## Acknowledgments

- Built with [LlamaIndex](https://www.llamaindex.ai/)
- Vector storage by [Weaviate](https://weaviate.io/)
- LLM by [Mistral AI](https://mistral.ai/)
- UI by [Streamlit](https://streamlit.io/)

