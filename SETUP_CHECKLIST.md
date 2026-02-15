# Setup Checklist - What You Need to Make the App Work

## ✅ Step 1: Install Python Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install all required packages
pip install -r requirements.txt
```

**What this installs:**
- Streamlit (web UI)
- LlamaIndex (embeddings)
- Weaviate client (vector database)
- Mistral AI client (LLM API)
- Ollama client (local LLM)
- Document parsers (PDF, DOCX, etc.)

## ✅ Step 2: Create Environment Configuration File

```bash
# Option 1: Use the helper script
python setup_env.py

# Option 2: Create manually
cp .env.example .env  # If .env.example exists
# OR create .env file with the content below
```

**Required .env file content:**
```bash
# Weaviate Configuration
WEAVIATE_URL=http://localhost:8080
WEAVIATE_API_KEY=

# Mistral LLM Configuration
MISTRAL_API_KEY=          # REQUIRED if using Mistral API
MISTRAL_MODEL=mistral-medium
MISTRAL_BASE_URL=https://api.mistral.ai

# Ollama Configuration (for local LLM)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral
USE_OLLAMA=false          # Set to true for local Ollama

# Embedding Configuration
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# Chunking Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Retrieval Configuration
TOP_K=5

# LLM Configuration
TEMPERATURE=0.7
MAX_TOKENS=1000
```

## ✅ Step 3: Set Up Weaviate Vector Database

**Option A: Local Weaviate (Recommended for development)**

1. Install Docker if not already installed: https://www.docker.com/get-started

2. Start Weaviate container:
```bash
docker run -d \
  --name weaviate \
  -p 8080:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  semitechnologies/weaviate:latest
```

3. Verify it's running:
```bash
curl http://localhost:8080/v1/.well-known/ready
# Should return: {"ready":true}
```

**Option B: Weaviate Cloud Services**
1. Sign up at https://cloud.weaviate.io
2. Create a cluster
3. Get your API key and cluster URL
4. Update `.env`:
   ```
   WEAVIATE_URL=https://your-cluster.weaviate.network
   WEAVIATE_API_KEY=your-api-key-here
   ```

## ✅ Step 4: Set Up LLM (Choose ONE option)

### Option A: Mistral AI API (Cloud - Requires API Key)

1. **Get API Key:**
   - Sign up at https://console.mistral.ai
   - Create an API key
   - Copy the key

2. **Update .env:**
   ```
   MISTRAL_API_KEY=your-api-key-here
   USE_OLLAMA=false
   ```

3. **Cost:** Pay-per-use (check Mistral pricing)

### Option B: Ollama (Local - Free)

1. **Install Ollama:**
   - Download from https://ollama.ai
   - Install and start the service

2. **Pull Mistral Model:**
   ```bash
   ollama pull mistral
   ```
   This downloads ~4GB model (first time only)

3. **Update .env:**
   ```
   USE_OLLAMA=true
   OLLAMA_MODEL=mistral
   ```

4. **Verify Ollama is running:**
   ```bash
   curl http://localhost:11434/api/tags
   # Should return list of available models
   ```

## ✅ Step 5: Prepare Your Course Notes

Place your course notes in the `data/` directory:

```bash
# Create data directory if it doesn't exist
mkdir -p data

# Copy your files
cp /path/to/your/notes.pdf data/
cp /path/to/your/notes.txt data/
cp /path/to/your/notes.md data/
```

**Supported formats:**
- PDF (.pdf)
- Text (.txt)
- Markdown (.md, .markdown)
- Word documents (.docx, .doc)

## ✅ Step 6: Run the Application

```bash
# Make sure you're in the project directory
cd /path/to/rag-chatbot

# Activate virtual environment (if using one)
source venv/bin/activate

# Start Streamlit
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## ✅ Step 7: First-Time Setup in the App

1. **Upload Documents:**
   - Go to "Upload Documents" tab
   - Upload your course notes (or they should be in `data/` directory)
   - Click "Process Documents"
   - Wait for processing to complete (embeddings will be generated)

2. **Start Chatting:**
   - Go to "Chat" tab
   - Ask questions about your course notes!

## 🔍 Troubleshooting

### "Connection Error" to Weaviate
- Check if Docker is running: `docker ps`
- Check if Weaviate container is running: `docker ps | grep weaviate`
- Verify URL in `.env` matches your setup
- Test connection: `curl http://localhost:8080/v1/.well-known/ready`

### "MISTRAL_API_KEY not set" Error
- Make sure `.env` file exists in project root
- Check that `MISTRAL_API_KEY=your-key` is set (if using API)
- OR set `USE_OLLAMA=true` to use local Ollama instead

### "Ollama connection failed"
- Make sure Ollama is installed and running
- Check: `ollama list` should show your models
- Verify `OLLAMA_BASE_URL` in `.env` is correct
- Start Ollama service if needed: `ollama serve`

### "No module named 'X'" Error
- Make sure you installed dependencies: `pip install -r requirements.txt`
- Check you're using the correct virtual environment
- Try: `pip install --upgrade -r requirements.txt`

### Embedding Model Download
- First run will download the embedding model (~400MB)
- Requires internet connection
- Model is cached for future use
- Be patient on first run!

### Documents Not Processing
- Check file format is supported (PDF, TXT, MD, DOCX)
- Check file isn't corrupted
- Look for error messages in the Streamlit interface
- Try processing one file at a time

## 📋 Quick Start Summary

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create .env file
python setup_env.py
# Edit .env and add MISTRAL_API_KEY or set USE_OLLAMA=true

# 3. Start Weaviate
docker run -d -p 8080:8080 weaviate/weaviate

# 4. (If using Ollama) Pull model
ollama pull mistral

# 5. Run app
streamlit run app.py
```

## 🎯 Minimum Requirements Checklist

Before running the app, ensure you have:

- [ ] Python 3.8+ installed
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] `.env` file created and configured
- [ ] Weaviate running (Docker container or cloud instance)
- [ ] Either Mistral API key OR Ollama with Mistral model
- [ ] At least one course note file to upload

Once all checkboxes are complete, you're ready to go! 🚀

