#!/usr/bin/env python3
"""Helper script to create .env file from template."""

import os

ENV_TEMPLATE = """# Weaviate Configuration
WEAVIATE_URL=http://localhost:8080
WEAVIATE_API_KEY=

# Mistral LLM Configuration
# Option 1: Mistral AI API
MISTRAL_API_KEY=
MISTRAL_MODEL=mistral-medium
MISTRAL_BASE_URL=https://api.mistral.ai

# Option 2: Ollama (local)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=mistral
USE_OLLAMA=false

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
"""

def main():
    env_path = ".env"
    
    if os.path.exists(env_path):
        response = input(f"{env_path} already exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Cancelled.")
            return
    
    with open(env_path, 'w') as f:
        f.write(ENV_TEMPLATE)
    
    print(f"Created {env_path}")
    print("\nNext steps:")
    print("1. Edit .env and add your MISTRAL_API_KEY (if using Mistral API)")
    print("   OR set USE_OLLAMA=true to use local Ollama")
    print("2. Make sure Weaviate is running: docker run -d -p 8080:8080 weaviate/weaviate")
    print("3. Run: streamlit run app.py")

if __name__ == "__main__":
    main()

