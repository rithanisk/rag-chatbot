"""Streamlit application for RAG chatbot."""

import streamlit as st
import os
from pathlib import Path
from typing import List, Dict, Any
import time

from src.document_loader import DocumentLoader
from src.chunker import TextChunker
from src.rag_engine import RAGEngine
from src.config import Config


# Page configuration
st.set_page_config(
    page_title="RAG Chatbot - Course Notes",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = None
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'documents_loaded' not in st.session_state:
    st.session_state.documents_loaded = False
if 'processing_status' not in st.session_state:
    st.session_state.processing_status = None


def initialize_rag_engine():
    """Initialize the RAG engine."""
    try:
        if st.session_state.rag_engine is None:
            st.session_state.rag_engine = RAGEngine()
        return True
    except Exception as e:
        st.error(f"Error initializing RAG engine: {str(e)}")
        return False


def process_uploaded_files(uploaded_files: List) -> bool:
    """Process uploaded files and add them to the knowledge base."""
    if not uploaded_files:
        return False
    
    try:
        # Initialize RAG engine
        if not initialize_rag_engine():
            return False
        
        # Show processing status
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        all_chunks = []
        total_files = len(uploaded_files)
        
        # Process each file
        for idx, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing {uploaded_file.name} ({idx + 1}/{total_files})...")
            
            # Save uploaded file temporarily
            temp_dir = Path("temp_uploads")
            temp_dir.mkdir(exist_ok=True)
            temp_path = temp_dir / uploaded_file.name
            
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            try:
                # Load document
                documents = DocumentLoader.load_file(str(temp_path))
                
                # Chunk documents
                chunker = TextChunker(
                    chunk_size=Config.CHUNK_SIZE,
                    chunk_overlap=Config.CHUNK_OVERLAP
                )
                chunks = chunker.chunk_documents(documents)
                all_chunks.extend(chunks)
                
            except Exception as e:
                st.warning(f"Error processing {uploaded_file.name}: {str(e)}")
            finally:
                # Clean up temp file
                if temp_path.exists():
                    temp_path.unlink()
            
            progress_bar.progress((idx + 1) / total_files)
        
        # Add chunks to vector store
        if all_chunks:
            status_text.text("Adding documents to knowledge base...")
            st.session_state.rag_engine.add_documents(all_chunks)
            status_text.text("Done!")
            progress_bar.progress(1.0)
            time.sleep(0.5)
            progress_bar.empty()
            status_text.empty()
            return True
        else:
            st.error("No valid documents were processed.")
            return False
            
    except Exception as e:
        st.error(f"Error processing files: {str(e)}")
        return False


def process_directory(directory_path: str) -> bool:
    """Process all files in a directory."""
    try:
        if not initialize_rag_engine():
            return False
        
        # Load all documents from directory
        documents = DocumentLoader.load_directory(directory_path)
        
        if not documents:
            st.warning(f"No supported documents found in {directory_path}")
            return False
        
        # Chunk documents
        chunker = TextChunker(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        chunks = chunker.chunk_documents(documents)
        
        # Add to vector store
        st.session_state.rag_engine.add_documents(chunks)
        return True
        
    except Exception as e:
        st.error(f"Error processing directory: {str(e)}")
        return False


def main():
    """Main application."""
    st.title("📚 RAG Chatbot - Course Notes Assistant")
    st.markdown("Ask questions about your course notes using AI-powered retrieval and generation.")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model settings
        st.subheader("Model Configuration")
        use_ollama = st.checkbox(
            "Use Ollama (Local)",
            value=Config.USE_OLLAMA,
            help="Use local Ollama instead of Mistral API"
        )
        
        # Chunking settings
        st.subheader("Chunking Settings")
        chunk_size = st.slider(
            "Chunk Size",
            min_value=128,
            max_value=1024,
            value=Config.CHUNK_SIZE,
            step=64,
            help="Size of text chunks in characters"
        )
        chunk_overlap = st.slider(
            "Chunk Overlap",
            min_value=0,
            max_value=200,
            value=Config.CHUNK_OVERLAP,
            step=10,
            help="Overlap between chunks in characters"
        )
        
        # Retrieval settings
        st.subheader("Retrieval Settings")
        top_k = st.slider(
            "Top K Results",
            min_value=1,
            max_value=10,
            value=Config.TOP_K,
            step=1,
            help="Number of relevant chunks to retrieve"
        )
        
        # LLM settings
        st.subheader("LLM Settings")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=Config.TEMPERATURE,
            step=0.1,
            help="Controls randomness in responses"
        )
        
        st.divider()
        
        # Knowledge base info
        st.subheader("Knowledge Base")
        if st.session_state.rag_engine:
            try:
                info = st.session_state.rag_engine.get_knowledge_base_info()
                st.metric("Documents", info.get('total_objects', 0))
            except:
                st.info("Knowledge base not initialized")
        
        if st.button("Clear Knowledge Base", type="secondary"):
            if st.session_state.rag_engine:
                st.session_state.rag_engine.clear_knowledge_base()
                st.session_state.documents_loaded = False
                st.session_state.messages = []
                st.success("Knowledge base cleared!")
                st.rerun()
    
    # Main content area
    tab1, tab2 = st.tabs(["💬 Chat", "📄 Upload Documents"])
    
    with tab1:
        # Chat interface
        if not st.session_state.rag_engine:
            st.info("👆 Please upload documents first in the 'Upload Documents' tab to start chatting.")
        else:
            # Display chat history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "sources" in message and message["sources"]:
                        with st.expander("📚 Sources"):
                            for source in message["sources"]:
                                pages = f" (pages {', '.join(map(str, source['pages']))})" if source['pages'] else ""
                                st.write(f"• **{source['source']}**{pages}")
            
            # Chat input
            if prompt := st.chat_input("Ask a question about your course notes..."):
                # Add user message
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Generate response
                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    sources_placeholder = st.empty()
                    
                    try:
                        # Stream response
                        full_response = ""
                        for chunk in st.session_state.rag_engine.query_stream(prompt, top_k=top_k):
                            full_response += chunk
                            message_placeholder.markdown(full_response + "▌")
                        
                        message_placeholder.markdown(full_response)
                        
                        # Get sources
                        result = st.session_state.rag_engine.query(prompt, top_k=top_k, stream=False)
                        sources = result.get('sources', [])
                        
                        if sources:
                            with sources_placeholder.expander("📚 Sources"):
                                for source in sources:
                                    pages = f" (pages {', '.join(map(str, source['pages']))})" if source['pages'] else ""
                                    st.write(f"• **{source['source']}**{pages}")
                        
                        # Add assistant message to history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": full_response,
                            "sources": sources
                        })
                        
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")
    
    with tab2:
        # Document upload interface
        st.header("Upload Course Notes")
        st.markdown("Upload your course notes in PDF, text, or markdown format.")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['pdf', 'txt', 'md', 'markdown', 'docx'],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, MD, DOCX"
        )
        
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                with st.spinner("Processing documents..."):
                    success = process_uploaded_files(uploaded_files)
                    if success:
                        st.success(f"Successfully processed {len(uploaded_files)} file(s)!")
                        st.session_state.documents_loaded = True
                        st.rerun()
        
        st.divider()
        
        # Directory upload option
        st.subheader("Or Load from Directory")
        directory_path = st.text_input(
            "Directory Path",
            value="data",
            help="Path to directory containing course notes"
        )
        
        if st.button("Load from Directory"):
            if os.path.exists(directory_path):
                with st.spinner("Processing directory..."):
                    success = process_directory(directory_path)
                    if success:
                        st.success("Successfully processed directory!")
                        st.session_state.documents_loaded = True
                        st.rerun()
            else:
                st.error(f"Directory not found: {directory_path}")


if __name__ == "__main__":
    main()

