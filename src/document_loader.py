"""Document loader for multiple file formats."""

import os
from typing import List, Dict, Any
from pathlib import Path
import pypdf
from docx import Document as DocxDocument
import markdown


class Document:
    """Represents a loaded document with metadata."""
    
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata
    
    def __repr__(self):
        return f"Document(source={self.metadata.get('source')}, length={len(self.content)})"


class DocumentLoader:
    """Loads documents from various file formats."""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.md', '.markdown', '.docx', '.doc'}
    
    @staticmethod
    def load_pdf(file_path: str) -> List[Document]:
        """Load PDF file and extract text with page numbers."""
        documents = []
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages, start=1):
                    text = page.extract_text()
                    if text.strip():
                        documents.append(Document(
                            content=text,
                            metadata={
                                'source': os.path.basename(file_path),
                                'file_path': file_path,
                                'page_number': page_num,
                                'file_type': 'pdf',
                                'total_pages': len(pdf_reader.pages)
                            }
                        ))
        except Exception as e:
            raise ValueError(f"Error loading PDF {file_path}: {str(e)}")
        
        return documents
    
    @staticmethod
    def load_text(file_path: str) -> Document:
        """Load plain text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as file:
                content = file.read()
        
        return Document(
            content=content,
            metadata={
                'source': os.path.basename(file_path),
                'file_path': file_path,
                'file_type': 'text',
            }
        )
    
    @staticmethod
    def load_markdown(file_path: str) -> Document:
        """Load markdown file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as file:
                content = file.read()
        
        return Document(
            content=content,
            metadata={
                'source': os.path.basename(file_path),
                'file_path': file_path,
                'file_type': 'markdown',
            }
        )
    
    @staticmethod
    def load_docx(file_path: str) -> Document:
        """Load DOCX file."""
        try:
            doc = DocxDocument(file_path)
            paragraphs = [para.text for para in doc.paragraphs]
            content = '\n\n'.join(paragraphs)
        except Exception as e:
            raise ValueError(f"Error loading DOCX {file_path}: {str(e)}")
        
        return Document(
            content=content,
            metadata={
                'source': os.path.basename(file_path),
                'file_path': file_path,
                'file_type': 'docx',
            }
        )
    
    @classmethod
    def load_file(cls, file_path: str) -> List[Document]:
        """
        Load a file based on its extension.
        
        Returns:
            List of Document objects (PDFs return multiple, others return single)
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            return cls.load_pdf(str(file_path))
        elif extension == '.txt':
            return [cls.load_text(str(file_path))]
        elif extension in {'.md', '.markdown'}:
            return [cls.load_markdown(str(file_path))]
        elif extension in {'.docx', '.doc'}:
            return [cls.load_docx(str(file_path))]
        else:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported types: {cls.SUPPORTED_EXTENSIONS}"
            )
    
    @classmethod
    def load_directory(cls, directory_path: str) -> List[Document]:
        """Load all supported files from a directory."""
        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"Directory not found: {directory_path}")
        
        all_documents = []
        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in cls.SUPPORTED_EXTENSIONS:
                try:
                    documents = cls.load_file(str(file_path))
                    all_documents.extend(documents)
                except Exception as e:
                    print(f"Warning: Failed to load {file_path}: {str(e)}")
                    continue
        
        return all_documents

