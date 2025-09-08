import PyPDF2
import io
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class PDFProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def extract_text_from_pdf(self, pdf_file) -> str:
        """Extract text from uploaded PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def chunk_text(self, text: str, metadata: dict = None) -> List[Document]:
        """Split text into chunks and create Document objects"""
        if not text.strip():
            raise ValueError("No text content found in PDF")
        
        chunks = self.text_splitter.split_text(text)
        documents = []
        
        for i, chunk in enumerate(chunks):
            doc_metadata = metadata or {}
            doc_metadata.update({"chunk_id": i, "chunk_size": len(chunk)})
            documents.append(Document(page_content=chunk, metadata=doc_metadata))
        
        return documents
    
    def process_pdf(self, pdf_file, filename: str = None) -> List[Document]:
        """Complete PDF processing pipeline"""
        # Extract text
        text = self.extract_text_from_pdf(pdf_file)
        
        # Create metadata
        metadata = {
            "source": filename or "uploaded_pdf",
            "total_length": len(text)
        }
        
        # Chunk text
        documents = self.chunk_text(text, metadata)
        
        return documents
