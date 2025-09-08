import chromadb
import faiss
import numpy as np
import os
from typing import List, Optional
from langchain.vectorstores import Chroma, FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
import streamlit as st

class VectorStoreManager:
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'}
        )
        self.vector_store = None
        self.store_type = None
    
    def create_chromadb_store(self, documents: List[Document], collection_name: str = "pdf_collection"):
        """Create ChromaDB vector store"""
        try:
            # Create persistent ChromaDB client
            chroma_client = chromadb.PersistentClient(path="./data/chroma_db")
            
            # Create vector store
            self.vector_store = Chroma(
                client=chroma_client,
                collection_name=collection_name,
                embedding_function=self.embeddings,
            )
            
            # Add documents
            self.vector_store.add_documents(documents)
            self.store_type = "chroma"
            
            return self.vector_store
            
        except Exception as e:
            st.error(f"Error creating ChromaDB store: {str(e)}")
            return None
    
    def create_faiss_store(self, documents: List[Document]):
        """Create FAISS vector store"""
        try:
            # Create FAISS vector store
            self.vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            self.store_type = "faiss"
            
            # Save to disk
            os.makedirs("./data", exist_ok=True)
            self.vector_store.save_local("./data/faiss_index")
            
            return self.vector_store
            
        except Exception as e:
            st.error(f"Error creating FAISS store: {str(e)}")
            return None
    
    def load_existing_store(self, store_type: str = "faiss"):
        """Load existing vector store"""
        try:
            if store_type == "faiss" and os.path.exists("./data/faiss_index"):
                self.vector_store = FAISS.load_local(
                    "./data/faiss_index", 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                self.store_type = "faiss"
                return self.vector_store
            elif store_type == "chroma" and os.path.exists("./data/chroma_db"):
                chroma_client = chromadb.PersistentClient(path="./data/chroma_db")
                self.vector_store = Chroma(
                    client=chroma_client,
                    collection_name="pdf_collection",
                    embedding_function=self.embeddings,
                )
                self.store_type = "chroma"
                return self.vector_store
        except Exception as e:
            st.warning(f"Could not load existing store: {str(e)}")
        
        return None
    
    def add_documents(self, documents: List[Document]):
        """Add new documents to existing vector store"""
        if self.vector_store:
            self.vector_store.add_documents(documents)
            if self.store_type == "faiss":
                self.vector_store.save_local("./data/faiss_index")
    
    def similarity_search(self, query: str, k: int = 5):
        """Perform similarity search"""
        if self.vector_store:
            return self.vector_store.similarity_search(query, k=k)
        return []
    
    def as_retriever(self, search_kwargs: dict = None):
        """Return retriever interface"""
        if self.vector_store:
            kwargs = search_kwargs or {"k": 5}
            return self.vector_store.as_retriever(search_kwargs=kwargs)
        return None
