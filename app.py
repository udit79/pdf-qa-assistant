import streamlit as st
import os
from utils.pdf_processor import PDFProcessor
from utils.vector_store import VectorStoreManager
from utils.qa_chain import QAChain
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF QA Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

def initialize_session_state():
    """Initialize session state variables"""
    if "vector_store_manager" not in st.session_state:
        st.session_state.vector_store_manager = None
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

def sidebar_configuration():
    """Sidebar for configuration and file upload"""
    st.sidebar.title("⚙️ Configuration")
    
    # OpenAI API Key
    api_key = st.sidebar.text_input(
        "OpenAI API Key",
        type="password",
        help="Enter your OpenAI API key"
    )
    
    # Vector Store Selection
    vector_store_type = st.sidebar.selectbox(
        "Vector Store Type",
        ["FAISS", "ChromaDB"],
        help="Choose between FAISS and ChromaDB for vector storage"
    )
    
    # Model Selection
    model_name = st.sidebar.selectbox(
        "LLM Model",
        ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
        help="Choose the language model"
    )
    
    # Advanced Settings
    with st.sidebar.expander("Advanced Settings"):
        chunk_size = st.slider("Chunk Size", 500, 2000, 1000)
        chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200)
        retrieval_k = st.slider("Retrieved Documents", 1, 10, 5)
        temperature = st.slider("Model Temperature", 0.0, 1.0, 0.0, 0.1)
    
    return api_key, vector_store_type, model_name, chunk_size, chunk_overlap, retrieval_k, temperature

def main():
    """Main application function"""
    initialize_session_state()
    
    # Title and description
    st.title("📄 PDF QA Assistant")
    st.markdown("""
    Upload PDF documents and ask questions about their content using AI-powered question answering.
    Built with **LangChain**, **ChromaDB/FAISS**, and **Streamlit**.
    """)
    
    # Sidebar configuration
    api_key, vector_store_type, model_name, chunk_size, chunk_overlap, retrieval_k, temperature = sidebar_configuration()
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("📤 Upload Documents")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True,
            help="Upload one or more PDF files to analyze"
        )
        
        if uploaded_files and api_key:
            if st.button("Process Documents", type="primary"):
                process_documents(uploaded_files, api_key, vector_store_type, chunk_size, chunk_overlap, retrieval_k, model_name, temperature)
        
        # Display processed files
        if st.session_state.processed_files:
            st.subheader("Processed Files")
            for filename in st.session_state.processed_files:
                st.write(f"✅ {filename}")
    
    with col2:
        st.header("💬 Ask Questions")
        
        if st.session_state.qa_chain:
            # Question input
            question = st.text_input(
                "Ask a question about your documents:",
                placeholder="What is the main topic of the document?"
            )
            
            if question:
                if st.button("Get Answer"):
                    get_answer(question)
            
            # Display chat history
            if st.session_state.chat_history:
                st.subheader("Chat History")
                for i, (q, a, sources) in enumerate(reversed(st.session_state.chat_history)):
                    with st.expander(f"Q: {q[:50]}..."):
                        st.write("**Answer:**", a)
                        if sources:
                            st.write("**Sources:**")
                            for j, source in enumerate(sources[:3]):
                                st.write(f"Source {j+1}: {source.page_content[:200]}...")
        else:
            st.info("Please upload and process PDF documents first.")

def process_documents(uploaded_files, api_key, vector_store_type, chunk_size, chunk_overlap, retrieval_k, model_name, temperature):
    """Process uploaded PDF documents"""
    try:
        with st.spinner("Processing documents..."):
            # Initialize PDF processor
            pdf_processor = PDFProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            
            # Initialize vector store manager
            vector_store_manager = VectorStoreManager()
            
            # Process each PDF
            all_documents = []
            processed_filenames = []
            
            for uploaded_file in uploaded_files:
                try:
                    documents = pdf_processor.process_pdf(uploaded_file, uploaded_file.name)
                    all_documents.extend(documents)
                    processed_filenames.append(uploaded_file.name)
                except Exception as e:
                    st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                    continue
            
            if not all_documents:
                st.error("No documents were successfully processed.")
                return
            
            # Create vector store
            if vector_store_type == "FAISS":
                vector_store = vector_store_manager.create_faiss_store(all_documents)
            else:
                vector_store = vector_store_manager.create_chromadb_store(all_documents)
            
            if vector_store:
                # Initialize QA chain
                qa_chain = QAChain(api_key, model_name, temperature)
                retriever = vector_store_manager.as_retriever({"k": retrieval_k})
                qa_chain.create_qa_chain(retriever)
                
                # Update session state
                st.session_state.vector_store_manager = vector_store_manager
                st.session_state.qa_chain = qa_chain
                st.session_state.processed_files = processed_filenames
                
                st.success(f"Successfully processed {len(processed_filenames)} documents!")
            else:
                st.error("Failed to create vector store.")
                
    except Exception as e:
        st.error(f"Error processing documents: {str(e)}")

def get_answer(question):
    """Get answer for a question"""
    try:
        with st.spinner("Thinking..."):
            result = st.session_state.qa_chain.ask_question(question)
            
            # Display answer
            st.write("**Answer:**")
            st.write(result["answer"])
            
            # Display sources
            if result["source_documents"]:
                st.write("**Sources:**")
                for i, doc in enumerate(result["source_documents"][:3]):
                    with st.expander(f"Source {i+1}"):
                        st.write(doc.page_content)
                        if doc.metadata:
                            st.write("**Metadata:**", doc.metadata)
            
            # Add to chat history
            st.session_state.chat_history.append((
                question, 
                result["answer"], 
                result["source_documents"]
            ))
            
    except Exception as e:
        st.error(f"Error getting answer: {str(e)}")

if __name__ == "__main__":
    main()
