# PDF QA Assistant 📄🤖

An AI-powered PDF Question Answering system built with LangChain, ChromaDB/FAISS, and Streamlit.

## Features

- 📤 Upload multiple PDF documents
- 🧠 AI-powered question answering using OpenAI GPT models
- 🔍 Vector similarity search with ChromaDB or FAISS
- 💬 Interactive chat interface
- 📚 Source attribution and document references
- ⚙️ Configurable parameters (chunk size, model selection, etc.)

## Technologies Used

- **LangChain** - Framework for LLM applications
- **ChromaDB/FAISS** - Vector databases for similarity search
- **Streamlit** - Web application framework
- **OpenAI GPT** - Language model for question answering
- **PyPDF2** - PDF text extraction

## Installation

1. Clone the repository:
git clone https://github.com/yourusername/pdf-qa-assistant.git

2. Create a virtual environment:
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

3. Install dependencies:
pip install -r requirements.txt

4. Set up environment variables:
cp .env.example .env
