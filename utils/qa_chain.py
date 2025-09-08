from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from typing import Dict, Any
import streamlit as st

class QAChain:
    def __init__(self, api_key: str, model_name: str = "gpt-3.5-turbo", temperature: float = 0):
        self.llm = ChatOpenAI(
            openai_api_key=api_key,
            model_name=model_name,
            temperature=temperature
        )
        self.qa_chain = None
    
    def create_qa_chain(self, retriever, chain_type: str = "stuff"):
        """Create RetrievalQA chain"""
        
        # Custom prompt template
        prompt_template = """
        You are a helpful assistant that answers questions based on the provided PDF document context.
        
        Context: {context}
        
        Question: {question}
        
        Instructions:
        1. Answer the question based primarily on the provided context
        2. If the context doesn't contain enough information, say so clearly
        3. Be concise and accurate
        4. Cite specific parts of the context when possible
        
        Answer:
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type=chain_type,
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        return self.qa_chain
    
    def ask_question(self, question: str) -> Dict[str, Any]:
        """Ask a question and get answer with sources"""
        if not self.qa_chain:
            raise ValueError("QA chain not initialized. Call create_qa_chain first.")
        
        try:
            result = self.qa_chain({"query": question})
            return {
                "answer": result["result"],
                "source_documents": result["source_documents"],
                "question": question
            }
        except Exception as e:
            st.error(f"Error processing question: {str(e)}")
            return {
                "answer": "Sorry, I encountered an error processing your question.",
                "source_documents": [],
                "question": question
            }
