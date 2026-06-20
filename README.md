# RAG Document Q&A Chatbot

A Retrieval-Augmented Generation (RAG) pipeline that answers questions 
from any PDF document using semantic search and LLMs.

## Tech Stack
- Python
- LangChain
- FAISS (Vector Database)
- HuggingFace Sentence Embeddings
- Groq API (Llama 3.3)

## Architecture
PDF → Text Chunking → Vector Embeddings → FAISS Index → Semantic Retrieval → LLM Answer

## Features
- Context-aware responses grounded in document content
- Semantic vector search using FAISS
- Free LLM inference via Groq
- Works with any PDF document

## How to Run
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Groq API key to `.env` file as `GROQ_API_KEY=your_key`
4. Run: `python rag_chatbot.py`