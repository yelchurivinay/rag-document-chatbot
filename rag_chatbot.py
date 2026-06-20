from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

# 1. Load PDF
loader = PyPDFLoader(r"C:\Users\HP\Desktop\rag_chatbot\resume.pdf")
documents = loader.load()

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

# 3. Create vector store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

# 4. Connect Groq LLM
import os
llm = ChatGroq(
    groq_api_key=os.environ.get("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)

# 5. Chat loop (no RetrievalQA needed)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("\n✅ RAG Chatbot Ready! Ask anything about your PDF. Type 'quit' to exit.\n")
while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    
    # Get relevant chunks
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Ask LLM with context
    prompt = f"""Use the following context to answer the question.
    
Context:
{context}

Question: {question}

Answer:"""
    
    response = llm.invoke(prompt)
    print(f"\nBot: {response.content}\n")