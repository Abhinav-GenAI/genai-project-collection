import os
from langchain_community.vectorstores import FAISS, Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document

# 1. Setup Data
docs = [
    Document(page_content="ChromaDB is an AI-native open-source vector database.", metadata={"source": "chroma"}),
    Document(page_content="FAISS is a library for efficient similarity search and clustering of dense vectors.", metadata={"source": "faiss"})
]
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def run_faiss():
    print("\n--- FAISS Implementation ---")
    vectorstore = FAISS.from_documents(docs, embeddings)
    results = vectorstore.similarity_search("Tell me about FAISS")
    print("Query Result:", results[0].page_content)

def run_chroma():
    print("\n--- ChromaDB Implementation ---")
    # Persistent storage example
    persist_directory = "./chroma_db"
    vectorstore = Chroma.from_documents(
        documents=docs, 
        embedding=embeddings,
        persist_directory=persist_directory
    )
    results = vectorstore.similarity_search("Tell me about ChromaDB")
    print("Query Result:", results[0].page_content)

if __name__ == "__main__":
    run_faiss()
    run_chroma()
    print("\nBoth implementations completed successfully.")
