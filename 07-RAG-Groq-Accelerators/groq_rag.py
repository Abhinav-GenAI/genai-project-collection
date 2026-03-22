import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA

load_dotenv()

def main():
    # 1. Initialize Groq LLM
    # Get API key from https://console.groq.com/
    llm = ChatGroq(
        model="llama3-70b-8192",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    # 2. Sample Data
    text = """Groq is a startup specializing in LPUs (Language Processing Units). 
    Their architecture is designed specifically for the sequential nature of LLM inference, 
    allowing for significantly higher throughput compared to traditional GPUs."""
    
    with open("temp_data.txt", "w") as f:
        f.write(text)

    # 3. RAG Setup
    loader = TextLoader("temp_data.txt")
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)

    # 4. QA Chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )

    # 5. Query
    query = "What makes Groq different from GPUs?"
    # response = qa.invoke(query)
    # print(response["result"])
    print("Groq RAG script ready. Ensure GROQ_API_KEY is in .env.")

if __name__ == "__main__":
    main()
