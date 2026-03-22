import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

def run_rag_pipeline(pdf_path, query):
    # 1. Load Document
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # 2. Split Document
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # 3. Embed and Store
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)

    # 4. Initialize LLM
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0)

    # 5. Create Retrieval Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )

    # 6. Run Query
    response = qa_chain.invoke(query)
    return response["result"]

if __name__ == "__main__":
    # Example usage (Placeholder PDF path)
    # response = run_rag_pipeline("sample.pdf", "What is the main topic of this document?")
    # print(response)
    print("RAG Pipeline script ready. Please provide a PDF path and API Key in .env to run.")
