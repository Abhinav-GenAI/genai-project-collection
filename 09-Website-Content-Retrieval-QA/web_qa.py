import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

load_dotenv()

def website_qa(url, query):
    # 1. Load website content
    loader = WebBaseLoader(url)
    data = loader.load()

    # 2. Split content
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(data)

    # 3. Store in FAISS
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(splits, embeddings)

    # 4. QA with LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())

    # 5. Invoke
    # response = qa.invoke(query)
    # return response["result"]
    print(f"Scrapped {url} successfully. Ready for QA.")

if __name__ == "__main__":
    # website_qa("https://example.com", "What is the summary of this page?")
    print("Website QA script ready. Ensure OPENAI_API_KEY is in .env.")
