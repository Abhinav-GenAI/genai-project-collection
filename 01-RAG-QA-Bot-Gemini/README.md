# Project 01: RAG Q&A Application with Gemini

## Overview
A powerful Question & Answering application that uses **Retrieval Augmented Generation (RAG)** to provide context-aware answers from local documents using Google's **Gemini Pro** model.

## Key Features
- **Document Processing**: Ingest PDF, TXT, and MD files.
- **Semantic Search**: Uses Google Generative AI Embeddings to find relevant context.
- **Contextual QA**: Generates answers grounded in the provided documents to minimize hallucinations.

## Tech Stack
- **LLM**: Google Gemini Pro
- **Framework**: LangChain
- **Vector Store**: FAISS
- **Language**: Python

## Architecture
1. **Load**: Read documents using PyPDFLoader.
2. **Split**: Break text into manageable chunks.
3. **Embed**: Convert text into vectors using Gemini Embeddings.
4. **Retrieve**: Find chunks similar to the user query.
5. **Generate**: Pass context and query to Gemini for the final answer.
