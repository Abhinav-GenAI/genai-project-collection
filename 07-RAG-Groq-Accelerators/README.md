# Project 07: RAG using Groq Accelerators

## Overview
Implementing a high-speed **Retrieval Augmented Generation (RAG)** pipeline using **Groq's LPU (Language Processing Unit)** accelerators for ultra-low latency inference.

## Key Features
- **High-Speed Inference**: Leverages Groq's specialized hardware for lightning-fast token generation.
- **Llama3 on Groq**: Integration of Llama3 70B/8B models hosted on Groq.
- **Optimized Retrieval**: Balanced RAG pipeline for both speed and accuracy.

## Tech Stack
- **Hardware/API**: Groq Cloud (LPU)
- **Framework**: LangChain / Groq SDK
- **Vector DB**: Pinecone / Qdrant
- **Language**: Python

## Performance
Groq significantly reduces the "Time to First Token" (TTFT) and overall generation time, making RAG applications feel instantaneous.
