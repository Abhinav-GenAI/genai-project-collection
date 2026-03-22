# Project 06: FastAPI Movie Recommendation System

## Overview
A high-performance recommendation engine using **Semantic Search** and **Cosine Similarity** to suggest movies based on user preferences.

## Key Features
- **FastAPI Endpoints**: RESTful API for fetching recommendations.
- **Semantic Search**: Searches movies by meaning, not just keywords.
- **Similarity Matching**: Calculation of Cosine Similarity between user query and movie metadata.

## Tech Stack
- **Backend**: FastAPI
- **Embeddings**: Sentence-Transformers (HuggingFace)
- **Matrix Library**: NumPy / PyTorch
- **Compute**: Scikit-learn for Cosine Similarity

## How it Works
The system converts movie descriptions into high-dimensional vectors. When a user provides a query or selects a movie, the system calculates the distance to other movie vectors and returns the closest matches.
