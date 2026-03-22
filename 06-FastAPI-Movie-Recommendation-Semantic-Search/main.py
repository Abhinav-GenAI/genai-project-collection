from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Movie Recommender API")

# 1. Load Embedding Model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Mock Dataset (In production, load from DB)
MOVIES = [
    {"id": 1, "title": "Inception", "description": "A thief who steals corporate secrets through the use of dream-sharing technology."},
    {"id": 2, "title": "The Matrix", "description": "A computer hacker learns from mysterious rebels about the true nature of his reality."},
    {"id": 3, "title": "The Godfather", "description": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son."},
    {"id": 4, "title": "Interstellar", "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival."},
    {"id": 5, "title": "Toy Story", "description": "A cowboy doll is profoundly threatened and jealous when a new spaceman figure renders him second-best in a boy's room."},
]

# 3. Pre-calculate Embeddings
movie_descriptions = [m["description"] for m in MOVIES]
movie_embeddings = model.encode(movie_descriptions)

class Query(BaseModel):
    text: str
    top_k: int = 3

@app.get("/")
def read_root():
    return {"message": "Welcome to the Movie Recommender API"}

@app.post("/recommend")
def recommend_movies(query: Query):
    # a. Embed Query
    query_embedding = model.encode([query.text])
    
    # b. Calculate Cosine Similarity
    similarities = cosine_similarity(query_embedding, movie_embeddings)[0]
    
    # c. Sort and Return Top K
    sorted_indices = np.argsort(similarities)[::-1]
    top_indices = sorted_indices[:query.top_k]
    
    recommendations = []
    for idx in top_indices:
        recommendations.append({
            "movie": MOVIES[idx],
            "score": float(similarities[idx])
        })
    
    return {"recommendations": recommendations}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
