import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('intfloat/multilingual-e5-base')

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "api_vector_db.pkl")

api_vector_database = None

def load_db():
    """
    Loads the API embedding database into memory.

    The database is loaded lazily, meaning it is read from disk only on the
    first call. Subsequent calls return the cached database instance, avoiding
    unnecessary file I/O and improving performance.

    Returns:
        list: Collection of API entries containing their embeddings and
        associated metadata.
    """
    global api_vector_database
    if api_vector_database is None:
        with open(DB_PATH, "rb") as f:
            api_vector_database = pickle.load(f)
    return api_vector_database

def get_query_embedding(user_query):
    """
    Generates a semantic embedding for a user's natural language query.

    The query is prefixed with the E5 retrieval instruction ("query:")
    to match the embedding format used during API indexing.

    Args:
        user_query (str): User's input prompt.

    Returns:
        numpy.ndarray: Dense vector representation of the query.
    """
    return model.encode(f"query: {user_query}")

def calculate_cosine_similarity(vec1, vec2):
    """
    Computes the cosine similarity between two embedding vectors.

    Cosine similarity measures how semantically similar two vectors are,
    producing values between -1 and 1, where higher values indicate greater
    similarity.

    Args:
        vec1 (numpy.ndarray): First embedding vector.
        vec2 (numpy.ndarray): Second embedding vector.

    Returns:
        float: Cosine similarity score between the two vectors.
    """
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def find_best_matching_apis(user_query, top_k = 4):
    """
    Finds the API definitions that best match a user's request.

    The function generates an embedding for the user's query, compares it
    against all stored API embeddings using cosine similarity, ranks the
    results by similarity score, and returns the top matching APIs.

    Args:
        user_query (str): User's natural language request.
        top_k (int, optional): Number of matching APIs to return.
            Defaults to 4.

    Returns:
        list: A list of dictionaries containing the highest-ranked API
        matches, their similarity scores, and the original API metadata.
    """
    db = load_db()
    query_embedding = get_query_embedding(user_query)
    scores = []
    
    for api in db:
        score = calculate_cosine_similarity(query_embedding, api["vector"])
        scores.append({
            "name": api["name"],
            "endpoint": api["endpoint"],
            "score": float(score),
            "raw_json": api["raw_json"],
        })
    scores = sorted(scores, key=lambda x: x["score"], reverse=True)
    return scores[:top_k]