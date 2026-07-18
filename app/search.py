import numpy as np
import pandas as pd
import faiss

from sentence_transformers import SentenceTransformer


model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


df = pd.read_pickle(
    "models/products.pkl"
)


index = faiss.read_index(
    "models/faiss.index"
)


category_embeddings = np.load(
    "models/categories.npy"
)


categories = pd.read_pickle(
    "models/categories.pkl"
).tolist()



def detect_category(query):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )


    scores = (
        category_embeddings 
        @ query_embedding
    )


    best = np.argmax(scores)


    return categories[best]



def semantic_search(query, k=20):


    category = detect_category(query)


    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )


    distances, indices = index.search(
        np.array([query_embedding]),
        k
    )


    results = df.iloc[
        indices[0]
    ].copy()



    # category filtering

    results = results[
        results["category"]
        .str.contains(
            category.split("|")[0],
            case=False,
            na=False
        )
    ]



    results["semantic_score"] = distances[0][:len(results)]


    return results
def get_product_reviews(product_id):

    reviews = df[
        df["product_id"] == product_id
    ]


    if reviews.empty:
        return []


    return reviews[
        "review_content"
    ].dropna().tolist()