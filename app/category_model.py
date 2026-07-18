import numpy as np

from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


@lru_cache()
def load_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


model = load_model()



def prepare_categories(df):

    """
    Creates embeddings for all product categories.

    Input:
        Product dataframe

    Output:
        categories list + category embeddings
    """

    categories = (
        df["category"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


    category_embeddings = model.encode(
        categories,
        normalize_embeddings=True
    )


    return categories, category_embeddings



def classify_category(
        query,
        categories,
        category_embeddings,
        threshold=0.35
):

    """
    Predicts the most relevant product category
    using semantic similarity.

    Input:
        User query

    Output:
        Predicted category + confidence score
    """


    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )


    similarity = cosine_similarity(
        query_embedding,
        category_embeddings
    )[0]


    best_index = np.argmax(
        similarity
    )


    confidence = similarity[best_index]


    if confidence < threshold:

        return (
            "Unknown",
            float(confidence)
        )


    return (
        categories[best_index],
        float(confidence)
    )