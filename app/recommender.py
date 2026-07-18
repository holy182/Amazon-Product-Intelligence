import numpy as np
import pandas as pd

from app.search import model, index, df


# -------------------------
# Popularity Calculation
# -------------------------

def calculate_popularity(df):

    rating = (
        df["rating"]
        .astype(float)
    )

    rating_count = (
        df["rating_count"]
        .astype(str)
        .str.replace(",", "")
        .astype(float)
    )

    popularity = (
        rating *
        np.log1p(rating_count)
    )

    return (
        popularity /
        popularity.max()
    )


# -------------------------
# Intent Matching
# -------------------------

def calculate_intent_score(row, intents):

    if not intents:
        return 0


    text = (

        str(row.get("product_name", ""))
        + " "
        + str(row.get("about_product", ""))
        + " "
        + str(row.get("category", ""))

    ).lower()


    matches = 0


    for intent in intents:

        if intent.lower() in text:
            matches += 1


    return matches / len(intents)



# -------------------------
# Product Ranking
# -------------------------

def rank_products(
        df,
        intents=None
):

    df = df.copy()


    # Popularity

    df["popularity_score"] = (
        calculate_popularity(df)
    )


    # Intent score

    df["intent_score"] = df.apply(
        lambda row:
        calculate_intent_score(
            row,
            intents
        ),
        axis=1
    )


    # Hybrid ranking

    df["final_score"] = (

    df["semantic_score"] * 0.85 +

    df["popularity_score"] * 0.15
)



    return (
        df.sort_values(
            "final_score",
            ascending=False
        )
    )



# -------------------------
# Similar Product Recommendation
# -------------------------

def recommend_similar_products(
        product_id,
        n=5
):

    """
    Finds similar products using FAISS embeddings.
    """


    product_row = df[
        df["product_id"] == product_id
    ]


    if product_row.empty:

        return pd.DataFrame()



    product = product_row.iloc[0]


    # Use same text used during FAISS creation

    product_text = (

        str(product.get("product_name", ""))
        + " "
        + str(product.get("category", ""))
        + " "
        + str(product.get("about_product", ""))
        + " "
        + str(product.get("review_title", ""))
        + " "
        + str(product.get("review_content", ""))

    )


    embedding = model.encode(
        [
            product_text
        ],
        normalize_embeddings=True
    )


    distances, indices = index.search(
        embedding,
        n + 1
    )


    recommendations = df.iloc[
        indices[0]
    ].copy()


    recommendations["similarity_score"] = (
        distances[0]
    )


    # remove original product

    recommendations = recommendations[
        recommendations["product_id"] != product_id
    ]


    return recommendations[
        [
            "product_name",
            "category",
            "rating",
            "discounted_price",
            "similarity_score"
        ]
    ].head(n)