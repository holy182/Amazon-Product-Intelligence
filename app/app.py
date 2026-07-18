from app.search import semantic_search, get_product_reviews
from app.recommender import (
    rank_products,
    recommend_similar_products
)
from app.sentiment import analyze_sentiment
from app.summarizer import summarize_reviews



def main():

    # -------------------------
    # User Query
    # -------------------------

    query = input(
        "What are you looking for? "
    )


    print("\nSearching products...\n")


    # -------------------------
    # Semantic Search
    # -------------------------

    products = semantic_search(
        query,
        k=20
    )
    from app.reranker import rerank


    products = rerank(
    query,
    products
)

    if products.empty:

        print(
            "No products found."
        )

        return



    # -------------------------
    # Product Ranking
    # -------------------------

    products = rank_products(
        products,
        intents=[]
    )


    # -------------------------
    # Search Results
    # -------------------------

    print(
        "\nTop Products:\n"
    )


    print(
        products[
            [
                "product_name",
                "rating",
                "discounted_price",
                "semantic_score",
                "final_score"
            ]
        ]
        .head(5)
    )



    # -------------------------
    # Selected Product
    # -------------------------

    top_product = products.iloc[0]


    product_id = (
        top_product["product_id"]
    )


    print(
        "\nSelected Product:"
    )

    print(
        top_product["product_name"]
    )



    # -------------------------
    # Similar Products
    # -------------------------

    print(
        "\nRecommended Products:\n"
    )


    recommendations = recommend_similar_products(
        product_id,
        n=5
    )


    print(
        recommendations
    )



    # -------------------------
    # Reviews
    # -------------------------

    reviews = get_product_reviews(
        product_id
    )


    print(
        f"\nTotal Reviews: {len(reviews)}"
    )


    if len(reviews) == 0:

        print(
            "No reviews available."
        )

        return



    # -------------------------
    # Sentiment Analysis
    # -------------------------

    sentiment = analyze_sentiment(
        reviews
    )


    print(
        "\nCustomer Sentiment:"
    )

    print(
        sentiment
    )



    # -------------------------
    # Review Summary
    # -------------------------

    summary = summarize_reviews(
        reviews
    )


    print(
        "\nAI Review Summary:\n"
    )

    print(
        summary
    )



if __name__ == "__main__":

    main()