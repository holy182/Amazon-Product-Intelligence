from sentence_transformers import CrossEncoder


model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def create_product_text(row):

    """
    Creates text representation dynamically
    from available product information.
    """

    fields = [
        "product_name",
        "about_product",
        "category"
    ]

    text_parts = []

    for field in fields:

        value = row.get(
            field,
            ""
        )

        if value:
            text_parts.append(
                str(value)
            )

    return " ".join(text_parts)



def rerank(query, products):

    """
    Cross encoder reranking.

    Input:
        query
        retrieved products dataframe

    Output:
        reranked dataframe
    """


    products = products.copy()


    pairs = []


    for _, row in products.iterrows():

        product_text = create_product_text(
            row
        )

        pairs.append(
            [
                query,
                product_text
            ]
        )


    scores = model.predict(
        pairs
    )


    products["rerank_score"] = scores


    return (
        products
        .sort_values(
            "rerank_score",
            ascending=False
        )
    )