from transformers import pipeline


classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)


PRODUCT_TYPES = [
    "headphones",
    "earbuds",
    "speakers",
    "smartwatch",
    "keyboard",
    "mouse",
    "laptop",
    "mobile phone"
]


def classify_product(category):

    result = classifier(
        category,
        PRODUCT_TYPES
    )


    return result["labels"][0]