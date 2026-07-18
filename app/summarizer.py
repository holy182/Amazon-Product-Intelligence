from transformers import pipeline
import torch

from functools import lru_cache



# -----------------------------
# Load summarization model
# -----------------------------

@lru_cache()
def load_summarizer():

    device = 0 if torch.cuda.is_available() else -1


    return pipeline(
        "summarization",
        model="facebook/bart-large-cnn",
        device=device
    )



summarizer = load_summarizer()



# -----------------------------
# Review Cleaning
# -----------------------------

def clean_reviews(reviews):

    cleaned = []


    for review in reviews:

        if isinstance(review, str):

            review = review.strip()


            if len(review) > 30:

                cleaned.append(review)


    return cleaned




# -----------------------------
# Review Summarization
# -----------------------------

def summarize_reviews(reviews):


    reviews = clean_reviews(
        reviews
    )


    if not reviews:

        return (
            "No review information available."
        )



    # Keep enough reviews for diversity

    selected_reviews = reviews[:15]


    combined_text = " ".join(
        selected_reviews
    )


    # BART input limitation

    combined_text = combined_text[:4000]



    summary = summarizer(
        combined_text,
        max_length=120,
        min_length=40,
        do_sample=False
    )[0]["summary_text"]



    result = f"""
AI Review Summary
-----------------

{summary}


Analysis based on:
{len(reviews)} customer reviews
"""


    return result