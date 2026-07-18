from transformers import pipeline
import torch


device = 0 if torch.cuda.is_available() else -1


sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment",
    device=device
)



def analyze_sentiment(reviews):

    if not reviews:

        return {
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "total_reviews": 0
        }


    results = []


    for review in reviews:


        if not isinstance(review, str):
            continue


        review = review.strip()


        if len(review) < 10:
            continue


        output = sentiment_model(
            review[:512]
        )[0]


        label = output["label"]


        # Model labels:
        # LABEL_0 = negative
        # LABEL_1 = neutral
        # LABEL_2 = positive

        if label == "LABEL_0":
            results.append("negative")

        elif label == "LABEL_1":
            results.append("neutral")

        else:
            results.append("positive")



    total = len(results)


    if total == 0:

        return {
            "positive":0,
            "neutral":0,
            "negative":0,
            "total_reviews":0
        }



    return {

        "positive":
            round(
                results.count("positive")
                / total * 100,
                2
            ),

        "neutral":
            round(
                results.count("neutral")
                / total * 100,
                2
            ),

        "negative":
            round(
                results.count("negative")
                / total * 100,
                2
            ),

        "total_reviews": total

    }