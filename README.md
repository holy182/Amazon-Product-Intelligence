# 🛒 Amazon Product Intelligence

An AI-powered product discovery and recommendation system that combines **semantic search**, **vector similarity search**, **hybrid ranking**, **product recommendations**, **sentiment analysis**, and **AI-generated review summaries** to help users find relevant Amazon products using natural language.

Built using **Sentence Transformers**, **FAISS**, **Hugging Face Transformers**, and **Streamlit**.

![Dashboard](assets/main-ui.png)

---

## Features

### Semantic Product Search
Search using natural language instead of exact keywords.

Examples:

- Gaming headphones
- Budget wireless mouse
- Bluetooth speaker for travel
- Laptop for programming
- Mechanical keyboard

---

### Vector Search with FAISS

![Search](assets/search.png)

Product descriptions are converted into embeddings using **Sentence Transformers** and indexed using **FAISS** for fast semantic retrieval.

---

### Hybrid Ranking

Search results are ranked using multiple signals including:

- Semantic similarity
- Product popularity
- Product ratings

This produces more relevant recommendations than semantic similarity alone.

---

### Similar Product Recommendation

![Recommend](assets/recommend.png)

After selecting the best matching product, the system recommends similar products using embedding similarity.

---

### Customer Sentiment Analysis

Customer reviews are classified into:

- Positive
- Neutral
- Negative

The application displays overall sentiment distribution for each product.

---

### AI Review Summarization

Instead of reading hundreds of reviews, users receive an AI-generated summary highlighting:

- Common positives
- Common complaints
- Overall customer opinion

![AI Review Summary](assets/ai-review.png)

![Selected Product](assets/selected-product.png)

---

## Project Architecture

```
User Query
     │
     ▼
Sentence Transformer
     │
     ▼
Query Embedding
     │
     ▼
FAISS Vector Search
     │
     ▼
Top Matching Products
     │
     ▼
Hybrid Ranking
     │
     ▼
Best Product
     │
     ├─────────────► Similar Products
     │
     ├─────────────► Sentiment Analysis
     │
     └─────────────► AI Review Summary
```

---

## Tech Stack

### AI / Machine Learning

- Sentence Transformers
- FAISS
- Hugging Face Transformers
- Scikit-learn

### Data Processing

- Pandas
- NumPy

### Frontend

- Streamlit

### Language

- Python

---

## Project Structure

```
Amazon-Product-Intelligence
│
├── app/
│   ├── app.py
│   ├── search.py
│   ├── recommender.py
│   ├── reranker.py
│   ├── sentiment.py
│   ├── summarizer.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── embeddings.npy
│   ├── faiss.index
│   └── products.pkl
│
├── notebooks/
│
├── streamlit_app.py
│
├── requirements.txt
│
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/holy182/Amazon-Product-Intelligence.git

cd Amazon-Product-Intelligence
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Linux / Mac

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run streamlit_app.py
```

---

## Example Searches

- Gaming headset
- Wireless earbuds
- Bluetooth speaker
- Mechanical keyboard
- Gaming mouse
- External SSD
- Smartwatch
- Office chair
- USB microphone
- Laptop stand

---

## Dataset

This project uses the **Amazon Products and Reviews Dataset**, containing product metadata and customer reviews.

The dataset includes:

- Product names
- Categories
- Prices
- Ratings
- Rating counts
- Product descriptions
- Customer reviews
- Product images
- Product links

---

## License

This project is licensed under the MIT License.

---

## Author

**Brijesh Chettri**

MBA (AI & ML)

GitHub: https://github.com/holy182

LinkedIn: https://www.linkedin.com/in/brijesh-chettri-07a26a206/