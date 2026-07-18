import streamlit as st
import pandas as pd

from app.search import (
    semantic_search,
    get_product_reviews,
)

from app.recommender import (
    rank_products,
    recommend_similar_products,
)

from app.sentiment import (
    analyze_sentiment,
)

from app.summarizer import (
    summarize_reviews,
)


# =========================================================
# Page Config
# =========================================================

st.set_page_config(
    page_title="Amazon Product Intelligence",
    page_icon=":shopping_bags:",
    layout="wide",
)


# =========================================================
# Amazon-inspired CSS
# =========================================================

st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --amazon-dark: #131921;
            --amazon-navy: #232F3E;
            --amazon-orange: #FF9900;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, Arial, sans-serif !important;
        }

        /* Lock the app to a consistent dark theme so contrast is always
           predictable, regardless of the visitor's system/browser theme. */
        .stApp {
            background-color: #0F1111;
            --text-color: #EAEDED;
            --background-color: #0F1111;
            --secondary-background-color: #1A222C;
        }

        /* Hide default streamlit chrome */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        .block-container {
            padding-top: 1.5rem;
            max-width: 1300px;
        }

        /* Header bar */
        .amazon-header {
            background-color: var(--amazon-dark);
            padding: 18px 28px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .amazon-wordmark {
            font-size: 1.9rem;
            font-weight: 800;
            color: white;
            letter-spacing: -0.5px;
            position: relative;
            display: inline-block;
            line-height: 1;
        }
        .amazon-wordmark span {
            color: var(--amazon-orange);
        }
        .amazon-wordmark::after {
            content: "";
            position: absolute;
            left: 3px;
            bottom: -7px;
            width: 70%;
            height: 8px;
            border-bottom: 3px solid var(--amazon-orange);
            border-radius: 50%;
            transform: rotate(2deg);
        }
        .amazon-header h1 {
            color: white;
            font-size: 1.1rem;
            font-weight: 600;
            margin: 10px 0 0 0;
        }
        .amazon-header p {
            color: #d5d9d9;
            margin: 2px 0 0 0;
            font-size: 0.9rem;
        }

        /* Search input */
        div[data-testid="stTextInput"] input {
            border: 2px solid var(--amazon-orange) !important;
            border-radius: 6px !important;
            padding: 12px !important;
            font-size: 1.05rem !important;
        }

        /* Card container */
        .card {
            background: #1A222C;
            color: #EAEDED;
            border: 1px solid #2C3A4B;
            border-radius: 10px;
            padding: 16px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.4);
            height: 100%;
        }

        .rating-badge {
            display: inline-block;
            background-color: #007600;
            color: white;
            font-weight: 600;
            font-size: 0.8rem;
            padding: 3px 8px;
            border-radius: 4px;
        }

        .price-tag {
            color: #FF9900;
            font-size: 1.3rem;
            font-weight: 700;
        }

        .score-pill {
            display: inline-block;
            background-color: var(--amazon-orange);
            color: #0F1111;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 10px;
            margin-top: 4px;
        }

        .sentiment-card {
            border-radius: 10px;
            padding: 14px;
            text-align: center;
            color: white;
        }
        .sentiment-positive { background-color: #067D62; }
        .sentiment-neutral  { background-color: #767676; }
        .sentiment-negative { background-color: #C7511F; }

        .ai-summary-card {
            background: linear-gradient(135deg, var(--amazon-navy), var(--amazon-dark));
            color: #f0f0f0;
            border-radius: 12px;
            padding: 20px;
            border-left: 5px solid var(--amazon-orange);
        }
        .ai-summary-card h4 {
            color: var(--amazon-orange);
            margin-top: 0;
        }

        .product-name-small {
            font-size: 0.85rem;
            font-weight: 600;
            min-height: 48px;
            overflow: hidden;
            color: #EAEDED !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# Header
# =========================================================

st.markdown(
    """
    <div class="amazon-header">
        <div>
            <div class="amazon-wordmark">amazon<span>.</span></div>
            <h1>Product Intelligence</h1>
            <p>AI-powered product search, recommendations & review analysis</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# Helpers
# =========================================================

PLACEHOLDER_IMG = "https://via.placeholder.com/300x300.png?text=No+Image"


def safe_image(url: str) -> str:
    if isinstance(url, str) and url.strip().startswith("http"):
        return url
    return PLACEHOLDER_IMG


def render_rating_badge(rating) -> str:
    try:
        r = float(rating)
    except (TypeError, ValueError):
        r = 0.0
    return f'<span class="rating-badge">{r:.1f} \u2605</span>'


def render_sentiment_cards(sentiment: dict):
    pos = sentiment.get("positive", 0)
    neu = sentiment.get("neutral", 0)
    neg = sentiment.get("negative", 0)
    total = sentiment.get("total_reviews", 0)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f"""<div class="sentiment-card sentiment-positive">
                    <div style="font-size:1.6rem;">{pos:.0f}%</div>
                    <div>Positive</div>
                </div>""",
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""<div class="sentiment-card sentiment-neutral">
                    <div style="font-size:1.6rem;">{neu:.0f}%</div>
                    <div>Neutral</div>
                </div>""",
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            f"""<div class="sentiment-card sentiment-negative">
                    <div style="font-size:1.6rem;">{neg:.0f}%</div>
                    <div>Negative</div>
                </div>""",
            unsafe_allow_html=True,
        )

    if total and total < 5:
        st.caption(f"Note: based on only {int(total)} review(s) — may not be representative.")
    else:
        st.caption(f"Based on {int(total)} customer review(s).")


# =========================================================
# Search
# =========================================================

query = st.text_input(
    "What are you looking for?",
    placeholder="e.g. wireless bluetooth earbuds with mic",
)

if query:

    with st.spinner("Searching products..."):
        products = semantic_search(query, k=20)
        products = rank_products(products)

    if products is None or len(products) == 0:
        st.warning("No matching products found. Try a different search term.")
        st.stop()

    top_products = products.head(5).reset_index(drop=True)

    # -----------------------------------------------------
    # Top Recommendations (list of cards, one per row)
    # -----------------------------------------------------

    st.subheader("Top Recommendations")

    for _, row in top_products.iterrows():
        col1, col2 = st.columns([1, 3])

        with col1:
            st.image(safe_image(row.get("img_link")), use_container_width=True)

        with col2:
            st.markdown(
                f"""
                <div class="card">
                    <div style="font-weight:600; font-size:1.05rem;">{row['product_name']}</div>
                    <div style="margin-top:6px;">{render_rating_badge(row['rating'])}</div>
                    <div class="price-tag" style="margin-top:8px;">₹{row['discounted_price']}</div>
                    <div class="score-pill">AI Score: {row.get('final_score', row.get('semantic_score', 0)):.3f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")  # spacing between rows

    st.divider()

    # -----------------------------------------------------
    # Selected Product (top-1 result)
    # -----------------------------------------------------

    selected = top_products.iloc[0]

    st.subheader("Selected Product")

    sel_col1, sel_col2 = st.columns([1, 2])

    with sel_col1:
        st.image(safe_image(selected.get("img_link")), use_container_width=True)

    with sel_col2:
        st.markdown(f"### {selected['product_name']}")

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Rating", f"{selected['rating']}")
        with m2:
            st.metric("Price", f"₹{selected['discounted_price']}")
        with m3:
            st.metric(
                "Match Score",
                f"{selected.get('final_score', selected.get('semantic_score', 0)):.3f}",
            )

        with st.expander("Product Details"):
            for col in ["category", "about_product"]:
                if col in selected and pd.notna(selected[col]):
                    label = col.replace("_", " ").title()
                    st.write(f"**{label}:** {selected[col]}")

    st.divider()

    # -----------------------------------------------------
    # Similar Products — 5 column grid with images
    # -----------------------------------------------------

    st.subheader("Similar Products")

    similar = recommend_similar_products(selected["product_id"], n=5)

    if similar is not None and len(similar) > 0:
        cols = st.columns(5)

        for i, (_, item) in enumerate(similar.iterrows()):
            with cols[i % 5]:
                st.image(safe_image(item.get("img_link")), use_container_width=True)
                st.markdown(
                    f'<div class="product-name-small">{item["product_name"][:60]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(render_rating_badge(item["rating"]), unsafe_allow_html=True)
                st.markdown(f'<div class="price-tag">₹{item["discounted_price"]}</div>', unsafe_allow_html=True)
                st.caption(f"Similarity: {item['similarity_score']:.3f}")
    else:
        st.info("No similar products found.")

    st.divider()

    # -----------------------------------------------------
    # Reviews, Sentiment & AI Summary
    # -----------------------------------------------------

    st.subheader("Customer Reviews")

    reviews = get_product_reviews(selected["product_id"])
    st.write(f"**{len(reviews)}** review(s) found")

    if reviews is not None and len(reviews) > 0:
        sentiment = analyze_sentiment(reviews)
        render_sentiment_cards(sentiment)

        st.write("")

        summary = summarize_reviews(reviews)

        st.markdown(
            f"""
            <div class="ai-summary-card">
                <h4>AI Review Summary</h4>
                <p>{summary}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No reviews available for this product yet.")

else:
    st.info("Enter a search term above to get started.")