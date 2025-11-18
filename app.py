# ============================================================
# app.py — Final Complete Version with CSS + NewsAPI + All Features
# ============================================================

import streamlit as st
from pathlib import Path
import json
import os
import pandas as pd

import matplotlib.pyplot as plt

# Load .env
from dotenv import load_dotenv
env_path = Path(__file__).resolve().parents[0] / ".env"
load_dotenv(dotenv_path=env_path)

# Internal modules
from data_loader import (
    load_local_json,
    fetch_newsapi,
    fetch_newsdata,
    save_json,
    DATA_DIR
)
from summarizer import generate_all_summaries
from nlp_tools import cluster_articles
from vis import generate_wordcloud
from utils import first_non_empty, clean_text


# ============================================================
# Load Custom CSS
# ============================================================
def load_custom_css():
    css_path = Path(__file__).resolve().parents[0] / "css" / "style.css"
    if css_path.exists():
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("⚠ style.css not found — UI will look plain.")

load_custom_css()


# ============================================================
# Streamlit Page Config
# ============================================================
st.set_page_config(
    page_title="LLM Summariser Dashboard",
    page_icon="📰",
    layout="wide"
)

st.title("📰 LLM Summariser Dashboard")
st.caption("Summaries • Clusters • BERTScore • Gemini • HuggingFace • Sumy")


# ============================================================
# SIDEBAR CONTROLS
# ============================================================
with st.sidebar:
    st.header("Controls")

    data_source = st.selectbox("Data Source", ["Local JSON", "NewsAPI", "NewsData.io"])

    # LOCAL JSON
    if data_source == "Local JSON":
        uploaded = st.file_uploader("Upload JSON File", type=["json"])

    # NEWSAPI.ORG
    elif data_source == "NewsAPI":
        st.subheader("NewsAPI Filters")
        q = st.text_input("Search Query", value="technology")
        language = st.selectbox("Language", ["en", "hi", "es", "fr", "de"])
        page_size = st.slider("Articles to Fetch", 5, 50, 15)

    # NEWSDATA.IO
    else:
        st.subheader("NewsData Filters")
        q = st.text_input("Search Query", value="technology")
        category = st.selectbox(
            "Category",
            ["top", "world", "business", "sports", "science", "health", "environment", "politics", "food"]
        )
        language = st.selectbox("Language", ["en", "hi", "es", "fr", "de"])
        country = st.selectbox("Country", ["All", "us", "in", "gb", "ca"])
        days = st.slider("Last X Days", 1, 30, 7)
        page_size = st.slider("Articles to Fetch", 5, 50, 15)

    save_to_file = st.button("Save Summaries")


# ============================================================
# FETCH / LOAD ARTICLES
# ============================================================

articles = []

# 1. Local JSON File
if data_source == "Local JSON":
    if uploaded:
        try:
            data = json.load(uploaded)
            articles = data if isinstance(data, list) else data.get("articles", [])
        except Exception as e:
            st.error(f"Invalid JSON: {e}")
            st.stop()
    else:
        sample_path = DATA_DIR / "samples.json"
        if sample_path.exists():
            articles = load_local_json(str(sample_path))
        else:
            st.warning("Upload a JSON file or place samples.json in /data.")
            st.stop()

# 2. NewsAPI.org (REAL URLs)
elif data_source == "NewsAPI":
    st.info("Fetching from NewsAPI.org (real article links)…")
    try:
        articles = fetch_newsapi(q=q, language=language, page_size=page_size)
    except Exception as e:
        st.error(f"NewsAPI error: {e}")
        st.stop()

# 3. NewsData.io (free plan → FAKE example.com URLs)
else:
    st.info("Fetching from NewsData.io (free tier)…")
    try:
        articles = fetch_newsdata(
            q=q,
            category=category,
            language=language,
            country=country,
            days=days,
            max_results=page_size
        )
    except Exception as e:
        st.error(f"NewsData error: {e}")
        st.stop()

# No articles
if not articles:
    st.error("No articles found.")
    st.stop()


# ============================================================
# VIEW SELECTOR
# ============================================================
view = st.radio("View Mode:", ["Articles", "Summaries", "Comparison", "WordCloud", "Clusters"])


# ============================================================
# 1️⃣ ARTICLES VIEW
# ============================================================
if view == "Articles":
    for art in articles:

        title = first_non_empty(art.get("title"), "Untitled")
        content = first_non_empty(art.get("content"), art.get("description"), "")

        st.markdown(f"<div class='card'><h3>{title}</h3>", unsafe_allow_html=True)
        st.write(clean_text(content))

        if art.get("url"):
            st.markdown(f"[🔗 Read Original]({art['url']})")

        st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# 2️⃣ SUMMARIES VIEW
# ============================================================
elif view == "Summaries":

    results = st.session_state.get("batch_summaries", [])

    # Generate on first run
    if not results:
        with st.spinner("Generating summaries…"):
            for art in articles:
                res = generate_all_summaries(art)
                results.append({**art, **res})
        st.session_state["batch_summaries"] = results

    # Display results
    for r in results:
        title = first_non_empty(r.get("title"), "Untitled")
        st.markdown(f"## 📝 {title}")

        st.markdown("### ⭐ Combined Summary")
        st.write(r.get("summary_combined"))

        # Sentiment badge
        sentiment = r.get("sentiment", "neutral")
        st.markdown(
            f"<span class='sentiment-{sentiment}'>{sentiment.upper()}</span>",
            unsafe_allow_html=True,
        )

        st.markdown(f"### 🎯 BERTScore F1: `{r.get('bertscore')}`")

        with st.expander("See Model Outputs"):
            st.markdown("<span class='model-tag'>HuggingFace</span>", unsafe_allow_html=True)
            st.write(r.get("summary_hf"))

            st.markdown("<span class='model-tag'>Sumy LSA</span>", unsafe_allow_html=True)
            st.write(r.get("summary_sumy"))

            st.markdown("<span class='model-tag'>Gemini</span>", unsafe_allow_html=True)
            st.write(r.get("summary_gemini"))

        st.divider()

    if save_to_file:
        path = save_json(results, "summaries_batch.json")
        st.success(f"Saved to: {path}")

    # CSV Export
    df = pd.DataFrame(results)
    st.download_button("Download CSV", df.to_csv(index=False), "summaries.csv")


# ============================================================
# 3️⃣ COMPARISON VIEW
# ============================================================
elif view == "Comparison":

    results = st.session_state.get("batch_summaries", [])

    if not results:
        results = [{**art, **generate_all_summaries(art)} for art in articles]
        st.session_state["batch_summaries"] = results

    for r in results:
        title = r.get("title", "Untitled")
        st.markdown(f"## 🔍 {title}")

        # Sentiment badge
        sentiment = r.get("sentiment", "neutral")
        st.markdown(
            f"<span class='sentiment-{sentiment}'>{sentiment.upper()}</span>",
            unsafe_allow_html=True
        )

        st.markdown(f"🎯 **BERTScore F1:** `{r.get('bertscore')}`")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Sumy")
            st.write(r.get("summary_sumy"))

        with c2:
            st.subheader("HuggingFace")
            st.write(r.get("summary_hf"))

        with c3:
            st.subheader("Gemini")
            st.write(r.get("summary_gemini"))

        st.divider()


# ============================================================
# 4️⃣ WORDCLOUD VIEW
# ============================================================
elif view == "WordCloud":
    st.subheader("WordCloud from Combined Summaries")

    results = st.session_state.get("batch_summaries", [])

    if not results:
        st.warning("Generate summaries first.")
        st.stop()

    combined = " ".join(r.get("summary_combined", "") for r in results)

    fig = generate_wordcloud(combined)
    st.pyplot(fig)


# ============================================================
# 5️⃣ CLUSTERS VIEW
# ============================================================
elif view == "Clusters":

    titles = [first_non_empty(a.get("title"), "") for a in articles]
    contents = [first_non_empty(a.get("content"), "") for a in articles]

    df = cluster_articles(titles, contents)

    st.write(df)

    for cluster in sorted(df["cluster"].unique()):
        st.markdown(f"## 🧩 Cluster {cluster}")

        for _, row in df[df["cluster"] == cluster].iterrows():
            st.markdown(f"- **{row['title']}**")

        st.divider()
