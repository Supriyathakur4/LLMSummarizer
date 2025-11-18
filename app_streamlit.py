import streamlit as st
import pandas as pd

from summarizer import generate_summary   # your LLM-based function
from nlp_tools import cluster_articles    # your clustering function
from utils import clean_text              # your preprocessing

st.set_page_config(page_title="LLM News Summariser", layout="wide")

st.title("📰 LLM-Based News Summariser")
st.write("Upload articles or paste text to generate summaries, clusters, and insights.")

# Sidebar
st.sidebar.header("Controls")
mode = st.sidebar.selectbox("Choose summarisation mode:", ["LLM Summariser", "Rule-based"])
num_clusters = st.sidebar.slider("Number of Clusters (K-Means)", 2, 10, 3)

# Main Input
uploaded = st.file_uploader("Upload a JSON file with articles", type=["json", "txt"])

text_input = st.text_area("Or paste text here:", height=200)

# Process button
if st.button("Run Summariser"):
    if uploaded:
        df = pd.read_json(uploaded)
        st.success("JSON Loaded Successfully!")

        titles = df["title"].astype(str).tolist()
        contents = df["content"].astype(str).tolist()

        # Clustering
        st.subheader("🔍 Topic Clustering")
        clustered_df = cluster_articles(titles, contents, n_clusters=num_clusters)
        st.dataframe(clustered_df)

        # Summaries
        st.subheader("🧠 Summaries")
        summaries = []

        for c in contents:
            if mode == "LLM Summariser":
                summaries.append(generate_summary(c))
            else:
                summaries.append(clean_text(c))

        df["summary"] = summaries
        st.dataframe(df[["title", "summary"]])

    elif text_input.strip():
        st.subheader("🧠 Summary Result")
        if mode == "LLM Summariser":
            st.write(generate_summary(text_input))
        else:
            st.write(clean_text(text_input))
    else:
        st.error("Please upload a file or paste text!")
