# nlp_tools.py
# Topic clustering using TF-IDF + KMeans

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from utils import clean_text

def cluster_articles(titles, contents, n_clusters=3):
    """
    Returns a DataFrame with columns: title, content, cluster
    """
    df = pd.DataFrame({
        "title": titles,
        "content": [clean_text(c) for c in contents]
    })
    if len(df) == 0:
        return df
    if len(df) < n_clusters:
        n_clusters = max(1, len(df))
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    X = tfidf.fit_transform(df["content"].fillna(""))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(X)
    return df
