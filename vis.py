# vis.py
# WordCloud generator

import matplotlib.pyplot as plt
from wordcloud import WordCloud
from utils import clean_text

def generate_wordcloud(text: str):
    cleaned = clean_text(text)
    if not cleaned or len(cleaned.strip()) < 5:
        cleaned = "No meaningful text available for wordcloud generation"
    wc = WordCloud(
        width=1000,
        height=600,
        background_color="white",
        colormap="viridis",
        stopwords=set(),
        max_words=200
    ).generate(cleaned)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig
