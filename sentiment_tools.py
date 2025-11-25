# sentiment_tools.py

from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Download model if missing
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon")


def analyze_sentiment(text: str) -> dict:
    """Returns sentiment scores and label."""
    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.35:
        label = "Positive 😃"
    elif compound <= -0.35:
        label = "Negative 😡"
    else:
        label = "Neutral 😐"

    return {
        "label": label,
        "score": round(compound, 3),
        "raw_scores": scores
    }
