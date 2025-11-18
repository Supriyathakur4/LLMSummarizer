# summarizer.py
# Corrected summarizer with lazy imports and graceful fallbacks

import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parents[0] / ".env"
load_dotenv(dotenv_path=env_path)

from typing import List

from utils import clean_text, first_non_empty

# Environment/config
HF_MODEL = os.getenv("HF_MODEL_NAME", "sshleifer/distilbart-cnn-12-6")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Lazy resources placeholders
_hf_pipeline = None
_sia = None

def _get_hf_pipeline():
    global _hf_pipeline
    if _hf_pipeline is None:
        try:
            from transformers import pipeline
            _hf_pipeline = pipeline("summarization", model=HF_MODEL, tokenizer=HF_MODEL, framework="pt")
        except Exception:
            _hf_pipeline = None
    return _hf_pipeline

def _get_sia():
    global _sia
    if _sia is None:
        try:
            from nltk.sentiment.vader import SentimentIntensityAnalyzer
            _sia = SentimentIntensityAnalyzer()
        except Exception:
            _sia = None
    return _sia

# Sumy summarizer (lightweight)
def sumy_summarize(text: str, sentences_count: int = 3) -> str:
    try:
        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.summarizers.lsa import LsaSummarizer
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary = summarizer(parser.document, sentences_count)
        return " ".join(str(sentence) for sentence in summary)
    except Exception:
        return ""

# Gemini summarizer (if SDK and API key available)
def gemini_summarize(text: str) -> str:
    if not GEMINI_API_KEY:
        return ""
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel("chat-bison") if hasattr(genai, "GenerativeModel") else None
        if model is None:
            # older/newer SDK incompatibility handling
            resp = genai.generate_text(model="gpt-4o-mini", input=f"Summarize:\n\n{text}")
            return resp.text if hasattr(resp, "text") else str(resp)
        res = model.generate_content(f"Summarize the following text in 4-6 sentences:\n\n{text}")
        return getattr(res, "text", "") or ""
    except Exception:
        return ""

# Sentiment analysis
def get_sentiment(text: str) -> str:
    sia = _get_sia()
    if not sia or not text:
        return "neutral"
    s = sia.polarity_scores(text)
    if s["compound"] >= 0.35:
        return "positive"
    elif s["compound"] <= -0.35:
        return "negative"
    return "neutral"

# BERTScore evaluation (optional; lazy import)
def evaluate_bertscore(reference: str, candidates: List[str]) -> float:
    try:
        # only evaluate non-empty candidates
        candidates = [c for c in candidates if c and c.strip()]
        if not candidates:
            return 0.0
        from bert_score import score as bert_score
        refs = [reference] * len(candidates)
        P, R, F1 = bert_score(candidates, refs, lang="en", verbose=False)
        # return max F1 as float
        return float(max(F1).item())
    except Exception:
        return 0.0

# Combine summaries simple heuristic (longest non-empty)
def combine_summaries(hf_summary: str, sumy_summary: str, gemini_summary: str) -> str:
    options = [hf_summary or "", sumy_summary or "", gemini_summary or ""]
    # prefer HF if present, then Gemini, then Sumy (but fallback to longest)
    for opt in [hf_summary, gemini_summary, sumy_summary]:
        if opt and opt.strip():
            return opt
    return max(options, key=len, default="")

# Main summarization function
def generate_all_summaries(article: dict) -> dict:
    text = first_non_empty(article.get("content"), article.get("description"), "")
    text = clean_text(text)
    if not text or len(text) < 20:
        return {
            "summary_hf": "",
            "summary_sumy": "",
            "summary_gemini": "",
            "summary_combined": "",
            "sentiment": "neutral",
            "bertscore": 0.0
        }

    # HuggingFace summary (lazy)
    hf_summary = ""
    pipe = _get_hf_pipeline()
    if pipe:
        try:
            out = pipe(text, max_length=140, min_length=30, truncation=True)
            if isinstance(out, list) and out:
                hf_summary = out[0].get("summary_text", "") or ""
        except Exception:
            hf_summary = ""

    # Sumy summary
    try:
        sumy_summary = sumy_summarize(text, sentences_count=3)
    except Exception:
        sumy_summary = ""

    # Gemini summary
    try:
        gemini_summary = gemini_summarize(text)
    except Exception:
        gemini_summary = ""

    # Combined
    combined = combine_summaries(hf_summary, sumy_summary, gemini_summary)

    # Sentiment
    sentiment = get_sentiment(combined or hf_summary or sumy_summary or text)

    # BERTScore
    bert_f1 = evaluate_bertscore(reference=text, candidates=[hf_summary, sumy_summary, gemini_summary])

    return {
        "summary_hf": hf_summary,
        "summary_sumy": sumy_summary,
        "summary_gemini": gemini_summary,
        "summary_combined": combined,
        "sentiment": sentiment,
        "bertscore": round(bert_f1, 4) if bert_f1 else 0.0
    }
