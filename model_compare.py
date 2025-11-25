# model_compare.py
# Multi-model summarization comparison engine

from summarizer import generate_summary, _load_hf_pipeline, _sumy_summary
from utils import clean_text
import os
from dotenv import load_dotenv

env_path = os.path.join(os.getcwd(), ".env")
load_dotenv(env_path)

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")


def gemini_summary(text: str):
    """Optional Gemini AI summarization."""
    if not GEMINI_KEY:
        return "⚠ Gemini key missing — skipping."

    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_KEY)

        model = genai.GenerativeModel("gemini-pro")
        response = model.generate_content(f"Summarize this text:\n{text}")
        return response.text
    except Exception as e:
        return f"❌ Gemini Error: {str(e)}"


def hf_summary(text: str):
    """Direct HuggingFace summary without style formatting."""
    pipe = _load_hf_pipeline()
    if not pipe:
        return "⚠ Model unavailable"

    try:
        result = pipe(text, max_length=140, min_length=40, truncation=True)
        return result[0]["summary_text"]
    except:
        return "⚠ HF summarizer failed"


def extractive_baseline(text: str, sentences=3):
    """Very basic model: first N sentences."""
    parts = clean_text(text).split(".")
    return ". ".join(parts[:sentences]).strip() + "..."


def compare_models(text: str, style: str = "Professional"):
    """Returns a dictionary comparing multiple summarization methods."""
    text = clean_text(text)

    return {
        "Baseline Extractive": extractive_baseline(text),
        "Sumy (Rule-Based)": _sumy_summary(text),
        "HuggingFace Model": hf_summary(text),
        "Styled Final Model Output": generate_summary(text, style),
        "Gemini (Optional)": gemini_summary(text) if GEMINI_KEY else "Not Enabled"
    }
