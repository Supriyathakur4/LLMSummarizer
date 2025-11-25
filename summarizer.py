# summarizer.py
# Summarizer with tone/style control + HF + Sumy fallback

import os
from pathlib import Path
from dotenv import load_dotenv

from utils import clean_text

# -----------------------
# Environment
# -----------------------
env_path = Path(__file__).resolve().parents[0] / ".env"
load_dotenv(dotenv_path=env_path)

HF_MODEL = os.getenv("HF_MODEL_NAME", "sshleifer/distilbart-cnn-12-6")
_hf_pipeline = None


# -----------------------
# Lazy HF pipeline loader
# -----------------------
def _load_hf_pipeline():
    """Load HuggingFace summarization model only when needed."""
    global _hf_pipeline
    if _hf_pipeline is None:
        try:
            from transformers import pipeline
            _hf_pipeline = pipeline("summarization", model=HF_MODEL)
        except Exception:
            _hf_pipeline = None
    return _hf_pipeline


# -----------------------
# Sumy fallback
# -----------------------
def _sumy_summary(text: str, max_sentences: int = 3) -> str:
    """Use Sumy LSA summarizer as a lightweight fallback."""
    try:
        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.summarizers.lsa import LsaSummarizer

        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LsaSummarizer()
        summary = summarizer(parser.document, max_sentences)

        return " ".join(str(sentence) for sentence in summary)
    except Exception:
        # last fallback: truncate original text
        return text[:200].strip() + "..."


# -----------------------
# Style/Tone formatting
# -----------------------
def _apply_style(base_summary: str, style: str) -> str:
    """
    Post-process the base summary into different tones.
    This is heuristic (not a separate LLM), but good enough for UI.
    """
    if not base_summary:
        return ""

    style_key = (style or "").strip().lower()

    # Split into rough sentences
    sentences = [s.strip() for s in base_summary.replace("\n", " ").split(".") if s.strip()]

    # 1. Bullet Points
    if "bullet" in style_key:
        bullet_lines = [f"• {s}" for s in sentences[:6]]
        return "\n".join(bullet_lines)

    # 2. Headline Style
    if "headline" in style_key:
        first = sentences[0] if sentences else base_summary
        first = first.rstrip(".")
        # Basic title-casing
        headline = first.title()
        return f"📰 {headline}"

    # 3. Simple English
    if "simple" in style_key:
        return f"🧾 Simple Summary:\n\n{base_summary}"

    # 4. Explain Like I'm 5 (ELI5)
    if "explain like i'm 5" in style_key or "eli5" in style_key:
        return f"👶 Explanation Like You're 5:\n\n{base_summary}"

    # 5. Technical
    if "technical" in style_key:
        return f"🧪 Technical Summary:\n\n{base_summary}"

    # 6. Funny
    if "funny" in style_key:
        return f"😂 Funny-ish Summary (approx):\n\n{base_summary}"

    # 7. Academic / Formal
    if "academic" in style_key or "formal" in style_key:
        return f"🎓 Academic-style Summary:\n\n{base_summary}"

    # 8. Professional (default / neutral)
    # For "professional" or anything else, just return as-is
    return base_summary


# -----------------------
# Main API function
# -----------------------
def generate_summary(text: str, style: str = "Professional") -> str:
    """
    Generate a summary with a requested style/tone.

    Flow:
    1. Clean text
    2. Try HuggingFace summarizer
    3. Fallback to Sumy
    4. Apply tone/style formatting
    """
    text = clean_text(text)

    if not text:
        return ""

    # Too short to summarize meaningfully
    if len(text) < 50:
        return _apply_style(text, style)

    # Try HF
    pipe = _load_hf_pipeline()
    base_summary = ""
    if pipe:
        try:
            result = pipe(text, max_length=140, min_length=40, truncation=True)
            if isinstance(result, list) and result:
                base_summary = (result[0].get("summary_text") or "").strip()
        except Exception:
            base_summary = ""

    # If HF failed or empty → Sumy
    if not base_summary:
        base_summary = _sumy_summary(text, max_sentences=3)

    # Apply style formatting
    return _apply_style(base_summary, style)
