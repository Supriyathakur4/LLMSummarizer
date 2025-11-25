# keyword_tools.py

from keybert import KeyBERT
import spacy

# Load models once
kw_model = KeyBERT()
nlp = spacy.load("en_core_web_sm")


def extract_keywords(text: str, top_n: int = 5):
    """Returns top keywords using KeyBERT."""
    try:
        keywords = kw_model.extract_keywords(text, top_n=top_n)
        return [kw[0] for kw in keywords]
    except:
        return []


def extract_entities(text: str):
    """Extracts named entities using spaCy."""
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]
