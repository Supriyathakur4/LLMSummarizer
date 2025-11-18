# utils.py
# Text cleaning and helper utilities

import re

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = str(text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\.\,\!\?\-\:\;\(\)\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def first_non_empty(*values):
    for v in values:
        if v and str(v).strip():
            return v
    return ""
