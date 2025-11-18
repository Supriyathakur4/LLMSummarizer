
import os
import json
import requests
from pathlib import Path
from typing import List, Dict

from utils import clean_text
from dotenv import load_dotenv

# Load .env
env_path = Path(__file__).resolve().parents[0] / ".env"
load_dotenv(dotenv_path=env_path)

# Data directory
DATA_DIR = Path(__file__).resolve().parents[0] / "data"
DATA_DIR.mkdir(exist_ok=True)

# Environment Keys
NEWSAPI_KEY = os.getenv("3b5f4ec30dd145d5bb31d7bde45ddd42")
NEWSDATA_API_KEY = os.getenv("pub_8461f686b15545b1ef0592e5e7b6d472")


def load_local_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "articles" in data:
        return data["articles"]
    return [data]

def fetch_newsapi(q="technology", language="en", page_size=20) -> List[Dict]:

    if not NEWSAPI_KEY:
        raise RuntimeError("NEWSAPI_KEY missing in .env")

    url = "https://newsapi.org/v2/everything"

    params = {
        "q": q,
        "language": language,
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "apiKey": NEWSAPI_KEY
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()

    articles = []

    for item in data.get("articles", []):
        content = clean_text(
            item.get("content")
            or item.get("description")
            or ""
        )

        article = {
            "title": item.get("title", "Untitled"),
            "content": content,
            "description": clean_text(item.get("description") or ""),
            "url": item.get("url"),     # REAL article URL ✔
            "pubDate": item.get("publishedAt", "")
        }

        articles.append(article)

    return articles


def fetch_newsdata(
    q: str,
    category: str,
    language: str,
    country: str,
    days: int,
    max_results: int = 20
) -> List[Dict]:

    if not NEWSDATA_API_KEY:
        raise RuntimeError("NEWSDATA_API_KEY missing in .env")

    url = "https://newsdata.io/api/1/news"

    params = {
        "apikey": NEWSDATA_API_KEY,
        "q": q,
        "category": category,
        "language": language,
        "country": None if country == "All" else country,
        "page": 0
    }

    articles = []

    try:
        while len(articles) < max_results:

            response = requests.get(url, params=params, timeout=20)
            response.raise_for_status()
            data = response.json()

            for item in data.get("results", []):
                if len(articles) >= max_results:
                    break

                content = clean_text(
                    item.get("content")
                    or item.get("description")
                    or ""
                )

                article = {
                    "title": item.get("title") or "Untitled",
                    "content": content,
                    "description": clean_text(item.get("description") or ""),
                    "url": item.get("link") or "",  # OFTEN example.com
                    "pubDate": item.get("pubDate") or ""
                }

                articles.append(article)

            # Pagination
            if not data.get("nextPage"):
                break

            params["page"] += 1

    except Exception as e:
        print("NewsData.io Error:", e)

    return articles


def save_json(obj, filename: str) -> str:
    path = DATA_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return str(path)
