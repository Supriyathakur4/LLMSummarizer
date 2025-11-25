# url_tools.py

from newspaper import Article

def extract_from_url(url: str) -> dict:
    """Extracts title and full cleaned text from a news article URL."""
    try:
        article = Article(url)
        article.download()
        article.parse()

        return {
            "title": article.title,
            "text": article.text
        }
    except Exception as e:
        return {
            "title": "",
            "text": f"❌ Error extracting content: {e}"
        }
