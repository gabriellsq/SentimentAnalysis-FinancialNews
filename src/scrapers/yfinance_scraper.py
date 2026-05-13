import logging
from datetime import datetime

import yfinance as yf

from src.scrapers.finnhub_scraper import Article

logger = logging.getLogger(__name__)


def fetch_news(ticker: str) -> list[Article]:
    try:
        stock = yf.Ticker(ticker)
        news = stock.news or []
    except Exception:
        logger.exception("yfinance error for %s", ticker)
        return []

    articles = []
    for item in news:
        content = item.get("content", {})
        articles.append(Article(
            title=content.get("title", ""),
            summary=content.get("summary", ""),
            source=f"yfinance/{content.get('provider', {}).get('displayName', 'unknown')}",
            url=content.get("canonicalUrl", {}).get("url", ""),
            published=datetime.fromisoformat(content["pubDate"]) if content.get("pubDate") else datetime.now(),
            ticker=ticker,
        ))

    logger.info("Fetched %d articles from yfinance for %s", len(articles), ticker)
    return articles
