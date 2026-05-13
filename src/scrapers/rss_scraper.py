import logging
from datetime import datetime
from email.utils import parsedate_to_datetime

import feedparser

from src.scrapers.finnhub_scraper import Article

logger = logging.getLogger(__name__)


def fetch_rss(ticker: str, feed_urls: list[str]) -> list[Article]:
    articles = []

    for url in feed_urls:
        try:
            feed = feedparser.parse(url)
        except Exception:
            logger.exception("RSS parse error for %s", url)
            continue

        for entry in feed.entries[:20]:
            published = datetime.now()
            if hasattr(entry, "published"):
                try:
                    published = parsedate_to_datetime(entry.published)
                except Exception:
                    pass

            articles.append(Article(
                title=entry.get("title", ""),
                summary=entry.get("summary", ""),
                source=f"rss/{feed.feed.get('title', url)}",
                url=entry.get("link", ""),
                published=published,
                ticker=ticker,
            ))

    logger.info("Fetched %d articles from RSS for %s", len(articles), ticker)
    return articles
