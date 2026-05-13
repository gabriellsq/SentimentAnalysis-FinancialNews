import logging
from datetime import datetime, timedelta
from dataclasses import dataclass

import finnhub

from src.config import FINNHUB_API_KEY

logger = logging.getLogger(__name__)


@dataclass
class Article:
    title: str
    summary: str
    source: str
    url: str
    published: datetime
    ticker: str


def fetch_news(ticker: str, days_back: int = 1) -> list[Article]:
    if not FINNHUB_API_KEY:
        logger.warning("FINNHUB_API_KEY not set, skipping Finnhub")
        return []

    client = finnhub.Client(api_key=FINNHUB_API_KEY)
    end = datetime.now()
    start = end - timedelta(days=days_back)

    try:
        news = client.company_news(
            ticker,
            _from=start.strftime("%Y-%m-%d"),
            to=end.strftime("%Y-%m-%d"),
        )
    except Exception:
        logger.exception("Finnhub API error for %s", ticker)
        return []

    articles = []
    for item in news:
        articles.append(Article(
            title=item.get("headline", ""),
            summary=item.get("summary", ""),
            source=f"finnhub/{item.get('source', 'unknown')}",
            url=item.get("url", ""),
            published=datetime.fromtimestamp(item.get("datetime", 0)),
            ticker=ticker,
        ))

    logger.info("Fetched %d articles from Finnhub for %s", len(articles), ticker)
    return articles
