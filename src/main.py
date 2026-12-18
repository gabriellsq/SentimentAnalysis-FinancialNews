import logging
from dataclasses import dataclass

from src.config import SENTIMENT_API_URL, load_watchlist
from src.scrapers import finnhub_scraper, rss_scraper, yfinance_scraper
from src.scrapers.finnhub_scraper import Article
from src.sentiment.types import SentimentResult
from src.alerting.email_sender import send_alert
from src.alerting.rules import evaluate_alerts
from src.storage import count_articles, get_engine, is_seen, save_article

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class AnalyzedArticle:
    title: str
    summary: str
    source: str
    url: str
    published: object
    ticker: str
    sentiment: SentimentResult


def collect_news(ticker_config: dict, conn) -> list[Article]:
    symbol = ticker_config["symbol"]
    articles = []

    articles.extend(finnhub_scraper.fetch_news(symbol))
    articles.extend(yfinance_scraper.fetch_news(symbol))

    rss_feeds = ticker_config.get("rss_feeds", [])
    if rss_feeds:
        articles.extend(rss_scraper.fetch_rss(symbol, rss_feeds))

    seen_titles = set()
    new_articles = []
    for a in articles:
        title_key = a.title.lower().strip()
        if not title_key or title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        if is_seen(conn, symbol, a.title):
            continue
        new_articles.append(a)

    logger.info("%s: %d total fetched, %d new", symbol, len(articles), len(new_articles))
    return new_articles


def make_analyzer():
    """In the cluster the ingest job calls the API (SENTIMENT_API_URL); locally it loads the model."""
    if SENTIMENT_API_URL:
        from src.sentiment.http_client import HttpAnalyzer
        return HttpAnalyzer(SENTIMENT_API_URL)
    from src.sentiment.analyzer import SentimentAnalyzer  # imports torch
    return SentimentAnalyzer()


def analyze_ticker(analyzer, ticker_config: dict, sentiment_config: dict, conn):
    symbol = ticker_config["symbol"]
    logger.info("Processing %s (%s)", symbol, ticker_config["name"])

    articles = collect_news(ticker_config, conn)
    if not articles:
        logger.info("No new articles for %s", symbol)
        return

    texts = [f"{a.title}. {a.summary}" if a.summary else a.title for a in articles]
    results = analyzer.analyze_batch(texts)

    analyzed = []
    for article, result in zip(articles, results):
        analyzed.append(AnalyzedArticle(
            title=article.title,
            summary=article.summary,
            source=article.source,
            url=article.url,
            published=article.published,
            ticker=article.ticker,
            sentiment=result,
        ))
        save_article(
            conn, symbol, article.title, article.summary,
            article.source, article.url, article.published,
            result.label, result.score, result.positive, result.negative, result.neutral,
        )

    counts = {label: sum(1 for a in analyzed if a.sentiment.label == label)
              for label in ("positive", "negative", "neutral")}
    logger.info(
        "%s: %d new articles — %d positive, %d negative, %d neutral",
        symbol, len(analyzed), counts["positive"], counts["negative"], counts["neutral"],
    )

    for alert in evaluate_alerts(analyzed, sentiment_config):
        send_alert(symbol, alert.alert_type, alert.articles, alert.label, alert.ratio)


def run_pipeline():
    config = load_watchlist()
    sentiment_config = config.get("sentiment", {})
    analyzer = make_analyzer()
    engine = get_engine()

    all_tickers = config.get("stocks", []) + config.get("etfs", []) + config.get("benchmark", [])
    with engine.connect() as conn:
        for ticker_config in all_tickers:
            analyze_ticker(analyzer, ticker_config, sentiment_config, conn)
        total = count_articles(conn)
    logger.info("Pipeline complete. %d articles in database.", total)


if __name__ == "__main__":
    run_pipeline()
