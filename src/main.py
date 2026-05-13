import logging
from dataclasses import dataclass

from src.config import load_watchlist
from src.scrapers import finnhub_scraper, rss_scraper, yfinance_scraper
from src.scrapers.finnhub_scraper import Article
from src.sentiment.analyzer import SentimentAnalyzer, SentimentResult
from src.alerting.email_sender import send_alert
from src.storage import _get_conn, is_seen, save_article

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


def analyze_ticker(analyzer: SentimentAnalyzer, ticker_config: dict, sentiment_config: dict, conn):
    symbol = ticker_config["symbol"]
    logger.info("Processing %s (%s)", symbol, ticker_config["name"])

    articles = collect_news(ticker_config, conn)
    if not articles:
        logger.info("No new articles for %s", symbol)
        return

    analyzed = []
    for article in articles:
        text = f"{article.title}. {article.summary}" if article.summary else article.title
        result = analyzer.analyze(text)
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

    neg_count = sum(1 for a in analyzed if a.sentiment.label == "negative")
    pos_count = sum(1 for a in analyzed if a.sentiment.label == "positive")
    total = len(analyzed)

    neg_threshold = sentiment_config.get("very_negative_threshold", 0.6)
    pos_threshold = sentiment_config.get("very_positive_threshold", 0.6)
    min_articles = sentiment_config.get("min_articles", 2)

    neg_ratio = neg_count / total if total else 0
    pos_ratio = pos_count / total if total else 0

    logger.info(
        "%s: %d new articles — %d positive, %d negative, %d neutral",
        symbol, total, pos_count, neg_count, total - pos_count - neg_count,
    )

    if neg_ratio >= neg_threshold and neg_count >= min_articles:
        bearish_articles = [a for a in analyzed if a.sentiment.label == "negative"]
        bearish_articles.sort(key=lambda a: a.sentiment.negative, reverse=True)
        send_alert(symbol, "BEARISH", bearish_articles, "negative", neg_ratio)

    if pos_ratio >= pos_threshold and pos_count >= min_articles:
        bullish_articles = [a for a in analyzed if a.sentiment.label == "positive"]
        bullish_articles.sort(key=lambda a: a.sentiment.positive, reverse=True)
        send_alert(symbol, "BULLISH", bullish_articles, "positive", pos_ratio)


def run_pipeline():
    config = load_watchlist()
    sentiment_config = config.get("sentiment", {})
    analyzer = SentimentAnalyzer()
    conn = _get_conn()

    all_tickers = config.get("stocks", []) + config.get("etfs", []) + config.get("benchmark", [])
    for ticker_config in all_tickers:
        analyze_ticker(analyzer, ticker_config, sentiment_config, conn)

    total = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    conn.close()
    logger.info("Pipeline complete. %d articles in database.", total)


if __name__ == "__main__":
    run_pipeline()
