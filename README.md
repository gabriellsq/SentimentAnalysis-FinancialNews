# SentimentAnalysisTrade

Real-time financial news sentiment alert system. Scrapes news for a configurable watchlist of stocks and ETFs, runs sentiment analysis using FinBERT, and sends email alerts when sentiment is strongly bullish or bearish.

## Architecture

```
News Sources (Finnhub, Yahoo Finance, RSS)
    │
    ▼
Deduplication (SQLite - seen articles)
    │
    ▼
FinBERT Sentiment Analysis (positive / negative / neutral)
    │
    ▼
Threshold Check (configurable per-run)
    │
    ▼
Email Alert (SMTP via Gmail, password from SMTP_PASSWORD or the macOS Keychain)
```

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set:
- `FINNHUB_API_KEY` — get a free key at [finnhub.io/register](https://finnhub.io/register)
- `SMTP_USER` — your Gmail address
- `ALERT_EMAIL_TO` — where alerts go (can be the same as SMTP_USER)

### 3. SMTP password: environment variable or macOS Keychain

The password is read from the `SMTP_PASSWORD` environment variable first (use this in containers and Kubernetes, e.g. from a Secret). If it is empty, it falls back to the macOS Keychain, so on the Mac it never needs to be on disk. To store it in the Keychain, run the interactive setup:

```bash
python -m src.alerting.email_sender --setup
```

This stores your Gmail App Password in the macOS Keychain. To get an App Password:
1. Go to Google Account > Security > 2-Step Verification (must be enabled)
2. At the bottom, click "App passwords"
3. Create one for "Mail" — you'll get a 16-character code

### 4. Test email

```bash
python -m src.alerting.email_sender --test
```

## Usage

### Run once (one-shot)

```bash
python -m src.main
```

### Run on a schedule

```bash
python run_scheduler.py
```

Runs the pipeline at the interval configured in `config/watchlist.yaml` (default: every 60 minutes).

## Run the API

    uvicorn src.api.app:app --port 8000
    curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
      -d '{"text":"Company X misses earnings, shares plunge"}'

Endpoints: `/health` (liveness), `/ready` (model loaded), `/predict`, `/predict/batch` (≤64 texts), `/metrics` (Prometheus).

## Tests

    pytest -q            # fast unit tests
    pytest -q -m model   # real FinBERT smoke test (downloads ~420 MB once)

## Docker

    docker compose up -d --build     # api on :8000 + hourly scheduler
    scripts/smoke_test.sh

CI publishes two images of the API from the same `Dockerfile`: `sentiment-api` (CPU, amd64 + arm64) and `sentiment-api-gpu` (built with `--build-arg TORCH=cuda`, amd64 only). The setting `DEVICE` chooses where the model runs: `auto` (default: the NVIDIA GPU if there is one, else the CPU), `cpu` or `cuda`. `/ready` shows the device in use.

## Training and promotion

`@champion` is the version the API serves. It moves only through `scripts/promote.py`, which compares `@challenger` with it on labeled data (rules: `config/eval_gate.yaml`). MLflow must be reachable:

    kubectl -n platform port-forward svc/mlflow 5000:5000     # second terminal
    export MLFLOW_TRACKING_URI=http://localhost:5000 PYTHONPATH=.

    python scripts/train_finbert.py                  # fine-tune the champion, register as @challenger
    python scripts/promote.py --dry-run              # compare only
    python scripts/promote.py --rollout              # promote if it passes, restart the API
    python scripts/promote.py --rollback --rollout   # back to the previous champion

Every comparison is logged in the MLflow experiment `finbert-eval-gate`.

Data (downloaded, not in this repo): [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT) and [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (CC BY-NC-SA 3.0, non-commercial; evaluation only).

## Configuration

Edit `config/watchlist.yaml` to customize:

- **Tickers** — add/remove stocks, ETFs, and benchmarks
- **RSS feeds** — per-ticker Google News RSS feeds
- **Sentiment thresholds** — `very_negative_threshold` and `very_positive_threshold` (0.0 to 1.0)
- **Minimum articles** — `min_articles` required before triggering an alert
- **Schedule** — polling interval and trading hours

## Data Sources

| Source | Coverage | API Key | Rate Limit |
|--------|----------|---------|------------|
| Finnhub | US stocks, major ETFs | Required (free tier) | 60 req/min |
| Yahoo Finance | Global stocks and ETFs | Not needed | Unofficial, no guarantee |
| Google News RSS | Any keyword search | Not needed | No limit |

Note: Finnhub free tier does not cover Canadian-listed tickers (e.g. ESG.TO, SITU.NE).

## Querying History

Articles and sentiment scores are stored in SQLite at `data/articles.db`:

```bash
# Sentiment breakdown by ticker
sqlite3 data/articles.db "SELECT ticker, sentiment_label, COUNT(*) FROM articles GROUP BY ticker, sentiment_label"

# Most negative articles today
sqlite3 data/articles.db "SELECT ticker, title, negative FROM articles WHERE sentiment_label='negative' ORDER BY negative DESC LIMIT 10"
```

## Model

Uses [FinBERT](https://huggingface.co/ProsusAI/finbert) (ProsusAI/finbert) — a BERT model fine-tuned on financial text. Runs on CPU, ~400MB download on first run, cached locally after that.

## Project Structure

```
├── config/
│   └── watchlist.yaml       # Ticker watchlist and settings
├── src/
│   ├── alerting/
│   │   └── email_sender.py  # SMTP alerts + Keychain CLI
│   ├── scrapers/
│   │   ├── finnhub_scraper.py
│   │   ├── rss_scraper.py
│   │   └── yfinance_scraper.py
│   ├── sentiment/
│   │   └── analyzer.py      # FinBERT inference
│   ├── config.py
│   ├── main.py              # Pipeline entrypoint
│   └── storage.py           # SQLite persistence
├── run_scheduler.py          # APScheduler loop
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```
