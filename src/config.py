import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"


def load_watchlist():
    with open(CONFIG_DIR / "watchlist.yaml") as f:
        return yaml.safe_load(f)


FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
ALERT_EMAIL_TO = os.getenv("ALERT_EMAIL_TO", "")
# In containers/Kubernetes the password comes from this env var (a Secret).
# On the Mac it can stay in the Keychain instead.
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")

KEYRING_SERVICE = "sentiment-trade-smtp"

# A Hugging Face id, a local directory, or an MLflow model URI such as models:/finbert-sentiment@champion
MODEL_NAME = os.getenv("MODEL_NAME", "ProsusAI/finbert")
# Where the model runs: "auto" (the NVIDIA GPU if there is one, else the CPU), "cpu" or "cuda".
# "cuda" makes a missing GPU an error at startup instead of a quiet, slow fallback.
DEVICE = os.getenv("DEVICE", "auto")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / "models"))

# Storage: SQLite file locally, Postgres in the cluster.
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'articles.db'}")

# When set, the ingest job scores articles through the API instead of loading the model itself.
SENTIMENT_API_URL = os.getenv("SENTIMENT_API_URL", "")
