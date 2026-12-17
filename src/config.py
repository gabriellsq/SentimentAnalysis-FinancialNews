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

MODEL_NAME = os.getenv("MODEL_NAME", "ProsusAI/finbert")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / "models"))
