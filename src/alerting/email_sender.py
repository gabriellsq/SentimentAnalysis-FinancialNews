"""
Email notifier — sends sentiment alerts via SMTP.

Auth model (no plaintext passwords on disk):
  - SMTP username + host go in .env (not sensitive).
  - SMTP password: SMTP_PASSWORD env var (Kubernetes Secret / CI), or the
    macOS Keychain via the `keyring` library for local development.

One-time setup:
    python -m src.alerting.email_sender --setup
"""
from __future__ import annotations

import argparse
import logging
import smtplib
import ssl
import sys
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Tuple

import certifi
from jinja2 import Template

from src import config

logger = logging.getLogger(__name__)

EMAIL_TEMPLATE = Template("""
<html>
<body style="font-family: Arial, sans-serif; max-width: 700px; margin: auto;">
  <h2 style="color: {{ color }};">{{ alert_type }} Sentiment Alert: {{ ticker }}</h2>
  <p><strong>Overall sentiment:</strong> {{ overall_label }} ({{ "%.1f"|format(overall_score * 100) }}% confidence)</p>
  <p><strong>Articles analyzed:</strong> {{ article_count }}</p>
  <p><strong>Time:</strong> {{ timestamp }}</p>

  <hr>
  <h3>Articles triggering this alert:</h3>
  {% for article in articles %}
  <div style="margin-bottom: 15px; padding: 10px; background: #f9f9f9; border-left: 4px solid {{ color }};">
    <strong><a href="{{ article.url }}">{{ article.title }}</a></strong>
    <br><small>{{ article.source }} | {{ article.published.strftime('%Y-%m-%d %H:%M') }}</small>
    <br>Sentiment: {{ article.sentiment.label }} ({{ "%.1f"|format(article.sentiment.score * 100) }}%)
    <br><em>{{ article.summary[:200] }}{% if article.summary|length > 200 %}...{% endif %}</em>
  </div>
  {% endfor %}

  <hr>
  <p style="color: #888; font-size: 12px;">Automated alert from SentimentAnalysisTrade</p>
</body>
</html>
""")


def _keyring_password(user: str) -> str | None:
    try:
        import keyring
        return keyring.get_password(config.KEYRING_SERVICE, user)
    except Exception:  # no keyring backend (e.g. Linux container)
        logger.debug("Keyring unavailable", exc_info=True)
        return None


def get_smtp_credentials() -> Tuple[str, str, str, int]:
    """SMTP user/host/port from env; password from SMTP_PASSWORD env, else macOS Keychain."""
    if not config.SMTP_USER:
        raise RuntimeError("SMTP_USER is not set. Add it to .env.")

    password = config.SMTP_PASSWORD or _keyring_password(config.SMTP_USER)
    if not password:
        raise RuntimeError(
            f"No SMTP password for {config.SMTP_USER!r}. Set SMTP_PASSWORD, or on macOS run once:\n"
            f"  python -m src.alerting.email_sender --setup"
        )
    password = "".join(password.split())

    return config.SMTP_USER, password, config.SMTP_HOST, config.SMTP_PORT


def send_email(subject: str, html: str) -> bool:
    """Send one HTML email to ALERT_EMAIL_TO (or the SMTP user). Returns False if not configured or failed."""
    try:
        user, password, host, port = get_smtp_credentials()
    except RuntimeError:
        logger.warning("Email not configured, skipping: %s", subject)
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = config.ALERT_EMAIL_TO or user
    msg.attach(MIMEText(html, "html"))

    context = ssl.create_default_context(cafile=certifi.where())
    try:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.starttls(context=context)
            server.login(user, password)
            server.send_message(msg)
        logger.info("Email sent: %s", subject)
        return True
    except Exception:
        logger.exception("Failed to send email: %s", subject)
        return False


def send_alert(ticker: str, alert_type: str, articles: list, overall_label: str, overall_score: float):
    color = "#d32f2f" if alert_type == "BEARISH" else "#2e7d32"
    html = EMAIL_TEMPLATE.render(
        ticker=ticker,
        alert_type=alert_type,
        color=color,
        overall_label=overall_label,
        overall_score=overall_score,
        article_count=len(articles),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        articles=articles,
    )
    send_email(f"[{alert_type}] {ticker} - Sentiment Alert", html)


# --- CLI helpers ------------------------------------------------------------

def _setup_keychain() -> int:
    import getpass
    print("This will store an SMTP app password in your macOS Keychain.")
    print("(It will not be written to any file.)\n")
    user = input("SMTP user (e.g. you@gmail.com): ").strip()
    if not user:
        print("Aborted: empty user.", file=sys.stderr)
        return 1
    pw = getpass.getpass("SMTP app password (input hidden): ")
    pw = "".join(pw.split())
    if not pw:
        print("Aborted: empty password.", file=sys.stderr)
        return 1
    import keyring
    keyring.set_password(config.KEYRING_SERVICE, user, pw)
    print(f"\nStored password in Keychain (service={config.KEYRING_SERVICE!r}, account={user!r}).")
    print("Now add these lines to your .env:")
    print(f"    SMTP_USER={user}")
    print(f"    ALERT_EMAIL_TO={user}")
    print("Optional overrides (defaults are Gmail):")
    print(f"    SMTP_HOST=smtp.gmail.com")
    print(f"    SMTP_PORT=587")
    return 0


def _send_test(recipient: str | None) -> int:
    user, _, host, port = get_smtp_credentials()
    print(f"Sending test from {user} via {host}:{port} ...")

    send_alert(
        ticker="TEST",
        alert_type="BULLISH",
        articles=[],
        overall_label="positive",
        overall_score=0.95,
    )
    print(f"Sent to {recipient or config.ALERT_EMAIL_TO or user}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SMTP notifier for sentiment alerts")
    parser.add_argument("--setup", action="store_true",
                        help="Interactive: store SMTP password in macOS Keychain")
    parser.add_argument("--test", action="store_true",
                        help="Send a small test email to confirm setup works")
    parser.add_argument("--recipient", default=None,
                        help="Test recipient (defaults to ALERT_EMAIL_TO / SMTP_USER)")
    args = parser.parse_args()

    if args.setup:
        return _setup_keychain()
    if args.test:
        return _send_test(args.recipient)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
