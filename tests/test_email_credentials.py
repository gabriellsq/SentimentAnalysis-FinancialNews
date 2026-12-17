import pytest

from src import config
from src.alerting import email_sender


@pytest.fixture(autouse=True)
def smtp_env(monkeypatch):
    monkeypatch.setattr(config, "SMTP_USER", "me@example.com")
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(config, "SMTP_PORT", 587)
    monkeypatch.setattr(config, "SMTP_PASSWORD", "")


def test_env_password_wins_over_keyring(monkeypatch):
    monkeypatch.setattr(config, "SMTP_PASSWORD", "abcd efgh")
    monkeypatch.setattr(email_sender, "_keyring_password", lambda user: "from-keychain")
    assert email_sender.get_smtp_credentials() == ("me@example.com", "abcdefgh", "smtp.example.com", 587)


def test_falls_back_to_keyring(monkeypatch):
    monkeypatch.setattr(email_sender, "_keyring_password", lambda user: "from-keychain")
    assert email_sender.get_smtp_credentials()[1] == "from-keychain"


def test_no_password_raises(monkeypatch):
    monkeypatch.setattr(email_sender, "_keyring_password", lambda user: None)
    with pytest.raises(RuntimeError, match="SMTP_PASSWORD"):
        email_sender.get_smtp_credentials()


def test_missing_user_raises(monkeypatch):
    monkeypatch.setattr(config, "SMTP_USER", "")
    with pytest.raises(RuntimeError, match="SMTP_USER"):
        email_sender.get_smtp_credentials()


def test_send_alert_skips_quietly_without_credentials(monkeypatch):
    monkeypatch.setattr(email_sender, "_keyring_password", lambda user: None)
    sent = []
    monkeypatch.setattr(email_sender.smtplib, "SMTP", lambda *a, **k: sent.append(a))
    email_sender.send_alert("AAPL", "BEARISH", [], "negative", 0.7)
    assert sent == []
