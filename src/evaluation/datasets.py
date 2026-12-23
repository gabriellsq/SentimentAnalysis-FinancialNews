"""Labeled datasets for training and the promotion gate.

Downloaded from Hugging Face at a fixed revision into the local HF cache. Never commit them:
this repo is public and Financial PhraseBank is CC BY-NC-SA (personal, non-commercial use).
"""
import hashlib
import re
import zipfile
from dataclasses import dataclass

import pandas as pd
from huggingface_hub import hf_hub_download

from src.sentiment.types import LABELS

TWITTER = ("zeroshot/twitter-financial-news-sentiment", "ccbe24de388e287beb92dd393a335c376b350ac3")   # MIT
PHRASEBANK = ("takala/financial_phrasebank", "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964")              # CC BY-NC-SA 3.0
TWITTER_LABELS = {0: "negative", 1: "positive", 2: "neutral"}   # bearish, bullish, neutral


@dataclass
class Labeled:
    name: str
    texts: list[str]
    labels: list[str]

    def __post_init__(self):
        unknown = set(self.labels) - set(LABELS)
        if unknown or not self.texts or len(self.texts) != len(self.labels):
            raise ValueError(f"{self.name}: bad data ({len(self.texts)} texts, unknown labels {unknown})")

    @property
    def digest(self) -> str:
        """Short content hash, logged to MLflow so two gate runs are known to use the same rows."""
        rows = "\n".join(f"{label}\t{text}" for text, label in zip(self.texts, self.labels))
        return hashlib.sha256(rows.encode()).hexdigest()[:12]


def _fetch(source: tuple[str, str], filename: str) -> str:
    repo, revision = source
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def _clean(text: str) -> str:
    """Drop links (tweets end with t.co URLs, our headlines never do) and extra spaces."""
    return " ".join(re.sub(r"https?://\S+", " ", text).split())


def _twitter(name: str, filename: str) -> Labeled:
    df = pd.read_csv(_fetch(TWITTER, filename))
    df["text"] = df["text"].astype(str).map(_clean)
    df = df[df["text"] != ""].drop_duplicates("text")
    return Labeled(name, df["text"].tolist(), [TWITTER_LABELS[int(v)] for v in df["label"]])


def twitter_valid() -> Labeled:
    return _twitter("twitter_valid", "sent_valid.csv")


def twitter_train() -> Labeled:
    """Training split, minus any text that also appears in the gate's validation split."""
    train = _twitter("twitter_train", "sent_train.csv")
    held_out = {text.lower() for text in twitter_valid().texts}
    rows = [(t, y) for t, y in zip(train.texts, train.labels) if t.lower() not in held_out]
    return Labeled(train.name, [t for t, _ in rows], [y for _, y in rows])


def phrasebank_allagree() -> Labeled:
    """Sentences all annotators agreed on. Lines look like: `Profit rose to EUR 5 mn .@positive`."""
    with zipfile.ZipFile(_fetch(PHRASEBANK, "data/FinancialPhraseBank-v1.0.zip")) as archive:
        member = next(n for n in archive.namelist()
                      if n.endswith("/Sentences_AllAgree.txt") and not n.startswith("__MACOSX"))
        lines = archive.read(member).decode("iso-8859-1").splitlines()
    rows = [line.rsplit("@", 1) for line in lines if "@" in line]
    return Labeled("phrasebank_allagree", [t.strip() for t, _ in rows], [y.strip() for _, y in rows])


EVAL_SETS = {"twitter_valid": twitter_valid, "phrasebank_allagree": phrasebank_allagree}
