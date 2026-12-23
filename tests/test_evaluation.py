import zipfile

import pytest

from src.evaluation import datasets
from src.evaluation.gate import Check, dataset_names, decide, load_gate_config, smoke_check
from src.evaluation.metrics import delta_interval, f1_per_class, macro_f1, summarize
from src.sentiment.smoke import HEADLINES
from src.sentiment.types import SentimentResult

P, N, U = "positive", "negative", "neutral"
CONFIG = {"primary": {"dataset": "a", "min_delta": 0.0}, "guards": [{"dataset": "b", "max_drop": 0.05}]}
SMOKE_OK = Check("smoke headlines", True, "3/3 correct")


def test_f1_by_hand():
    scores = f1_per_class([P, P, N, U], [P, N, N, U])
    assert scores == {P: pytest.approx(2 / 3), N: pytest.approx(2 / 3), U: 1.0}
    assert macro_f1([P, P, N, U], [P, N, N, U]) == pytest.approx(7 / 9)


def test_always_neutral_has_high_accuracy_but_low_macro_f1():
    scores = summarize([U] * 8 + [P, N], [U] * 10)
    assert scores["accuracy"] == 0.8
    assert scores["macro_f1"] < 0.3


def test_interval_is_zero_for_identical_models_and_positive_for_a_clear_win():
    truth = [P, N, U] * 50
    assert delta_interval(truth, truth, truth, rounds=50) == (0.0, 0.0)
    low, high = delta_interval(truth, [U] * 150, truth, rounds=50)
    assert 0 < low <= high


@pytest.mark.parametrize("challenger,smoke,passed", [
    ({"a": 0.70, "b": 0.90}, SMOKE_OK, True),                                    # equal is enough
    ({"a": 0.80, "b": 0.86}, SMOKE_OK, True),                                    # guard drop within tolerance
    ({"a": 0.69, "b": 0.95}, SMOKE_OK, False),                                   # worse on the primary set
    ({"a": 0.80, "b": 0.80}, SMOKE_OK, False),                                   # better, but forgot the guard set
    ({"a": 0.80, "b": 0.90}, Check("smoke headlines", False, "1/3"), False),     # fails the smoke headlines
])
def test_decide(challenger, smoke, passed):
    checks = decide(CONFIG, {"a": 0.70, "b": 0.90}, challenger, smoke)
    assert all(c.passed for c in checks) is passed


def test_smoke_check_catches_swapped_labels():
    answers = dict(HEADLINES)
    swap = {P: N, N: P, U: U}

    class Fake:
        def __init__(self, mapping):
            self.mapping = mapping

        def analyze(self, text):
            return SentimentResult(self.mapping[answers[text]], 1.0, 0.0, 0.0, 0.0)

    assert smoke_check(Fake({P: P, N: N, U: U})).passed
    assert not smoke_check(Fake(swap)).passed


def test_shipped_config_names_known_datasets():
    assert set(dataset_names(load_gate_config())) <= set(datasets.EVAL_SETS)


@pytest.fixture
def files(tmp_path, monkeypatch):
    (tmp_path / "sent_valid.csv").write_text(
        'text,label\n"$X - Shares sink https://t.co/abc",0\nBeats estimates,1\nMeeting on Tuesday,2\n')
    (tmp_path / "sent_train.csv").write_text(
        "text,label\nbeats ESTIMATES,1\nNew train row,2\nNew train row,2\nhttps://t.co/only,2\n")
    (tmp_path / "data").mkdir()
    with zipfile.ZipFile(tmp_path / "data" / "FinancialPhraseBank-v1.0.zip", "w") as z:
        z.writestr("__MACOSX/FinancialPhraseBank-v1.0/Sentences_AllAgree.txt", b"junk")
        z.writestr("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt",
                   "Profit rose to \xa35 mn .@positive\r\nMail a@b.fi was unchanged .@neutral\r\n".encode("iso-8859-1"))
    monkeypatch.setattr(datasets, "hf_hub_download", lambda repo, name, **kw: str(tmp_path / name))


def test_twitter_valid_maps_labels_and_strips_links(files):
    data = datasets.twitter_valid()
    assert data.texts[0] == "$X - Shares sink"
    assert data.labels == [N, P, U]


def test_training_rows_never_overlap_the_gate_split(files):
    assert datasets.twitter_train().texts == ["New train row"]


def test_phrasebank_parsing(files):
    data = datasets.phrasebank_allagree()
    assert data.texts == ["Profit rose to £5 mn .", "Mail a@b.fi was unchanged ."]
    assert data.labels == [P, U]


def test_unknown_label_is_an_error():
    with pytest.raises(ValueError):
        datasets.Labeled("x", ["t"], ["bullish"])
