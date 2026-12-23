"""promote.py against a fake registry: which aliases move, and when."""
import pytest

from scripts import promote


class FakeClient:
    def __init__(self, **aliases):
        self.aliases = aliases

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def delete_registered_model_alias(self, name, alias):
        del self.aliases[alias]


@pytest.fixture
def setup(monkeypatch):
    def _setup(gate=True, rollouts=(), **aliases):
        client, calls = FakeClient(**aliases), []
        results = iter(rollouts)
        monkeypatch.setattr(promote, "MlflowClient", lambda: client)
        monkeypatch.setattr(promote, "alias_version", lambda c, alias: c.aliases.get(alias))
        monkeypatch.setattr(promote, "run_gate", lambda *a: calls.append("gate") or gate)
        monkeypatch.setattr(promote, "roll_out", lambda v: calls.append(f"rollout v{v}") or next(results))
        return client, calls
    return _setup


def test_pass_moves_champion_and_remembers_the_old_one(setup):
    client, _ = setup(champion="1", challenger="2")
    assert promote.main([]) == 0
    assert client.aliases == {"champion": "2", "previous": "1"}


def test_reject_moves_nothing(setup):
    client, calls = setup(gate=False, champion="1", challenger="2")
    assert promote.main(["--rollout"]) == 1
    assert client.aliases == {"champion": "1", "challenger": "2"}
    assert calls == ["gate"]


def test_dry_run_moves_nothing(setup):
    client, calls = setup(champion="1", challenger="2")
    assert promote.main(["--dry-run", "--rollout"]) == 0
    assert client.aliases == {"champion": "1", "challenger": "2"}
    assert calls == ["gate"]


def test_failed_rollout_puts_the_old_champion_back(setup):
    client, calls = setup(rollouts=[False, True], champion="1", challenger="2")
    assert promote.main(["--rollout"]) == 2
    assert client.aliases["champion"] == "1"
    assert calls == ["gate", "rollout v2", "rollout v1"]


def test_rollback_skips_the_gate(setup):
    client, calls = setup(rollouts=[True], champion="2", previous="1")
    assert promote.main(["--rollback", "--rollout"]) == 0
    assert client.aliases["champion"] == "1"
    assert calls == ["rollout v1"]


@pytest.mark.parametrize("aliases", [{}, {"champion": "1"}, {"champion": "1", "challenger": "1"}])
def test_nothing_to_compare(setup, aliases):
    _, calls = setup(**aliases)
    assert promote.main([]) == 2
    assert calls == []
