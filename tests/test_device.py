import pytest
import torch

from src.sentiment.analyzer import resolve_device


@pytest.mark.parametrize("name,gpu,expected", [
    ("auto", True, "cuda"),
    ("auto", False, "cpu"),
    ("cpu", True, "cpu"),
    ("cuda", True, "cuda"),
])
def test_resolve_device(monkeypatch, name, gpu, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    assert resolve_device(name) == expected


def test_cuda_without_a_gpu_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no NVIDIA GPU"):
        resolve_device("cuda")


def test_unknown_device_fails():
    with pytest.raises(ValueError, match="DEVICE"):
        resolve_device("gpu")
