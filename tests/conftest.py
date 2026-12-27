"""Ordinary tests never touch the GPU, including its video decoder."""
import pytest


@pytest.fixture(autouse=True)
def _no_gpu(request, monkeypatch):
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
