from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

import pytest

from nvidia_transcribe import model_resources, source_recovery_runtime as runtime


def _whisper_res(tmp_path: Path, *, device: str) -> model_resources.ModelResource:
    ckpt = tmp_path / "whisper-ckpt"
    ckpt.mkdir(exist_ok=True)
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (ckpt / name).write_text("{}", encoding="utf-8")
    return model_resources.ModelResource(
        name="challenger_test",
        adapter="whisper_challenger",
        model="local faster-whisper-large-v3-turbo",
        checkpoint_path=str(ckpt),
        worker_python=sys.executable,
        device=device,
    )


def test_model_resources_allows_whisper_and_pyannote_on_cpu_and_cuda_only(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for adapter in ("whisper_challenger", "pyannote_powerset"):
        for dev in ("cpu", "cuda:0"):
            res = model_resources._validate_resource("r", {
                "adapter": adapter,
                "model": adapter,
                "checkpoint_path": str(ckpt),
                "worker_python": sys.executable,
                "device": dev,
            })
            assert res.device == dev
    with pytest.raises(model_resources.ResourceConfigError):
        model_resources._validate_resource("v", {
            "adapter": "wespeaker_embedding",
            "model": "wespeaker",
            "checkpoint_path": str(ckpt),
            "worker_python": sys.executable,
            "device": "cuda:0",
        })


def test_cuda_whisper_worker_requires_lifecycle_and_uses_gpu_guard(tmp_path: Path, monkeypatch) -> None:
    res = _whisper_res(tmp_path, device="cuda:0")
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF0000WAVE")
    identity = {"resource_fingerprint": res.fingerprint(), "assets": {}, "runtime": {}, "worker_sha256": "0" * 64}
    monkeypatch.setattr(runtime, "worker_identity", lambda r: identity)

    # Without lifecycle, CUDA worker must fail closed
    with pytest.raises(ValueError, match="owned ModelLifecycle"):
        runtime.worker(
            res, identity, {"language": "zh", "items": [{"id": "c1", "path": str(wav)}]},
            tmp_path / "out.json", resume=False, lifecycle=None,
        )

    # With owned ModelLifecycle, lifecycle.worker(...) guard is entered and CUDA_VISIBLE_DEVICES is NOT blanked
    from nvidia_transcribe import resource_lifecycle
    guard_calls: list[tuple[str, int]] = []
    seen_envs: list[dict] = []
    seen_cmds: list[list[str]] = []

    cfg_path = tmp_path / "lifecycle.json"
    cfg_path.write_text('{"version": 1, "services": {}}', encoding="utf-8")
    real_lifecycle = resource_lifecycle.ModelLifecycle(config_path=cfg_path)
    monkeypatch.setattr(resource_lifecycle, "_free_vram_mb", lambda: 16384)
    orig_worker = real_lifecycle.worker

    @contextmanager
    def spy_worker(*, resource_name: str, min_free_vram_mb: int = 8500, lock_timeout_s=None):
        guard_calls.append((resource_name, min_free_vram_mb))
        with orig_worker(resource_name=resource_name, min_free_vram_mb=min_free_vram_mb,
                         lock_timeout_s=lock_timeout_s):
            yield

    monkeypatch.setattr(real_lifecycle, "worker", spy_worker)

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        seen_envs.append(dict(kwargs.get("env") or {}))
        out_idx = cmd.index("--output") + 1
        Path(cmd[out_idx]).write_text(json.dumps({"device": "cuda:0", "result": {"c1": {"segments": []}}}))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    result = runtime.worker(
        res, identity, {"language": "zh", "items": [{"id": "c1", "path": str(wav)}]},
        tmp_path / "out.json", resume=False, lifecycle=real_lifecycle,
    )
    assert result == {"c1": {"segments": []}}
    assert guard_calls == [("challenger_test", 4096)]
    assert "--device" in seen_cmds[0] and seen_cmds[0][seen_cmds[0].index("--device") + 1] == "cuda:0"
    assert seen_envs[0].get("CUDA_VISIBLE_DEVICES") != ""
    assert seen_envs[0].get("HF_HUB_OFFLINE") == "1"
