"""Unit tests for #167 T2: batched supplementary MOSS worker and fail-closed receipts."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import wave

import pytest

from nvidia_transcribe import moss_generation_control, moss_recording
from nvidia_transcribe.media import compute_file_sha256


def _write_wav(path: Path, duration_s: float = 4.0, fill: bytes = b"\x00\x00") -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(duration_s * 16000))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(fill * nframes)
    return path, compute_file_sha256(path)


class _FakeLifecycle:
    def __init__(self):
        self.leases: list[tuple[str, int]] = []

    @contextmanager
    def worker(self, *, resource_name: str, min_free_vram_mb: int = 0):
        self.leases.append((resource_name, min_free_vram_mb))
        yield


def _make_asr_resource(tmp_path: Path):
    py = tmp_path / "python"
    py.write_bytes(b"py")
    ckpt = tmp_path / "moss"
    ckpt.mkdir()
    (ckpt / "config.json").write_bytes(b"{}")
    (ckpt / "model.safetensors").write_bytes(b"weights")
    return SimpleNamespace(
        name="moss_asr",
        adapter=moss_recording.ADAPTER,
        device="cuda:0",
        checkpoint_path=str(ckpt),
        worker_python=str(py),
        model="moss_asr",
        fingerprint=lambda: "fp-moss",
    )


def _valid_item_payload(item: dict, hotwords: list[str], text: str = "[0.20][S01]测试[1.00]") -> dict:
    return {
        "id": item["id"],
        "audio_sha256": item["audio_sha256"],
        "text": text,
        "prompt_len": 64,
        "generated_tokens": 16,
        "max_new_tokens": int(item["max_new_tokens"]),
        "generation_control": {"policy": moss_generation_control.POLICY, "status": "completed"},
        "max_input_tokens": 131072,
        "prompt": "p",
        "hotwords": hotwords,
        "device": "cuda:0",
        "dtype": "torch.bfloat16",
        "load_s": 0.0,
        "inference_s": 0.25,
    }


def _make_batch_items(tmp_path: Path, count: int):
    items = []
    for i in range(count):
        crop, csha = _write_wav(tmp_path / f"crop-{i}.wav", 4.0, fill=bytes([i, 0]))
        items.append({
            "id": f"crop-{i:02d}",
            "crop_path": crop,
            "output_dir": tmp_path / f"out-{i:02d}",
            "expected_duration_s": 4.0,
            "crop_sha256": csha,
        })
    return items


def test_empty_batch_acquires_no_lease_and_loads_no_model(tmp_path):
    resource = _make_asr_resource(tmp_path)
    lifecycle = _FakeLifecycle()
    res = moss_recording.process_moss_supplementary_batch(
        [], resource=resource, lifecycle=lifecycle, source_language="zh",
    )
    assert res["items"] == {}
    assert res["batch"]["model_loaded"] is False
    assert res["batch"]["pending_count"] == 0
    assert lifecycle.leases == []


def test_single_crop_batch_and_changed_input_rejection_on_resume(tmp_path, monkeypatch):
    resource = _make_asr_resource(tmp_path)
    lifecycle = _FakeLifecycle()
    items = _make_batch_items(tmp_path, 1)

    def fake_run(argv, **kwargs):
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        spec = json.loads(Path(argv[argv.index("--batch-input") + 1]).read_text(encoding="utf-8"))
        out = Path(argv[argv.index("--batch-output") + 1])
        it = spec["items"][0]
        p = _valid_item_payload(it, spec["hotwords"])
        Path(it["output"]).write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
        out.write_text(json.dumps({
            "device": "cuda:0", "dtype": "torch.bfloat16", "load_s": 0.9,
            "item_ids": [it["id"]], "results": {it["id"]: p},
            "peak_allocated_bytes": 100, "peak_reserved_bytes": 200,
        }), encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(moss_recording.subprocess, "run", fake_run)
    res = moss_recording.process_moss_supplementary_batch(
        items, resource=resource, lifecycle=lifecycle, source_language="zh",
    )
    assert res["batch"]["model_loaded"] is True
    assert res["batch"]["pending_count"] == 1
    assert res["items"]["crop-00"]["status"] == "fresh"

    # Mutating crop PCM and passing the new digest on resume must reject the mismatched checkpoint.
    new_crop, new_sha = _write_wav(Path(items[0]["crop_path"]), 4.0, fill=b"\x07\x07")
    items[0]["crop_sha256"] = new_sha
    with pytest.raises(ValueError, match="identity mismatch"):
        moss_recording.process_moss_supplementary_batch(
            items, resource=resource, lifecycle=lifecycle, source_language="zh", resume=True,
        )


def test_multi_crop_batch_uses_one_lease_and_one_load_then_reuses(tmp_path, monkeypatch):
    resource = _make_asr_resource(tmp_path)
    lifecycle = _FakeLifecycle()
    items = _make_batch_items(tmp_path, 3)
    worker_calls = []

    def fake_run(argv, **kwargs):
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        worker_calls.append(argv)
        spec = json.loads(Path(argv[argv.index("--batch-input") + 1]).read_text(encoding="utf-8"))
        out = Path(argv[argv.index("--batch-output") + 1])
        results = {}
        ids = []
        for it in spec["items"]:
            p = _valid_item_payload(it, spec["hotwords"])
            Path(it["output"]).write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
            results[it["id"]] = p
            ids.append(it["id"])
        out.write_text(json.dumps({
            "device": "cuda:0", "dtype": "torch.bfloat16", "load_s": 1.25,
            "item_ids": ids, "results": results,
            "peak_allocated_bytes": 111, "peak_reserved_bytes": 222,
        }), encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(moss_recording.subprocess, "run", fake_run)
    res = moss_recording.process_moss_supplementary_batch(
        items, resource=resource, lifecycle=lifecycle, source_language="zh",
    )
    assert len(lifecycle.leases) == 1
    assert len(worker_calls) == 1
    assert res["batch"]["model_loaded"] is True
    assert res["batch"]["load_s"] == 1.25
    assert res["batch"]["pending_count"] == 3
    for item in items:
        uid = item["id"]
        assert res["items"][uid]["status"] == "fresh"
        out_dir = Path(item["output_dir"])
        assert (out_dir / "manifest.json").is_file()
        assert (out_dir / "recording.contract.json").is_file()
        assert (out_dir / "native-dialogue.raw.json").is_file()
        assert not (out_dir / moss_recording.SUPPLEMENTARY_ATTEMPT_LATCH).exists()
        assert not (out_dir / ".native-dialogue.worker.json").exists()

    # Resume must reuse all 3 items with zero leases and zero worker launches.
    res2 = moss_recording.process_moss_supplementary_batch(
        items, resource=resource, lifecycle=lifecycle, source_language="zh", resume=True,
    )
    assert len(lifecycle.leases) == 1
    assert len(worker_calls) == 1
    assert res2["batch"]["model_loaded"] is False
    assert res2["batch"]["reused_count"] == 3
    assert all(res2["items"][it["id"]]["status"] == "reused" for it in items)


@pytest.mark.parametrize("defect", ["missing_id", "duplicate_id", "wrong_item_id", "wrong_pcm_sha", "mutated_pcm"])
def test_batch_rejects_mismatched_or_corrupted_results(tmp_path, monkeypatch, defect):
    resource = _make_asr_resource(tmp_path)
    lifecycle = _FakeLifecycle()
    items = _make_batch_items(tmp_path, 2)

    def fake_run(argv, **kwargs):
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        spec = json.loads(Path(argv[argv.index("--batch-input") + 1]).read_text(encoding="utf-8"))
        out = Path(argv[argv.index("--batch-output") + 1])
        results = {}
        ids = []
        for it in spec["items"]:
            p = _valid_item_payload(it, spec["hotwords"])
            if defect == "wrong_item_id" and it["id"] == "crop-01":
                p["id"] = "crop-00"
            elif defect == "wrong_pcm_sha" and it["id"] == "crop-01":
                p["audio_sha256"] = "0" * 64
            results[it["id"]] = p
            ids.append(it["id"])
        if defect == "missing_id":
            ids.pop()
            results.pop("crop-01")
        elif defect == "duplicate_id":
            ids.append(ids[0])
        elif defect == "mutated_pcm":
            _write_wav(Path(items[1]["crop_path"]), 4.0, fill=b"\x09\x09")
        out.write_text(json.dumps({
            "device": "cuda:0", "dtype": "torch.bfloat16", "load_s": 0.5,
            "item_ids": ids, "results": results,
        }), encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(moss_recording.subprocess, "run", fake_run)
    with pytest.raises(ValueError):
        moss_recording.process_moss_supplementary_batch(
            items, resource=resource, lifecycle=lifecycle, source_language="zh",
        )
    # Failed item must keep its pending latch (fail-closed) and no stray tmp worker file.
    assert (Path(items[1]["output_dir"]) / moss_recording.SUPPLEMENTARY_ATTEMPT_LATCH).is_file()
    assert not (Path(items[1]["output_dir"]) / ".native-dialogue.worker.json").exists()


def test_mid_batch_interruption_publishes_completed_and_latches_unknown_attempts(tmp_path, monkeypatch):
    resource = _make_asr_resource(tmp_path)
    lifecycle = _FakeLifecycle()
    items = _make_batch_items(tmp_path, 3)
    batch_launches = 0

    def fake_crash_after_first(argv, **kwargs):
        nonlocal batch_launches
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        batch_launches += 1
        spec = json.loads(Path(argv[argv.index("--batch-input") + 1]).read_text(encoding="utf-8"))
        # Worker finishes crop-00 atomically, then crashes before crop-01 / crop-02.
        first = spec["items"][0]
        p0 = _valid_item_payload(first, spec["hotwords"])
        Path(first["output"]).write_text(json.dumps(p0, ensure_ascii=False), encoding="utf-8")
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(moss_recording.subprocess, "run", fake_crash_after_first)
    with pytest.raises(RuntimeError, match="MOSS batch worker failed"):
        moss_recording.process_moss_supplementary_batch(
            items, resource=resource, lifecycle=lifecycle, source_language="zh",
        )
    assert batch_launches == 1

    # crop-00 has independent terminal receipts and no latch; crop-01/02 stay latched.
    assert (Path(items[0]["output_dir"]) / "manifest.json").is_file()
    assert not (Path(items[0]["output_dir"]) / moss_recording.SUPPLEMENTARY_ATTEMPT_LATCH).exists()
    assert (Path(items[1]["output_dir"]) / moss_recording.SUPPLEMENTARY_ATTEMPT_LATCH).is_file()
    assert (Path(items[2]["output_dir"]) / moss_recording.SUPPLEMENTARY_ATTEMPT_LATCH).is_file()
    for it in items:
        assert not (Path(it["output_dir"]) / ".native-dialogue.worker.json").exists()

    # On resume=True, crop-00 is reused and crop-01/02 stay unknown_attempt (NEVER replayed!).
    res_resume = moss_recording.process_moss_supplementary_batch(
        items, resource=resource, lifecycle=lifecycle, source_language="zh", resume=True,
    )
    assert batch_launches == 1
    assert res_resume["batch"]["model_loaded"] is False
    assert res_resume["batch"]["reused_count"] == 1
    assert res_resume["batch"]["unknown_attempt_count"] == 2
    assert res_resume["items"]["crop-00"]["status"] == "reused"
    assert res_resume["items"]["crop-01"]["status"] == "unknown_attempt"
    assert res_resume["items"]["crop-02"]["status"] == "unknown_attempt"


def test_failed_lifecycle_admission_does_not_latch_items_and_duplicate_output_dir_rejected(tmp_path, monkeypatch):
    resource = _make_asr_resource(tmp_path)
    items = _make_batch_items(tmp_path, 2)

    # Duplicate output_dir must be rejected before any lease or file mutation.
    dup_items = [items[0], {**items[1], "output_dir": items[0]["output_dir"]}]
    with pytest.raises(ValueError, match="Duplicate supplementary MOSS output_dir"):
        moss_recording.process_moss_supplementary_batch(
            dup_items, resource=resource, lifecycle=_FakeLifecycle(), source_language="zh",
        )

    class _FailingLifecycle:
        @contextmanager
        def worker(self, *, resource_name: str, min_free_vram_mb: int = 0):
            raise RuntimeError("GPU busy")
            yield  # pragma: no cover

    monkeypatch.setattr(
        moss_recording.subprocess, "run",
        lambda argv, **k: SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        if "--identity" in argv else pytest.fail("worker must not launch when admission fails"),
    )
    with pytest.raises(RuntimeError, match="GPU busy"):
        moss_recording.process_moss_supplementary_batch(
            items, resource=resource, lifecycle=_FailingLifecycle(), source_language="zh",
        )
    # Neither item may be latched as unknown_attempt because the worker never launched.
    for it in items:
        assert not (Path(it["output_dir"]) / moss_recording.SUPPLEMENTARY_ATTEMPT_LATCH).exists()
