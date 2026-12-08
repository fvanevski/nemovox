"""Synthetic specialist transport and managed-session fixtures.

Keep native row and batch receipts valid; patch only external execution
boundaries. The real translation, review, checkpoint and rendering code runs.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

from nvidia_transcribe import specialist_translation as st
from nvidia_transcribe import subtitle_pipeline as pipeline
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.selected_models import MT, PACKAGES, digest, selected_identity
from nvidia_transcribe.specialist_prompts import native_request


def resources():
    registry = load_model_resources(environ={})
    return {role: registry.resolve(role) for role in
            ("primary_translation", "fallback_translation", "translation_review", "visual_inspection")}


def native_row(adapter, item, state):
    spec = MT[adapter]
    cap = spec["settings"]["max_tokens"]
    req = item["request"]
    return {"id": item["id"], "request_sha256": digest(req),
            "native_request_sha256": digest(native_request(adapter, req, spec["id"], cap)),
            "prompt_ids_sha256": "1"*64, "input_tokens": 11,
            "output_tokens": cap if state == "length" else 4, "cache_tokens": 0,
            "finish_reason": "length" if state == "length" else "stop", "stop_reason": None,
            "text": "partial" if state == "length" else "" if state == "invalid_text" else f"{adapter} {item['id']}",
            "state": state}


def batch(adapter):
    return {"identity": selected_identity(adapter), "settings": deepcopy(MT[adapter]["settings"]),
            "packages": PACKAGES, "gpu_restored": True, "device": "cuda:0",
            "compute_capability": "12.0", "torch_cuda": "13.0",
            "worker_sha256": "2"*64, "python_sha256": "3"*64,
            "quantization_sha256": "4"*64, "wall_s": 12.0, "batch_load_s": 10.0,
            "batch_infer_s": 1.0, "sampled_owned_peak_mib": 8000, "sample_count": 12}


def install_mt(monkeypatch, translations, *, joint="He said to go west."):
    calls = []
    def run(resource, items, lifecycle):
        calls.append(deepcopy(items))
        rows = []
        for item in items:
            row = native_row(resource.adapter, item, "succeeded")
            row["text"] = translations.get(item["id"], joint)
            rows.append(row)
        return rows, {**batch(resource.adapter),
                      "row_sha256_by_id": {r["id"]: digest(r) for r in rows}}
    monkeypatch.setattr(st, "run_mt", run)
    return calls


def pipeline_bindings(monkeypatch, client, cfg):
    """Use the real selected bindings, with a synthetic managed model session."""
    from dataclasses import replace
    bindings = resources()
    @contextmanager
    def managed(manager, resource, **kwargs):
        assert resource.fingerprint() == bindings["translation_review"].fingerprint()
        assert kwargs["wire_protocol"] == "ninfer_messages"
        yield client
    monkeypatch.setattr(pipeline, "managed_text_client", managed)
    cfg = replace(cfg, translation_review=replace(cfg.translation_review,
                  resource_fingerprint=bindings["translation_review"].fingerprint()))
    return {"config": cfg, "lifecycle": SimpleNamespace(selected_stages=[]),
            "lifecycle_resources": bindings}
