"""Isolated local MOSS worker. Invoked by the recording stage under its GPU lease."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from pathlib import Path


def identity():
    spec = importlib.util.find_spec("moss_transcribe_diarize")
    if spec is None or spec.origin is None:
        raise RuntimeError("Pinned MOSS inference package is unavailable")
    root = Path(spec.origin).parent
    return {
        "python": sys.version,
        "executable": str(Path(sys.executable).resolve()),
        "packages": sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                           if d.metadata.get("Name")),
        "moss_code": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(root.rglob("*.py"))},
    }


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _transcribe_one(*, model, processor, device, dtype, audio_path: str, max_new_tokens: int,
                    hotwords: list[str], control, build_transcription_messages, prepare_inputs,
                    DEFAULT_PROMPT, StoppingCriteria, StoppingCriteriaList, torch):
    start = time.perf_counter()
    # The model card's hotword recipe: append a short hint to the default prompt.
    prompt = DEFAULT_PROMPT + ("热词提示：" + ", ".join(hotwords) if hotwords else "")
    # The package's generate_transcription without a stopping hook, plus an
    # active runaway stop checked on the decoded generation while it is produced.
    autocast = torch.amp.autocast("cuda", dtype=dtype)
    with autocast:
        inputs = prepare_inputs(processor, build_transcription_messages(audio_path, prompt=prompt),
                                max_length=131072, device=device).to(device)
    prompt_len = int(inputs["attention_mask"][0].sum().item())

    class RunawayStop(StoppingCriteria):
        def __init__(self):
            self.checked = 0
            self.found = None

        def __call__(self, input_ids, scores, **kwargs):
            produced = input_ids.shape[1] - prompt_len
            if self.found is None and produced - self.checked >= control.CHECK_EVERY_TOKENS:
                self.checked = produced
                found = control.runaway(processor.tokenizer.decode(input_ids[0, prompt_len:],
                                                                   skip_special_tokens=True))
                if found is not None:
                    self.found = {**found, "stopped_at_tokens": produced}
            return torch.full((input_ids.shape[0],), self.found is not None,
                              dtype=torch.bool, device=input_ids.device)

    stop = RunawayStop()
    config = __import__("copy").deepcopy(model.generation_config)
    config.max_new_tokens = max_new_tokens
    config.do_sample = False
    with torch.inference_mode(), autocast:
        outputs = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                 input_features=inputs["input_features"],
                                 audio_feature_lengths=inputs["audio_feature_lengths"],
                                 audio_chunk_mapping=inputs["audio_chunk_mapping"],
                                 generation_config=config,
                                 stopping_criteria=StoppingCriteriaList([stop]))
    generated_ids = outputs[0][prompt_len:]
    text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    generated_tokens = int(generated_ids.numel())
    del outputs, inputs, generated_ids
    return {
        "text": text,
        "prompt_len": prompt_len,
        "generated_tokens": generated_tokens,
        "max_new_tokens": max_new_tokens,
        "generation_control": {"policy": control.POLICY,
                               **({"status": "stopped", **stop.found} if stop.found else {"status": "completed"})},
        "max_input_tokens": 131072,
        "prompt": prompt,
        "hotwords": hotwords,
        "device": str(device),
        "dtype": str(dtype),
        "inference_s": time.perf_counter() - start,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--identity", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--audio")
    p.add_argument("--output")
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--hotwords", default="[]", help="JSON list appended as the documented hotword hint")
    p.add_argument("--batch-input", help="JSON batch specification for multi-crop supplementary inference")
    p.add_argument("--batch-output", help="JSON output receipt path for multi-crop supplementary inference")
    a = p.parse_args()
    if a.identity:
        print(json.dumps(identity(), sort_keys=True))
        return
    batch_mode = bool(a.batch_input or a.batch_output)
    if batch_mode:
        if not all((a.checkpoint, a.batch_input, a.batch_output)):
            p.error("batch inference requires checkpoint, batch-input, and batch-output")
    elif not all((a.checkpoint, a.audio, a.output, a.max_new_tokens)):
        p.error("inference requires checkpoint/audio/output/token limit")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    from transformers import StoppingCriteria, StoppingCriteriaList
    from moss_transcribe_diarize.inference_utils import (
        DEFAULT_PROMPT, build_transcription_messages, prepare_inputs,
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import moss_generation_control as control

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("MOSS requires admitted CUDA BF16; no CPU fallback")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(a.checkpoint, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.checkpoint, trust_remote_code=True, local_files_only=True,
        torch_dtype=dtype, attn_implementation="sdpa",
    ).to(device).eval()
    actual = next(model.parameters())
    if actual.device != device or actual.dtype != dtype:
        raise RuntimeError("MOSS model did not load on the admitted CUDA BF16 device")
    load_s = time.perf_counter() - start

    if not batch_mode:
        hotwords = json.loads(a.hotwords)
        if not isinstance(hotwords, list) or not all(isinstance(w, str) and w.strip() for w in hotwords):
            raise ValueError("hotwords must be a JSON list of non-empty strings")
        item_payload = _transcribe_one(
            model=model, processor=processor, device=actual.device, dtype=actual.dtype,
            audio_path=a.audio, max_new_tokens=a.max_new_tokens, hotwords=hotwords,
            control=control, build_transcription_messages=build_transcription_messages,
            prepare_inputs=prepare_inputs, DEFAULT_PROMPT=DEFAULT_PROMPT,
            StoppingCriteria=StoppingCriteria, StoppingCriteriaList=StoppingCriteriaList, torch=torch,
        )
        payload = {
            **item_payload,
            "load_s": load_s,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        Path(a.output).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return

    spec = json.loads(Path(a.batch_input).read_text(encoding="utf-8"))
    hotwords = spec.get("hotwords", [])
    if not isinstance(hotwords, list) or not all(isinstance(w, str) and w.strip() for w in hotwords):
        raise ValueError("hotwords must be a JSON list of non-empty strings")
    items = spec.get("items")
    if not isinstance(items, list):
        raise ValueError("batch items must be a list")
    seen_ids = set()
    results = {}
    item_ids = []
    for item in items:
        item_id = item["id"]
        if not isinstance(item_id, str) or not item_id or item_id in seen_ids:
            raise ValueError(f"Duplicate or invalid batch item id: {item_id!r}")
        seen_ids.add(item_id)
        audio_path = item["audio"]
        expected_sha = item["audio_sha256"]
        actual_sha = _sha256_file(audio_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Batch item {item_id} PCM digest mismatch before inference")
        item_payload = _transcribe_one(
            model=model, processor=processor, device=actual.device, dtype=actual.dtype,
            audio_path=audio_path, max_new_tokens=int(item["max_new_tokens"]), hotwords=hotwords,
            control=control, build_transcription_messages=build_transcription_messages,
            prepare_inputs=prepare_inputs, DEFAULT_PROMPT=DEFAULT_PROMPT,
            StoppingCriteria=StoppingCriteria, StoppingCriteriaList=StoppingCriteriaList, torch=torch,
        )
        item_payload["id"] = item_id
        item_payload["audio_sha256"] = actual_sha
        item_payload["load_s"] = 0.0
        # Publish per-item raw worker file atomically so completed items survive a later mid-batch failure.
        if item.get("output"):
            _write_atomic(Path(item["output"]), item_payload)
        results[item_id] = item_payload
        item_ids.append(item_id)
        # Keep GPU memory bounded across long multi-crop batches.
        torch.cuda.empty_cache()

    batch_payload = {
        "device": str(actual.device),
        "dtype": str(actual.dtype),
        "load_s": load_s,
        "item_ids": item_ids,
        "results": results,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    _write_atomic(Path(a.batch_output), batch_payload)


if __name__ == "__main__":
    main()
