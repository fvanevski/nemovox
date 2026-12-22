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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--identity", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--audio")
    p.add_argument("--output")
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--hotwords", default="[]", help="JSON list appended as the documented hotword hint")
    a = p.parse_args()
    if a.identity:
        print(json.dumps(identity(), sort_keys=True))
        return
    if not all((a.checkpoint, a.audio, a.output, a.max_new_tokens)):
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
    start = time.perf_counter()
    hotwords = json.loads(a.hotwords)
    if not isinstance(hotwords, list) or not all(isinstance(w, str) and w.strip() for w in hotwords):
        raise ValueError("hotwords must be a JSON list of non-empty strings")
    # The model card's hotword recipe: append a short hint to the default prompt.
    prompt = DEFAULT_PROMPT + ("热词提示：" + ", ".join(hotwords) if hotwords else "")
    # The package's generate_transcription without a stopping hook, plus an
    # active runaway stop checked on the decoded generation while it is produced.
    autocast = torch.amp.autocast("cuda", dtype=dtype)
    with autocast:
        inputs = prepare_inputs(processor, build_transcription_messages(a.audio, prompt=prompt),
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
    config.max_new_tokens = a.max_new_tokens
    config.do_sample = False
    with torch.inference_mode(), autocast:
        outputs = model.generate(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                 input_features=inputs["input_features"],
                                 audio_feature_lengths=inputs["audio_feature_lengths"],
                                 audio_chunk_mapping=inputs["audio_chunk_mapping"],
                                 generation_config=config,
                                 stopping_criteria=StoppingCriteriaList([stop]))
    generated_ids = outputs[0][prompt_len:]
    result = {"text": processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip(),
              "prompt_len": prompt_len, "generated_tokens": int(generated_ids.numel())}
    payload = {
        "text": result["text"], "prompt_len": result["prompt_len"],
        "generated_tokens": result["generated_tokens"], "max_new_tokens": a.max_new_tokens,
        "generation_control": {"policy": control.POLICY,
                               **({"status": "stopped", **stop.found} if stop.found else {"status": "completed"})},
        "max_input_tokens": 131072, "prompt": prompt, "hotwords": hotwords,
        "device": str(actual.device), "dtype": str(actual.dtype), "load_s": load_s,
        "inference_s": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    Path(a.output).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
