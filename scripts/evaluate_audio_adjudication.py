"""Offline #155 O1 independent audio adjudication feasibility study.

Evaluates unprompted MOSS crops and CPU Whisper (``source_challenger``) across
three crop shapes (``tight``, ``padded``, ``neighbors``) on frozen disputed
lines, matched correct controls, and missed utterances from both the exposed
audit episode and independent machine-scored episodes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

from opencc import OpenCC

from nvidia_transcribe import recognition_hints, source_track
from nvidia_transcribe.media import compute_file_sha256, extract_wav_segment
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.source_recovery_runtime import atomic, pcm_slice, worker, worker_identity

PROTOCOL = "issue155-o1/v1"
CROP_SHAPES = ("tight", "padded", "neighbors")
ERROR_TYPES = (
    "same_sound_name",
    "same_sound",
    "near_sound",
    "different_words",
    "missing",
    "control_correct",
)
PAD_S = 0.5
NEIGHBOR_MAX_S = 5.0
MIN_CROP_S = 0.4
RATE = 16000

_T2S = OpenCC("t2s")
_MOSS_TAG = re.compile(r"\[[^\]]+\]")


def normalize_text(text: str, language: str = "zh") -> str:
    raw = text or ""
    if language == "zh":
        raw = _T2S.convert(raw)
    return source_track._comparable(raw, language)


def _pinyin_seq(text: str, language: str) -> str:
    if language != "zh":
        return normalize_text(text, language)
    from pypinyin import Style, lazy_pinyin
    norm = normalize_text(text, language)
    return " ".join(lazy_pinyin(norm, style=Style.NORMAL))


def char_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def best_window_similarity(hyp: str, target: str) -> float:
    """Best local similarity of ``target`` inside a potentially longer ``hyp``."""
    if not hyp or not target:
        return 0.0
    if target in hyp:
        return 1.0
    if len(hyp) <= len(target) + 2:
        return char_similarity(hyp, target)
    best = char_similarity(hyp, target)
    tlen = len(target)
    for wlen in (max(1, tlen - 2), tlen, min(len(hyp), tlen + 2)):
        for i in range(0, len(hyp) - wlen + 1):
            score = char_similarity(hyp[i:i + wlen], target)
            if score > best:
                best = score
    return best


def classify_error_type(
    asr_text: str,
    caption_text: str,
    language: str = "zh",
    *,
    is_name_error: bool = False,
) -> str:
    """Classify a frozen case into the O1 reporting categories."""
    a = normalize_text(asr_text, language)
    c = normalize_text(caption_text, language)
    if not a:
        return "missing"
    if a == c:
        return "control_correct"
    if recognition_hints.same_sound(a, c, language):
        return "same_sound_name" if is_name_error else "same_sound"
    # Check if only the differing spans share identical reading (e.g. a name inside a sentence)
    ops = [op for op in difflib.SequenceMatcher(None, a, c, autojunk=False).get_opcodes() if op[0] != "equal"]
    if ops and all(op[0] == "replace" and recognition_hints.same_sound(a[op[1]:op[2]], c[op[3]:op[4]], language) for op in ops):
        return "same_sound_name" if is_name_error else "same_sound"
    pa, pc = _pinyin_seq(a, language), _pinyin_seq(c, language)
    if char_similarity(pa, pc) >= 0.65:
        return "near_sound"
    return "different_words"


def crop_windows(
    start_s: float,
    end_s: float,
    *,
    duration_s: float,
    prev_start_s: float | None = None,
    next_end_s: float | None = None,
) -> dict[str, list[float]]:
    """Compute tight, padded, and neighbor-context audio crop bounds."""
    s = max(0.0, min(duration_s, float(start_s)))
    e = max(s, min(duration_s, float(end_s)))
    if e - s < MIN_CROP_S:
        mid = (s + e) / 2.0
        s = max(0.0, mid - MIN_CROP_S / 2.0)
        e = min(duration_s, s + MIN_CROP_S)
    tight = [round(s, 3), round(e, 3)]
    padded = [round(max(0.0, s - PAD_S), 3), round(min(duration_s, e + PAD_S), 3)]
    ns = s - PAD_S if prev_start_s is None else min(s - PAD_S, max(s - NEIGHBOR_MAX_S, float(prev_start_s)))
    ne = e + PAD_S if next_end_s is None else max(e + PAD_S, min(e + NEIGHBOR_MAX_S, float(next_end_s)))
    neighbors = [round(max(0.0, ns), 3), round(min(duration_s, ne), 3)]
    return {"tight": tight, "padded": padded, "neighbors": neighbors}


def adjudicate_hypothesis(
    hypothesis_text: str,
    *,
    asr_text: str,
    caption_text: str,
    case_type: str,
    crop_shape: str,
    language: str = "zh",
) -> dict[str, Any]:
    """Deterministically score whether one unprompted audio hypothesis supports caption, original, or neither."""
    hyp = normalize_text(hypothesis_text, language)
    asr = normalize_text(asr_text, language)
    cap = normalize_text(caption_text, language)
    sim_fn = best_window_similarity if crop_shape == "neighbors" else char_similarity

    if case_type == "missing":
        sim_cap = best_window_similarity(hyp, cap) if hyp else 0.0
        verdict = "supports_caption" if (hyp and sim_cap >= 0.50) else "neither"
        return {"verdict": verdict, "sim_caption": round(sim_cap, 4), "sim_original": 0.0, "overturned": False}

    if case_type == "control_correct":
        sim_orig = sim_fn(hyp, asr) if hyp else 0.0
        # A control is overturned if the recognizer returns confident non-matching text
        overturned = bool(hyp and sim_orig < 0.65)
        verdict = "supports_original" if (hyp and sim_orig >= 0.65) else "neither"
        return {"verdict": verdict, "sim_caption": round(sim_orig, 4), "sim_original": round(sim_orig, 4),
                "overturned": overturned}

    sim_cap = sim_fn(hyp, cap) if hyp else 0.0
    sim_orig = sim_fn(hyp, asr) if hyp else 0.0
    margin = 0.08
    if sim_cap >= 0.55 and sim_cap > sim_orig + margin:
        verdict = "supports_caption"
    elif sim_orig >= 0.55 and sim_orig > sim_cap + margin:
        verdict = "supports_original"
    else:
        verdict = "neither"
    return {"verdict": verdict, "sim_caption": round(sim_cap, 4), "sim_original": round(sim_orig, 4),
            "overturned": False}


def combined_verdict(whisper_v: dict[str, Any], moss_v: dict[str, Any], *, case_type: str) -> dict[str, Any]:
    """Conservative agreement verdict: both recognizers must agree (never MOSS alone for overturning)."""
    wv, mv = whisper_v["verdict"], moss_v["verdict"]
    if wv == mv and wv in ("supports_caption", "supports_original"):
        verdict = wv
    else:
        verdict = "neither"
    overturned = bool(case_type == "control_correct" and whisper_v["overturned"] and moss_v["overturned"])
    return {"verdict": verdict, "overturned": overturned}


def parse_moss_raw_text(raw_text: str) -> str:
    """Extract concatenated dialogue text from raw MOSS generation output."""
    return _MOSS_TAG.sub("", raw_text or "").strip()


def run_moss_batch_unprompted(
    items: Sequence[dict[str, str]],
    *,
    resource: Any,
    output_path: Path,
) -> dict[str, dict[str, Any]]:
    """Run strictly unprompted MOSS (hotwords=[]) on a batch of WAV crops in one GPU load."""
    output_path = Path(output_path)
    if output_path.is_file():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if set(cached.get("results", {})) == {x["id"] for x in items}:
            return cached["results"]

    batch_script = """
import json, os, sys, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT, build_transcription_messages, prepare_inputs

checkpoint, inp_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
items = json.loads(Path(inp_path).read_text(encoding="utf-8"))
device = torch.device("cuda:0")
dtype = torch.bfloat16
t0 = time.perf_counter()
processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint, trust_remote_code=True, local_files_only=True,
    torch_dtype=dtype, attn_implementation="sdpa",
).to(device).eval()
load_s = time.perf_counter() - t0
results = {}
t_inf = time.perf_counter()
for item in items:
    with torch.amp.autocast("cuda", dtype=dtype):
        inputs = prepare_inputs(processor, build_transcription_messages(item["path"], prompt=DEFAULT_PROMPT),
                                max_length=131072, device=device).to(device)
    prompt_len = int(inputs["attention_mask"][0].sum().item())
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    text = processor.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
    results[item["id"]] = {"raw_text": text}
Path(out_path).write_text(json.dumps({
    "load_s": round(load_s, 3),
    "infer_s": round(time.perf_counter() - t_inf, 3),
    "unprompted": True,
    "results": results,
}, ensure_ascii=False, indent=1), encoding="utf-8")
"""
    with tempfile.TemporaryDirectory(prefix="o1-moss-") as td:
        inp = Path(td) / "items.json"
        out = Path(td) / "out.json"
        inp.write_text(json.dumps(list(items)), encoding="utf-8")
        subprocess.run(
            [resource.worker_python, "-c", batch_script, str(Path(resource.checkpoint_path).resolve()), str(inp), str(out)],
            check=True,
            timeout=1800,
        )
        payload = json.loads(out.read_text(encoding="utf-8"))
    atomic(output_path, payload)
    return payload["results"]


def summarize_results(
    cases: Sequence[dict[str, Any]],
    whisper_outputs: dict[str, dict[str, Any]],
    moss_outputs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score all cases by cohort x error_type x crop_shape x recognizer."""
    summary: dict[str, Any] = {}
    per_case = []

    buckets: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    for case in cases:
        cid = case["id"]
        cohort = case["cohort"]
        etype = case["error_type"]
        lang = case.get("language", "zh")
        case_rec: dict[str, Any] = {
            "id": cid, "cohort": cohort, "error_type": etype, "shapes": {},
        }
        for shape in CROP_SHAPES:
            key = f"{cid}__{shape}"
            w_raw = whisper_outputs.get(key) or {}
            w_text = "".join(s.get("source_text") or s.get("text") or "" for s in (w_raw.get("segments") or []))
            m_raw = moss_outputs.get(key) or {}
            m_text = parse_moss_raw_text(m_raw.get("raw_text", ""))

            wv = adjudicate_hypothesis(w_text, asr_text=case["asr_text"], caption_text=case["caption_text"],
                                       case_type=etype, crop_shape=shape, language=lang)
            mv = adjudicate_hypothesis(m_text, asr_text=case["asr_text"], caption_text=case["caption_text"],
                                       case_type=etype, crop_shape=shape, language=lang)
            bv = combined_verdict(wv, mv, case_type=etype)
            case_rec["shapes"][shape] = {"whisper": wv, "moss": mv, "both_agree": bv}

            for rec_name, verdict_obj in (("whisper", wv), ("moss", mv), ("both_agree", bv)):
                for scope in (cohort, "all"):
                    b = buckets[(scope, etype, shape, rec_name)]
                    b["total"] += 1
                    b[verdict_obj["verdict"]] += 1
                    if verdict_obj["overturned"]:
                        b["overturned"] += 1
        per_case.append(case_rec)

    for (scope, etype, shape, rec_name), counts in sorted(buckets.items()):
        summary.setdefault(scope, {}).setdefault(etype, {}).setdefault(shape, {})[rec_name] = dict(counts)

    return {"protocol": PROTOCOL, "case_count": len(cases), "summary": summary, "cases": per_case}


def run_study(manifest_path: Path, output_dir: Path, model_resources_path: Path) -> dict[str, Any]:
    """Extract WAV crops and run unprompted Whisper + MOSS across all frozen cases."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(exist_ok=True)

    # Extract 16kHz mono parent WAV once per unique media file
    parent_wavs: dict[str, Path] = {}
    media_durations: dict[str, float] = {}
    for media_id, info in manifest["media"].items():
        wav = output_dir / f"parent_{media_id}.wav"
        if not wav.exists():
            dur = extract_wav_segment(info["path"], start_s=0.0, duration_s=float(info["duration_s"]),
                                      out_wav=wav, audio_stream_index=0)
        else:
            dur = info["duration_s"]
        parent_wavs[media_id] = wav
        media_durations[media_id] = float(info["duration_s"])

    # Slice all 3 crop shapes per case
    items: list[dict[str, str]] = []
    for case in cases:
        mid = case["media_id"]
        parent = parent_wavs[mid]
        dur = media_durations[mid]
        windows = case["windows"]
        for shape in CROP_SHAPES:
            lo_s, hi_s = windows[shape]
            lo = max(0, int(round(lo_s * RATE)))
            hi = min(int(round(dur * RATE)), int(round(hi_s * RATE)))
            if hi <= lo:
                hi = min(int(round(dur * RATE)), lo + int(MIN_CROP_S * RATE))
            cid = f"{case['id']}__{shape}"
            crop_wav = crops_dir / f"{cid}.wav"
            if not crop_wav.exists():
                pcm_slice(parent, crop_wav, lo, hi)
            items.append({"id": cid, "path": str(crop_wav)})

    reg = load_model_resources(str(model_resources_path))
    challenger = reg.resolve("source_challenger")
    moss_res = reg.resolve("asr")

    t_w = time.perf_counter()
    c_id = worker_identity(challenger)
    from concurrent.futures import ThreadPoolExecutor
    chunk_size = 45
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

    def _run_chunk(pair):
        idx, chunk = pair
        return worker(
            challenger, c_id, {"items": chunk, "language": "zh"},
            output_dir / f"whisper_chunk_{idx:02d}.json", resume=True,
        )

    whisper_out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for part in pool.map(_run_chunk, enumerate(chunks)):
            whisper_out.update(part)
    whisper_s = round(time.perf_counter() - t_w, 2)

    t_m = time.perf_counter()
    moss_out = run_moss_batch_unprompted(items, resource=moss_res, output_path=output_dir / "moss.json")
    moss_s = round(time.perf_counter() - t_m, 2)

    report = summarize_results(cases, whisper_out, moss_out)
    report["timings_s"] = {"whisper_cpu": whisper_s, "moss_cuda": moss_s, "crops": len(items)}
    atomic(output_dir / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model-resources", type=Path, required=True)
    args = parser.parse_args()
    report = run_study(args.manifest, args.output_dir, args.model_resources)
    print(json.dumps({"case_count": report["case_count"], "timings_s": report["timings_s"]}, indent=2))


if __name__ == "__main__":
    main()
