"""Offline Q1 story-card feasibility harness (#157 Q1).

Compares two candidate-finding methods on the audit episode and two unseen series:
  Method A (static_regions): OpenCV/NumPy text-like regions outside the bottom
    caption band that hold still across consecutive 1-fps frames.
  Method B (bounded_fullframe_scan): Qwen4 3x3 contact-sheet scan at 0.5 fps.

Every candidate from either method is verified by reading at least two separate
frames with Qwen4, and names are cross-checked against dialogue captions.
No production pipeline files are modified.
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import time
from typing import Any

import cv2
import numpy as np

from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import image_content_block
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client

SCAN_PROMPT = (
    "You are scanning a 3x3 numbered contact sheet (cells 1..9) of video frames from a Chinese show. "
    "Identify ONLY cells that display an on-screen STORY CARD: a character/faction name card, place name, "
    "time jump (e.g., 'Three years later'), chapter/episode title, or in-world object/skill label. "
    "IGNORE: bottom-center dialogue subtitles, corner channel logos/watermarks, sponsor/ad banners, "
    "opening/ending staff credits, and age/disclaimer notices. "
    "Return JSON listing only cells that have a clear story card."
)

VERIFY_PROMPT = (
    "You are given two separate video frames from the same candidate story-card interval. "
    "Verify whether BOTH frames show a real on-screen STORY CARD (character/faction name, place name, "
    "time jump, chapter title, or in-world label — NOT bottom dialogue subtitles, credits, ads, or logos). "
    "Transcribe the exact Chinese text of the story card (without bottom dialogue subtitles), classify its "
    "card_class and lettering_style (standard_horizontal, vertical, or brush_lettering), and report whether "
    "both frames show the same card."
)

SCAN_SCHEMA = {
    "type": "object",
    "properties": {
        "hits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cell": {"type": "integer", "minimum": 1, "maximum": 9},
                    "text": {"type": "string"},
                    "card_class": {"type": "string", "enum": ["character_name", "place", "time_jump", "title", "in_world_sign"]},
                    "lettering_style": {"type": "string", "enum": ["standard_horizontal", "vertical", "brush_lettering"]},
                },
                "required": ["cell", "text", "card_class", "lettering_style"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["hits"],
    "additionalProperties": False,
}

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "is_story_card": {"type": "boolean"},
        "agrees_across_frames": {"type": "boolean"},
        "text": {"type": "string"},
        "card_class": {"type": "string", "enum": ["character_name", "place", "time_jump", "title", "in_world_sign", "not_a_card"]},
        "lettering_style": {"type": "string", "enum": ["standard_horizontal", "vertical", "brush_lettering", "none"]},
        "region": {"type": "string", "enum": ["top", "left", "right", "center", "bottom", "none"]},
    },
    "required": ["is_story_card", "agrees_across_frames", "text", "card_class", "lettering_style", "region"],
    "additionalProperties": False,
}


def sample_frames_1fps(media: pathlib.Path, out_dir: pathlib.Path, *, width: int = 640) -> list[tuple[float, pathlib.Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("f_*.jpg"))
    if not existing:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-i", str(media),
                "-map", "0:V:0", "-vf", f"fps=1,scale={width}:-2",
                "-q:v", "5", "-y", str(out_dir / "f_%05d.jpg"),
            ],
            check=True,
        )
        existing = sorted(out_dir.glob("f_%05d.jpg") if False else out_dir.glob("f_*.jpg"))
    # ffmpeg fps=1 emits frame 1 at t=0.5s, frame k at t=k-0.5s
    return [(float(idx) + 0.5, p) for idx, p in enumerate(existing)]


def _extract_text_boxes(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect high-contrast text-like boxes outside the bottom caption band (y < 0.78)."""
    h, w = gray.shape
    roi_h = int(h * 0.78)
    roi = gray[:roi_h, :]
    # Sobel gradient magnitude highlights sharp glyph strokes
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mask = (mag > 90.0).astype(np.uint8) * 255
    # Morph close both horizontally and vertically to group characters into cards
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 17))
    closed = cv2.bitwise_or(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kh),
                            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kv))
    num, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if bw < 20 or bh < 14 or bw > int(w * 0.65) or bh > int(h * 0.55):
            continue
        if area < 180 or (bw * bh) > int(w * h * 0.18):
            continue
        # Exclude persistent top-corner logo zones (top 11%, outer 18%)
        if y < int(h * 0.11) and (x < int(w * 0.18) or (x + bw) > int(w * 0.82)):
            continue
        # Check stroke edge density inside box (text has moderate-to-high edge ratio)
        edge_ratio = float(np.count_nonzero(mask[y:y + bh, x:x + bw])) / float(bw * bh)
        if 0.08 <= edge_ratio <= 0.65:
            boxes.append((int(x), int(y), int(x + bw), int(y + bh)))
    return boxes


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, ua)


def detect_static_regions(frames: list[tuple[float, pathlib.Path]], *, max_candidates: int = 45) -> list[dict[str, Any]]:
    """Method A: track static text-like regions outside caption band across consecutive 1-fps frames."""
    active: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    for t, fpath in frames:
        gray = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        boxes = _extract_text_boxes(gray)
        matched_active: set[int] = set()
        new_active: list[dict[str, Any]] = []
        for box in boxes:
            best_idx = -1
            best_iou = 0.0
            for idx, tr in enumerate(active):
                if idx in matched_active:
                    continue
                ov = _iou(box, tr["box"])
                if ov >= 0.55 and ov > best_iou:
                    best_iou = ov
                    best_idx = idx
            if best_idx >= 0 and prev_gray is not None:
                tr = active[best_idx]
                x0, y0, x1, y1 = tr["box"]
                patch_a = prev_gray[y0:y1, x0:x1].astype(np.float32)
                patch_b = gray[y0:y1, x0:x1].astype(np.float32)
                diff = float(np.mean(np.abs(patch_a - patch_b)))
                if diff <= 12.0:  # holds still!
                    tr["end_s"] = t
                    tr["count"] += 1
                    tr["diff_sum"] += diff
                    matched_active.add(best_idx)
                    new_active.append(tr)
                    continue
            new_active.append({"start_s": t, "end_s": t, "box": box, "count": 1, "diff_sum": 0.0})
        for idx, tr in enumerate(active):
            if idx not in matched_active:
                finished.append(tr)
        active = new_active
        prev_gray = gray
    finished.extend(active)
    # Keep runs holding still for 2..14 seconds (filters 1s noise and >14s static logos/UI)
    kept = [tr for tr in finished if 2 <= tr["count"] <= 14]
    # Merge overlapping time intervals into distinct candidate windows
    kept.sort(key=lambda x: x["start_s"])
    merged: list[dict[str, Any]] = []
    for tr in kept:
        if merged and tr["start_s"] <= merged[-1]["end_s"] + 1.0:
            merged[-1]["end_s"] = max(merged[-1]["end_s"], tr["end_s"])
            merged[-1]["boxes"].append(tr["box"])
        else:
            merged.append({"start_s": tr["start_s"], "end_s": tr["end_s"], "boxes": [tr["box"]]})
    return merged[:max_candidates]


def build_contact_sheet(batch: list[tuple[float, pathlib.Path]]) -> bytes:
    """Pack up to 9 frames into a 3x3 numbered JPEG contact sheet (960x540)."""
    cw, ch = 320, 180
    sheet = np.zeros((ch * 3, cw * 3, 3), dtype=np.uint8)
    for idx, (t, fp) in enumerate(batch[:9]):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        resized = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        r, c = divmod(idx, 3)
        cv2.rectangle(resized, (0, 0), (54, 24), (0, 0, 0), -1)
        cv2.putText(resized, f"{idx + 1}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = resized
    ok, enc = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    assert ok
    return enc.tobytes()


def run_bounded_fullframe_scan(client: Any, frames: list[tuple[float, pathlib.Path]], *, step_s: int = 2) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Method B: 3x3 contact-sheet scan at 0.5 fps."""
    sub = frames[::step_s]
    raw_hits: list[dict[str, Any]] = []
    p_tok = c_tok = reqs = 0
    t0 = time.monotonic()
    for i in range(0, len(sub), 9):
        batch = sub[i:i + 9]
        jpg = build_contact_sheet(batch)
        resp = client.complete(
            messages=[
                {"role": "system", "content": SCAN_PROMPT},
                {"role": "user", "content": [
                    image_content_block(jpg, media_type="image/jpeg"),
                    {"type": "text", "text": f"Inspect cells 1..{len(batch)} and return any story card hits."},
                ]},
            ],
            max_tokens=512,
            temperature=0.0,
            thinking_budget=0,
            response_format={"type": "json_schema", "schema": SCAN_SCHEMA},
        )
        reqs += 1
        u = resp.get("usage") or {}
        p_tok += int(u.get("prompt_tokens", 0))
        c_tok += int(u.get("completion_tokens", 0))
        parsed = json.loads(resp["choices"][0]["message"]["content"])
        for hit in parsed.get("hits") or []:
            cell = int(hit["cell"]) - 1
            if 0 <= cell < len(batch):
                raw_hits.append({"t": batch[cell][0], **hit})
    # Merge consecutive hits (<= 3s apart) into intervals
    raw_hits.sort(key=lambda h: h["t"])
    merged: list[dict[str, Any]] = []
    for h in raw_hits:
        if merged and h["t"] <= merged[-1]["end_s"] + 3.0 and (
            h["text"] == merged[-1]["scan_text"] or h["card_class"] == merged[-1]["card_class"]
        ):
            merged[-1]["end_s"] = h["t"]
        else:
            merged.append({
                "start_s": h["t"], "end_s": h["t"] + 1.5,
                "scan_text": h["text"], "card_class": h["card_class"], "lettering_style": h["lettering_style"],
            })
    return merged, {"requests": reqs, "prompt_tokens": p_tok, "completion_tokens": c_tok, "wall_s": round(time.monotonic() - t0, 2)}


def verify_candidates_two_frames(client: Any, media: pathlib.Path, cands: list[dict[str, Any]], tmp_dir: pathlib.Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read each candidate from 2 separate frames (30%, 70%) via Qwen4."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    verified: list[dict[str, Any]] = []
    p_tok = c_tok = reqs = 0
    t0 = time.monotonic()
    for idx, c in enumerate(cands):
        s, e = float(c["start_s"]), float(c["end_s"])
        dur = max(0.8, e - s)
        t1, t2 = s + 0.25 * dur, s + 0.75 * dur
        imgs = []
        for k, ts in enumerate((t1, t2)):
            fp = tmp_dir / f"v_{idx:03d}_{k}.jpg"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{ts:.2f}", "-i", str(media),
                 "-map", "0:V:0", "-frames:v", "1", "-vf", "scale='min(960,iw)':-2", "-q:v", "4", "-y", str(fp)],
                check=False,
            )
            if fp.is_file() and fp.stat().st_size > 0:
                imgs.append(fp.read_bytes())
        if len(imgs) < 2:
            continue
        resp = client.complete(
            messages=[
                {"role": "system", "content": VERIFY_PROMPT},
                {"role": "user", "content": [
                    image_content_block(imgs[0], media_type="image/jpeg"),
                    image_content_block(imgs[1], media_type="image/jpeg"),
                    {"type": "text", "text": "Verify whether both frames show the same story card and transcribe its exact Chinese text."},
                ]},
            ],
            max_tokens=256,
            temperature=0.0,
            thinking_budget=0,
            response_format={"type": "json_schema", "schema": VERIFY_SCHEMA},
        )
        reqs += 1
        u = resp.get("usage") or {}
        p_tok += int(u.get("prompt_tokens", 0))
        c_tok += int(u.get("completion_tokens", 0))
        parsed = json.loads(resp["choices"][0]["message"]["content"])
        if parsed["is_story_card"] and parsed["agrees_across_frames"] and parsed["text"].strip():
            verified.append({
                "start_s": round(s, 2), "end_s": round(e, 2),
                "text": parsed["text"].strip(),
                "card_class": parsed["card_class"],
                "lettering_style": parsed["lettering_style"],
                "region": parsed["region"],
            })
    return verified, {"requests": reqs, "prompt_tokens": p_tok, "completion_tokens": c_tok, "wall_s": round(time.monotonic() - t0, 2)}


def _norm_zh(s: str) -> str:
    return "".join(ch for ch in s if "\u3400" <= ch <= "\u9fff" or ch.isalnum())


def score_against_gt(preds: list[dict[str, Any]], gt_signs: list[dict[str, Any]]) -> dict[str, Any]:
    """Score detected cards against ground-truth story signs (excluding credit_disclaimer & promotional_footer)."""
    gt = [s for s in gt_signs if s.get("class") not in ("credit_disclaimer", "promotional_footer")]
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    exact = 0
    start_errs: list[float] = []
    end_errs: list[float] = []
    by_style: dict[str, dict[str, int]] = {}
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gt):
            if gi in matched_gt:
                continue
            if p["start_s"] <= float(g["end"]) + 2.5 and p["end_s"] >= float(g["start"]) - 2.5:
                matched_gt.add(gi)
                matched_pred.add(pi)
                st = p.get("lettering_style", "unknown")
                by_style.setdefault(st, {"matched": 0, "exact": 0})
                by_style[st]["matched"] += 1
                if _norm_zh(p["text"]) == _norm_zh(g["text"]) or _norm_zh(g["text"]) in _norm_zh(p["text"]):
                    exact += 1
                    by_style[st]["exact"] += 1
                start_errs.append(abs(p["start_s"] - float(g["start"])))
                end_errs.append(abs(p["end_s"] - float(g["end"])))
                break
    return {
        "gt_cards": len(gt),
        "found": len(matched_gt),
        "false_cards": len(preds) - len(matched_pred),
        "exact_reading": exact,
        "by_style": by_style,
        "median_start_err_s": round(float(np.median(start_errs)), 2) if start_errs else None,
        "median_end_err_s": round(float(np.median(end_errs)), 2) if end_errs else None,
    }


def main() -> None:
    out_root = pathlib.Path("/workspace/nvidia-transcribe/outputs/eval/issue157-q1")
    out_root.mkdir(parents=True, exist_ok=True)

    episodes = [
        (
            "audit_ep",
            pathlib.Path("/workspace/nvidia-transcribe/outputs/studio/jobs/7870d9245eb54dabb507f38c46661019/asr/recording.contract.json"),
            None,
            pathlib.Path("/workspace/nvidia-transcribe/outputs/eval/issue155-o5/audit-ep/burned-captions.reader.json"),
        ),
        (
            "unseen_series1_143",
            pathlib.Path("/workspace/nvidia-transcribe/outputs/eval/issue143-review/asr/recording.contract.json"),
            pathlib.Path("/workspace/nvidia-transcribe/outputs/eval/issue143-review/output/source-track.signs.json"),
            None,
        ),
        (
            "unseen_series2_144",
            pathlib.Path("/workspace/nvidia-transcribe/outputs/eval/issue144/j4/e114b/asr/recording.contract.json"),
            pathlib.Path("/workspace/nvidia-transcribe/outputs/eval/issue144/j4/e114b/output/source-track.signs.json"),
            None,
        ),
    ]

    reg = load_model_resources("/workspace/nvidia-transcribe/configs/model-resources.local.json")
    resource = next(r for r in reg.resources.values() if getattr(r, "adapter", None) == "ninfer_qwen4")
    lifecycle = ModelLifecycle()
    summary: dict[str, Any] = {}

    with managed_text_client(lifecycle, resource, timeout_s=120.0, reasoning_effort=None) as client:
        client.bind_native_attempt_journal(out_root / "binding.json")
        for ep_name, rec_path, gt_path, cap_reader_path in episodes:
            rec = json.loads(rec_path.read_text())
            media = pathlib.Path(rec["source"]["path"])
            ep_dir = out_root / ep_name
            t_s0 = time.monotonic()
            frames = sample_frames_1fps(media, ep_dir / "frames_1fps")
            sample_s = round(time.monotonic() - t_s0, 2)

            # Method A: static regions
            t_a0 = time.monotonic()
            cands_a = detect_static_regions(frames)
            det_a_s = round(time.monotonic() - t_a0, 2)
            ver_a, stats_va = verify_candidates_two_frames(client, media, cands_a, ep_dir / "ver_a")

            # Method B: bounded full-frame 3x3 scan
            cands_b, stats_sb = run_bounded_fullframe_scan(client, frames, step_s=2)
            ver_b, stats_vb = verify_candidates_two_frames(client, media, cands_b, ep_dir / "ver_b")

            # Independent spelling check against dialogue captions (when available)
            caption_text = ""
            if cap_reader_path and cap_reader_path.is_file():
                rd = json.loads(cap_reader_path.read_text())
                caption_text = " ".join(str(r.get("text") or "") for r in rd.get("readings") or rd.get("cues") or [])
            else:
                caption_text = " ".join(str(u.get("source_text") or "") for u in rec.get("utterances") or [])
            cap_hits_b = [v["text"] for v in ver_b if len(_norm_zh(v["text"])) >= 2 and _norm_zh(v["text"]) in _norm_zh(caption_text)]

            gt_signs = json.loads(gt_path.read_text()).get("signs", []) if gt_path and gt_path.is_file() else None
            score_a = score_against_gt(ver_a, gt_signs) if gt_signs is not None else None
            score_b = score_against_gt(ver_b, gt_signs) if gt_signs is not None else None

            summary[ep_name] = {
                "frames_1fps": len(frames),
                "sample_s": sample_s,
                "method_a_static": {
                    "raw_candidates": len(cands_a), "detect_s": det_a_s,
                    "verified_cards": len(ver_a), "verify_stats": stats_va,
                    "score": score_a, "cards": ver_a,
                },
                "method_b_fullframe": {
                    "raw_candidates": len(cands_b), "scan_stats": stats_sb,
                    "verified_cards": len(ver_b), "verify_stats": stats_vb,
                    "score": score_b, "caption_spelling_corroborated": len(cap_hits_b),
                    "cards": ver_b,
                },
            }
            print(f"\n=== {ep_name} ({len(frames)} frames, sample={sample_s}s) ===")
            print(f"  Method A (static_regions): raw={len(cands_a)} ({det_a_s}s) -> verified={len(ver_a)} (reqs={stats_va['requests']}, wall={stats_va['wall_s']}s) score={score_a}")
            print(f"  Method B (fullframe_scan): raw={len(cands_b)} (scan_reqs={stats_sb['requests']}, wall={stats_sb['wall_s']}s) -> verified={len(ver_b)} (ver_reqs={stats_vb['requests']}, wall={stats_vb['wall_s']}s) score={score_b} cap_corrob={len(cap_hits_b)}")

    (out_root / "q1-report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nSaved:", out_root / "q1-report.json")


if __name__ == "__main__":
    main()
