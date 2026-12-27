"""Story-card detection, verification, and canonical sign-record builder (#157 Q2).

Uses the Q1-validated Method B (bounded 3x3 full-frame contact-sheet scan at
0.5 fps + 2-frame Qwen4 verification) to extract story cards (time jumps,
places, character/faction names, titles, in-world signs) from video when no
embedded source-track sign record is already present.

Uncertain readings are recorded in ``picture-cards.json`` and NOT delivered.
Credits, advertisements, logos, and watermarks are filtered out.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from nvidia_transcribe import reasoning_uses
from nvidia_transcribe.media import DECODERS, still_jpegs
from nvidia_transcribe.ninfer_messages_client import RequestNotSent, image_content_block

SCHEMA = "nemovox-picture-cards/v1"
RECORD_NAME = "picture-cards.json"
CHECKPOINT_NAME = "picture-cards.checkpoint.json"
DEFAULT_STEP_S = 2
DEFAULT_MAX_SHEETS = 120
DEFAULT_MAX_VERIFY = 45

SUPPLEMENTARY_CARD_POLICY = "supplementary-visual-card/v1"
SUPPLEMENTARY_CARD_DISPOSITION: dict[str, Any] = {
    "policy": SUPPLEMENTARY_CARD_POLICY,
    "evaluated_class": "silent_commentary_and_art_direction",
    "disposition": "deferred",
    "automatic_admission": False,
    "protected_classes": ["character_name", "place", "time_jump", "title", "in_world_sign"],
    "excluded_confounders": [
        "staff_credits",
        "advertisements",
        "lyric_graphics",
        "background_art",
        "title_repeats",
    ],
    "reason": (
        "Broad non-dialogue visual observations in retained episodes are dominated by "
        "OP/ED lyrics, staff credits, bottom-band script mismatches, and short graphic noise; "
        "additional silent-commentary capture is deferred to protect dialogue and confirmed story signs."
    ),
}

_CREDIT_OR_AD_RE = re.compile(
    r"(导演|分镜|编剧|出品|制片|配音|统筹|监制|美术|特效|字幕|作词|作曲|演唱|原著|版权|"
    r"鸣谢|总策划|执行导演|动画制作|联合出品|出品人|制片人|感冒灵|扫码|官方账号|粉丝群|"
    r"建议观影年龄|未成年|切勿模仿|虚构创作|赞助|独播)"
)

SCAN_PROMPT = (
    "You are scanning a 3x3 numbered contact sheet (cells 1..9) of video frames from a video episode. "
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
    "Transcribe the exact source-language text of the story card (excluding bottom dialogue subtitles), "
    "classify its card_class, lettering_style (standard_horizontal, vertical, or brush_lettering), "
    "and screen region, and report whether both frames agree."
)

SCAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cell": {"type": "integer", "minimum": 1, "maximum": 9},
                    "text": {"type": "string"},
                    "card_class": {
                        "type": "string",
                        "enum": ["character_name", "place", "time_jump", "title", "in_world_sign"],
                    },
                    "lettering_style": {
                        "type": "string",
                        "enum": ["standard_horizontal", "vertical", "brush_lettering"],
                    },
                },
                "required": ["cell", "text", "card_class", "lettering_style"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["hits"],
    "additionalProperties": False,
}

VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_story_card": {"type": "boolean"},
        "agrees_across_frames": {"type": "boolean"},
        "text": {"type": "string"},
        "card_class": {
            "type": "string",
            "enum": ["character_name", "place", "time_jump", "title", "in_world_sign", "not_a_card"],
        },
        "lettering_style": {
            "type": "string",
            "enum": ["standard_horizontal", "vertical", "brush_lettering", "none"],
        },
        "region": {
            "type": "string",
            "enum": ["top", "left", "right", "center", "bottom", "none"],
        },
    },
    "required": ["is_story_card", "agrees_across_frames", "text", "card_class", "lettering_style", "region"],
    "additionalProperties": False,
}


def _norm_text(text: str) -> str:
    return "".join(ch for ch in text if "\u3400" <= ch <= "\u9fff" or ch.isalnum()).casefold()


def is_credit_or_ad_card(text: str) -> bool:
    """True when card text is staff credits, advertisements, or age disclaimers."""
    return bool(text and _CREDIT_OR_AD_RE.search(text))


def _similar_card_text(a: str, b: str) -> bool:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return False
    return na == nb or (min(len(na), len(nb)) >= 2 and (na in nb or nb in na))


def merge_card_observations(cards: Sequence[dict[str, Any]], *, max_gap_s: float = 6.0) -> list[dict[str, Any]]:
    """Merge repeated detections of the same card across adjacent shots into one sign."""
    ordered = sorted(cards, key=lambda c: (float(c["start"]), float(c["end"])))
    merged: list[dict[str, Any]] = []
    for card in ordered:
        if merged and float(card["start"]) <= float(merged[-1]["end"]) + max_gap_s and _similar_card_text(
            str(card.get("text") or ""), str(merged[-1].get("text") or "")
        ):
            prev = merged[-1]
            prev["end"] = round(max(float(prev["end"]), float(card["end"])), 3)
            if len(str(card.get("text") or "")) > len(str(prev.get("text") or "")):
                prev["text"] = card["text"]
            prev_frames = list(prev.get("frames") or [])
            for f in card.get("frames") or []:
                if f not in prev_frames:
                    prev_frames.append(f)
            prev["frames"] = prev_frames
        else:
            merged.append({**card, "frames": list(card.get("frames") or [])})
    return merged


def _sign_class(card_class: str) -> str:
    if card_class in ("time_jump", "place", "title"):
        return card_class
    return "name_caption"


def _default_position(region: str, lettering_style: str) -> dict[str, Any] | None:
    """Place vertical/side cards neatly at top-center (away from dialogue & side art)."""
    if region in ("left", "right") or lettering_style == "vertical":
        return {"alignment": 8}
    if region == "top":
        return {"alignment": 8}
    return None


def to_sign_record(
    cards: Sequence[dict[str, Any]],
    *,
    existing_signs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert confirmed picture cards into the canonical ``source_track.signs`` schema.

    Uncertain cards, credits/ads, and cards already supplied by an admitted
    source track are never added to ``signs``.
    """
    existing = list(existing_signs or ())
    confirmed: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    filtered: list[dict[str, Any]] = []

    for card in cards:
        text = str(card.get("text") or "").strip()
        if not text or not card.get("is_story_card") or not card.get("agrees_across_frames"):
            uncertain.append({**card, "reason": "uncertain_reading"})
            continue
        if is_credit_or_ad_card(text):
            filtered.append({**card, "reason": "credit_or_advertisement"})
            continue
        confirmed.append(card)

    merged = merge_card_observations(confirmed)
    sign_entries: list[dict[str, Any]] = []
    deduped = 0
    for idx, card in enumerate(merged, 1):
        s, e = round(float(card["start"]), 3), round(float(card["end"]), 3)
        text = str(card["text"]).strip()
        # Never add a card twice when an admitted source track already supplies it.
        if any(
            s <= float(ex.get("end", -1e9)) + 2.5
            and e >= float(ex.get("start", 1e9)) - 2.5
            and _similar_card_text(text, str(ex.get("text") or ""))
            for ex in existing
        ):
            deduped += 1
            continue
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()] or [text]
        pos = _default_position(str(card.get("region") or "none"), str(card.get("lettering_style") or "none"))
        entry: dict[str, Any] = {
            "cue_id": f"pcard-{idx:04d}",
            "start": s,
            "end": max(s + 0.5, e),
            "class": _sign_class(str(card.get("card_class") or "name_caption")),
            "card_class": str(card.get("card_class") or "name_caption"),
            "lettering_style": str(card.get("lettering_style") or "standard_horizontal"),
            "region": str(card.get("region") or "none"),
            "origin": "picture_card",
            "frames": list(card.get("frames") or []),
            "text": " ".join(lines),
            "lines": lines,
            "signals": {"characters": len(text)},
        }
        if pos is not None:
            entry["position"] = pos
        sign_entries.append(entry)

    return {
        "schema": SCHEMA,
        "origin": "picture_card",
        "signs": sign_entries,
        "uncertain_cards": uncertain,
        "filtered_cards": filtered,
        "deduplicated_against_source_track": deduped,
        "supplementary_card_disposition": copy.deepcopy(SUPPLEMENTARY_CARD_DISPOSITION),
    }


def evaluate_supplementary_card_feasibility(
    reader_captions: Sequence[dict[str, Any]] | None = (),
    *,
    sung_passages: Sequence[Sequence[float]] | None = (),
    picture_cards_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure non-dialogue visual-card confounders and return the V3 admission disposition."""
    passages = sung_passages or ()
    others = [c for c in (reader_captions or ()) if isinstance(c, dict) and c.get("segment_kind") == "other"]
    in_sung = 0
    short_noise = 0
    script_mismatch = 0
    for c in others:
        s, e = float(c.get("start_s") or 0.0), float(c.get("end_s") or 0.0)
        if any(min(e, float(pe)) > max(s, float(ps)) for ps, pe in passages):
            in_sung += 1
        if 0.0 < e - s <= 0.6:
            short_noise += 1
        if "script_mismatch" in (c.get("classification_reasons") or ()):
            script_mismatch += 1
    pc = picture_cards_record or {}
    return {
        **copy.deepcopy(SUPPLEMENTARY_CARD_DISPOSITION),
        "measurements": {
            "reader_other_count": len(others),
            "reader_other_in_sung_passages": in_sung,
            "reader_other_short_noise": short_noise,
            "reader_other_script_mismatch": script_mismatch,
            "confirmed_story_cards": len(pc.get("signs") or ()),
            "uncertain_story_cards": len(pc.get("uncertain_cards") or ()),
            "filtered_story_cards": len(pc.get("filtered_cards") or ()),
        },
    }


def card_name_terms(record: dict[str, Any]) -> list[str]:
    """Confirmed character/place names from picture cards for dialogue spelling support."""
    terms: list[str] = []
    for sign in record.get("signs") or ():
        if sign.get("card_class") not in ("character_name", "place"):
            continue
        for ln in sign.get("lines") or [sign.get("text", "")]:
            clean = re.sub(r"[^\u3400-\u9fff]", "", str(ln))
            if 2 <= len(clean) <= 6 and clean not in terms:
                terms.append(clean)
    return terms


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _has_video_stream(media_path: Path) -> bool:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(media_path)],
            capture_output=True, text=True, timeout=15, check=False,
        )
        return proc.returncode == 0 and "video" in (proc.stdout or "").lower()
    except (OSError, subprocess.SubprocessError):
        return False


def _sample_frames(media: Path, out_dir: Path, *, step_s: int = DEFAULT_STEP_S, width: int = 640) -> list[tuple[float, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("f_*.jpg"))
    if not existing:
        # An interrupted decode must not pass for the whole recording.
        partial = out_dir.with_name(out_dir.name + ".partial")
        for decoder in DECODERS:
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir()
            done = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", *decoder, "-i", str(media),
                 "-map", "0:V:0", "-vf", f"fps=1/{max(1, int(step_s))},scale={width}:-2",
                 "-q:v", "5", "-y", str(partial / "f_%05d.jpg")],
                check=not decoder, capture_output=True,
            )
            if done.returncode == 0:
                break
        out_dir.rmdir()
        partial.rename(out_dir)
        existing = sorted(out_dir.glob("f_*.jpg"))
    return [(float(idx) * step_s + 0.5 * step_s, p) for idx, p in enumerate(existing)]


def _contact_sheet(batch: Sequence[tuple[float, Path]]) -> bytes:
    cw, ch = 320, 180
    sheet = np.zeros((ch * 3, cw * 3, 3), dtype=np.uint8)
    for idx, (_, fp) in enumerate(batch[:9]):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        resized = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        r, c = divmod(idx, 3)
        cv2.rectangle(resized, (0, 0), (54, 24), (0, 0, 0), -1)
        cv2.putText(resized, f"{idx + 1}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = resized
    ok, enc = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise ValueError("Could not encode picture-card contact sheet")
    return enc.tobytes()


def scan_picture_cards(
    media_path: str | Path,
    *,
    client: Any,
    output_dir: str | Path,
    resume: bool = True,
    step_s: int = DEFAULT_STEP_S,
    max_sheets: int = DEFAULT_MAX_SHEETS,
    max_verify: int = DEFAULT_MAX_VERIFY,
    existing_signs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Scan a video for story cards (Method B) and return a canonical sign record."""
    media = Path(media_path)
    out = Path(output_dir)
    if not media.is_file() or not _has_video_stream(media) or client is None:
        return to_sign_record([], existing_signs=existing_signs)

    ckpt = out / CHECKPOINT_NAME
    work_dir = out / "picture-cards-work"
    t0 = time.monotonic()
    frames = _sample_frames(media, work_dir / "frames", step_s=step_s)
    client = reasoning_uses.for_use(client, "picture_cards")
    scan_controls = reasoning_uses.controls_for(client, "picture_cards", answer_tokens=512)
    verify_controls = reasoning_uses.controls_for(client, "picture_cards", answer_tokens=256)
    model_fp = str(getattr(client, "execution_fingerprint", "") or "")
    binding = hashlib.sha256(
        json.dumps({"schema": SCHEMA, "media": media.name, "step_s": step_s,
                    "frames": len(frames), "model_fp": model_fp,
                    "controls": [asdict(scan_controls), asdict(verify_controls)]}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    state: dict[str, Any] = {"schema": SCHEMA, "binding": binding, "sheets": {}, "verifications": {}}
    if resume and ckpt.is_file():
        try:
            loaded = json.loads(ckpt.read_text(encoding="utf-8"))
            if loaded.get("schema") == SCHEMA and loaded.get("binding") == binding:
                state = loaded
        except (OSError, ValueError, TypeError):
            pass

    bind_journal = getattr(client, "bind_native_attempt_journal", None)
    if callable(bind_journal) and getattr(client, "_scope", None) is None and getattr(client, "attempt_journal", None) is None:
        bind_journal(ckpt)
    complete_fn = getattr(client, "complete_without_recovery", None) or client.complete

    raw_hits: list[dict[str, Any]] = []
    sheet_batches = [frames[i:i + 9] for i in range(0, len(frames), 9)][:max_sheets]
    for s_idx, batch in enumerate(sheet_batches):
        s_key = str(s_idx)
        prior_sheet = state["sheets"].get(s_key)
        if isinstance(prior_sheet, dict) and prior_sheet.get("status") == "received":
            hits = prior_sheet.get("hits") or []
        else:
            jpg = _contact_sheet(batch)
            try:
                resp = complete_fn(
                    messages=[
                        {"role": "system", "content": SCAN_PROMPT},
                        {"role": "user", "content": [
                            image_content_block(jpg, media_type="image/jpeg"),
                            {"type": "text", "text": f"Inspect cells 1..{len(batch)} and return any story card hits."},
                        ]},
                    ],
                    max_tokens=scan_controls.max_tokens,
                    temperature=0.0,
                    **scan_controls.wire(include_retry=False),
                    response_format={"type": "json_schema", "schema": SCAN_SCHEMA},
                )
                hits = json.loads(resp["choices"][0]["message"]["content"]).get("hits") or []
                state["sheets"][s_key] = {"status": "received", "hits": hits}
            except RequestNotSent:
                raise
            except Exception as exc:
                state["sheets"][s_key] = {"status": "failed", "error": type(exc).__name__}
                hits = []
            _atomic_write(ckpt, state)
        for hit in hits:
            cell = int(hit["cell"]) - 1
            if 0 <= cell < len(batch):
                raw_hits.append({"t": batch[cell][0], **hit})

    # Merge consecutive scan hits into candidate intervals
    raw_hits.sort(key=lambda h: h["t"])
    cands: list[dict[str, Any]] = []
    for h in raw_hits:
        if cands and h["t"] <= cands[-1]["end"] + step_s + 1.0 and (
            _similar_card_text(h["text"], cands[-1]["scan_text"]) or h["card_class"] == cands[-1]["card_class"]
        ):
            cands[-1]["end"] = h["t"] + 0.5 * step_s
        else:
            cands.append({
                "start": max(0.0, h["t"] - 0.5 * step_s),
                "end": h["t"] + 1.0 * step_s,
                "scan_text": h["text"],
                "card_class": h["card_class"],
            })

    verified_cards: list[dict[str, Any]] = []
    ver_dir = work_dir / "verify"
    ver_dir.mkdir(parents=True, exist_ok=True)
    unread = {}
    for c_idx, cand in enumerate(cands[:max_verify]):
        if (state["verifications"].get(str(c_idx)) or {}).get("status") != "received":
            s, e = float(cand["start"]), float(cand["end"])
            dur = max(0.8, e - s)
            unread[c_idx] = [round(s + 0.25 * dur, 2), round(s + 0.75 * dur, 2)]
    stills = iter(still_jpegs(media, [(ts, ver_dir / f"v_{c_idx:03d}_{k}.jpg")
                                      for c_idx, times in unread.items() for k, ts in enumerate(times)]))
    for c_idx, cand in enumerate(cands[:max_verify]):
        v_key = str(c_idx)
        if c_idx not in unread:
            verified_cards.append(state["verifications"][v_key]["card"])
            continue
        s, e = float(cand["start"]), float(cand["end"])
        times = unread[c_idx]
        imgs = [img for img in (next(stills) for _ in times) if img]
        if len(imgs) < 2:
            continue
        try:
            resp = complete_fn(
                messages=[
                    {"role": "system", "content": VERIFY_PROMPT},
                    {"role": "user", "content": [
                        image_content_block(imgs[0], media_type="image/jpeg"),
                        image_content_block(imgs[1], media_type="image/jpeg"),
                        {"type": "text", "text": "Verify whether both frames show the same story card and transcribe its exact text."},
                    ]},
                ],
                max_tokens=verify_controls.max_tokens,
                temperature=0.0,
                **verify_controls.wire(include_retry=False),
                response_format={"type": "json_schema", "schema": VERIFY_SCHEMA},
            )
            parsed = json.loads(resp["choices"][0]["message"]["content"])
            card = {"start": s, "end": e, "frames": times, **parsed}
            state["verifications"][v_key] = {"status": "received", "card": card}
            verified_cards.append(card)
        except RequestNotSent:
            raise
        except Exception as exc:
            state["verifications"][v_key] = {"status": "failed", "error": type(exc).__name__}
        _atomic_write(ckpt, state)

    record = to_sign_record(verified_cards, existing_signs=existing_signs)
    record["wall_s"] = round(time.monotonic() - t0, 2)
    record["sheets_scanned"] = len(sheet_batches)
    record["candidates_verified"] = min(len(cands), max_verify)
    _atomic_write(out / RECORD_NAME, record)
    return record
