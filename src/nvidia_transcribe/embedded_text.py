"""Bounded embedded editorial text observations, never a speech contract.

Initial admission class: Matroska ASS/SubRip packets. No decoding/rendering,
network, OCR, ASR, language guessing, automatic selection or source promotion.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import time

SCHEMA = "nemovox-embedded-text-observation/v1"
NORMALIZATION_POLICY = "embedded-literal-projection/v2"
MAX_PACKETS = 20000
MAX_PACKET = 16384
MAX_RAW = 4 * 1024 * 1024
MAX_DUMP = 32 * 1024 * 1024
MAX_METADATA = 1024 * 1024
LANGUAGES = {"zh": {"zh", "chi", "zho", "cmn"},
             "ja": {"ja", "jpn"}, "fr": {"fr", "fra", "fre"}}
ROLE_HINT = re.compile(r"\b(?:forced|signs?|songs?|lyrics?|karaoke|sdh|commentary|dubtitles?)\b", re.I)


class EmbeddedTextError(ValueError):
    """Explicit unavailability or invalid observation; no fallback implied."""


def require(condition, reason):
    if not condition:
        raise EmbeddedTextError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _language(tag):
    if not isinstance(tag, str):
        return None
    prefix = tag.strip().lower().replace("_", "-").split("-", 1)[0]
    return next((lang for lang, tags in LANGUAGES.items() if prefix in tags), None)


def _probe(path, args, *, limit, timeout):
    command = ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
               "-format_whitelist", "matroska,webm", *args, "-of", "json", str(path)]
    # Never collect arbitrary-size subprocess output or echo private stderr.
    try:
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as p:
            deadline = time.monotonic() + timeout
            buf = bytearray()
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(p.stdout, selectors.EVENT_READ)
                    while True:
                        left = deadline - time.monotonic()
                        require(left > 0 and selector.select(left), "probe_timeout")
                        chunk = os.read(p.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        require(len(buf) + len(chunk) <= limit, "probe_output_limit")
                        buf.extend(chunk)
                require(p.wait(timeout=max(0, deadline-time.monotonic())) == 0,
                        "probe_failed")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        doc = json.loads(buf)
    except (OSError, subprocess.SubprocessError, UnicodeError, json.JSONDecodeError) as exc:
        raise EmbeddedTextError("probe_unavailable_or_invalid") from exc
    require(isinstance(doc, dict), "invalid_probe_document")
    return doc


def _dump_bytes(value, size, limit):
    """Decode ffprobe's fixed-width hex column, never its ASCII display."""
    require(type(size) is int and 0 <= size <= limit and isinstance(value, str),
            "invalid_packet_size")
    out = bytearray()
    for line in value.strip("\n").splitlines():
        if not line:
            continue
        require(len(line) >= 51 and re.fullmatch(r"[0-9a-fA-F]{8}: ", line[:10])
                and line[49:51] == "  " and int(line[:8], 16) == len(out),
                "invalid_hex_offset")
        column = line[10:49].strip()
        require(re.fullmatch(r"[0-9a-fA-F]{2,4}(?: [0-9a-fA-F]{2,4})*", column)
                and all(len(g) in (2, 4) for g in column.split()), "invalid_hex_data")
        out.extend(bytes.fromhex(column))
        require(len(out) <= size, "packet_size_mismatch")
    require(len(out) == size, "packet_size_mismatch")
    return bytes(out)


def _integer(value):
    require(type(value) is int or (isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,20}", value)),
            "invalid_integer")
    return int(value)


def _utf8(raw):
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise EmbeddedTextError("invalid_utf8") from exc


def _normalized(text, codec):
    if any(ord(c) < 32 and c not in "\t\r\n" for c in text):
        return None, "unsupported_control"
    if codec == "ass":
        # Remove only complete blocks containing known static style tokens.
        # Primary color (including its 1c alias/reset) changes presentation,
        # not packet text. Never strip arbitrary overrides or partial blocks.
        # Drawings, karaoke, transforms and positioning remain raw observations.
        text = re.sub(r"\{(?:\\[ibus][01]|\\(?:1?c)(?:&[Hh][0-9A-Fa-f]{1,6}&)?)+\}", "", text)
        if "{" in text or "}" in text:
            return None, "unsupported_markup"
        text = text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
        if "\\" in text:
            return None, "unsupported_escape"
    else:
        text = re.sub(r"</?[ibus]>", "", text, flags=re.I)
        if "<" in text or ">" in text:
            return None, "unsupported_markup"
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return (text, "literal_projection") if text else (None, "empty_projection")


def _cue(packet, codec, stream, ordinal, media_sha, time_base):
    require(packet.get("stream_index") == stream, "wrong_packet_stream")
    pts, duration = _integer(packet.get("pts")), _integer(packet.get("duration"))
    require(duration > 0, "invalid_packet_duration")
    raw = _dump_bytes(packet.get("data"), _integer(packet.get("size")), MAX_PACKET)
    return cue_from_raw(raw, codec, stream, ordinal, media_sha, time_base, pts, duration)


def cue_from_raw(raw, codec, stream, ordinal, media_sha, time_base, pts, duration):
    """Reconstruct the exact observation from retained packet bytes and ticks."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_PACKET and codec in ("ass", "subrip")
            and type(pts) is int and type(duration) is int and duration > 0,
            "invalid_retained_packet")
    record = _utf8(raw)
    fields = None
    text = record
    if codec == "ass":
        parts = record.split(",", 8)
        require(len(parts) == 9 and all(re.fullmatch(r"[0-9]+", parts[i]) for i in (0, 1, 4, 5, 6)),
                "invalid_ass_packet")
        fields = dict(zip(("read_order", "layer", "style", "name", "margin_l", "margin_r", "margin_v", "effect"), parts[:8]))
        text = parts[8]
    normalized, status = _normalized(text, codec)
    role_hints = []
    if fields and (fields["effect"] or ROLE_HINT.search(fields["style"])):
        role_hints.append("ass_style_or_effect_requires_review")
    if "♪" in text or re.search(r"(?m)^\s*\[[^\n]+\]\s*$", text):
        role_hints.append("non_dialogue_or_sdh_possible")
    key = sha(f"{media_sha}:{stream}:{ordinal}:{pts}:{duration}:{sha(raw)}".encode())
    return {"id": "subtitle-" + key, "ordinal": ordinal, "pts": pts,
            "duration_ticks": duration, "start_s": float(pts*time_base),
            "end_s": float((pts+duration)*time_base), "packet_sha256": sha(raw),
            "packet_bytes": len(raw), "raw_packet_utf8": record,
            "raw_text": text, "ass_fields": fields, "normalized_text": normalized,
            "normalization_status": status, "role_hints": role_hints,
            "dialogue_role": "unknown", "speaker_id": None}


def observe(media_path, *, expected_media_sha256, audio_stream_index,
            subtitle_stream_index, source_language):
    """Read one explicitly selected global subtitle stream; return private data.

    Audio index is the existing 0:a:N ordinal. Subtitle index is global.
    Container PTS is not a measured audio-event boundary or calibrated offset.
    """
    require(source_language in LANGUAGES, "unsupported_source_language")
    require(type(audio_stream_index) is int and audio_stream_index >= 0 and
            type(subtitle_stream_index) is int and subtitle_stream_index >= 0, "invalid_stream_index")
    require(isinstance(expected_media_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", expected_media_sha256),
            "expected_media_identity_required")
    path = Path(media_path).resolve(strict=True)
    require(path.is_file(), "media_unavailable")
    before = _identity(path)
    with path.open("rb") as handle:
        media_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    require(media_sha == expected_media_sha256 and _identity(path) == before, "media_identity_mismatch")
    metadata = _probe(path, ["-show_entries", "stream=index,codec_type,codec_name,time_base,start_pts,duration_ts:stream_tags=language,title:stream_disposition:format=format_name,start_time,duration"],
                      limit=MAX_METADATA, timeout=30)
    streams = metadata.get("streams")
    require(isinstance(streams, list) and all(isinstance(s, dict) and type(s.get("index")) is int for s in streams)
            and len({s["index"] for s in streams}) == len(streams), "invalid_stream_metadata")
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    require(audio_stream_index < len(audio), "audio_stream_missing")
    selected_audio = audio[audio_stream_index]
    selected = next((s for s in streams if s["index"] == subtitle_stream_index), None)
    require(selected is not None and selected.get("codec_type") == "subtitle", "subtitle_stream_missing")
    codec = selected.get("codec_name")
    require(codec in ("ass", "subrip"), "unsupported_subtitle_codec")
    tags = selected.get("tags") or {}
    require(_language(tags.get("language")) == source_language, "subtitle_language_mismatch_or_unknown")
    audio_tag = (selected_audio.get("tags") or {}).get("language")
    audio_language = _language(audio_tag)
    require(audio_language == source_language or audio_tag in (None, "", "und", "unknown"), "audio_language_mismatch_or_unsupported")
    try:
        time_base = Fraction(selected["time_base"])
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise EmbeddedTextError("invalid_time_base") from exc
    require(0 < time_base <= 1, "invalid_time_base")
    selector = str(subtitle_stream_index)
    header_doc = _probe(path, ["-select_streams", selector, "-show_data", "-show_entries", "stream=index,codec_name,extradata_size,extradata"], limit=MAX_METADATA, timeout=30)
    headers = header_doc.get("streams")
    require(isinstance(headers, list) and len(headers) == 1 and headers[0].get("index") == subtitle_stream_index and headers[0].get("codec_name") == codec, "header_stream_mismatch")
    header = headers[0]
    extra = _dump_bytes(header.get("extradata", ""), _integer(header.get("extradata_size", 0)), MAX_METADATA//4)
    require(codec != "ass" or bool(extra), "ass_header_missing")
    packets_doc = _probe(path, ["-select_streams", selector, "-show_packets", "-show_data", "-show_entries", "packet=stream_index,pts,duration,size,data"], limit=MAX_DUMP, timeout=180)
    packets = packets_doc.get("packets")
    require(isinstance(packets, list) and 0 < len(packets) <= MAX_PACKETS, "invalid_packet_population")
    cues = [_cue(packet, codec, subtitle_stream_index, i, media_sha, time_base) for i, packet in enumerate(packets)]
    require(sum(c["packet_bytes"] for c in cues) <= MAX_RAW, "aggregate_packet_limit")
    require(_identity(path) == before, "media_changed_during_observation")
    with path.open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == media_sha and _identity(path) == before,
                "media_changed_during_observation")
    return {"schema": SCHEMA, "normalization_policy": NORMALIZATION_POLICY,
            "media_sha256": media_sha, "source_language": source_language,
            "source_kind": "embedded_editorial_text", "admission": "observation_only",
            "selected_audio_ordinal": audio_stream_index, "selected_audio": selected_audio,
            "selected_subtitle_global_index": subtitle_stream_index, "subtitle_stream": selected,
            "container": metadata.get("format"), "codec_private_sha256": sha(extra),
            "codec_private_utf8": _utf8(extra), "audio_language_status": "metadata_match" if audio_language else "unknown",
            "authority": {"lexical": "written_observation_only", "temporal": "container_packet_pts_unaligned",
                          "speaker": "unknown", "coverage": "unknown", "edition": "unverified"},
            "track_role": "unknown", "cues": cues}
