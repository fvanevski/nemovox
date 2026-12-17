"""Explicit embedded editorial source admission and ownership.

No speech authority is derived from subtitle metadata, textual agreement or
interval overlap. All source routes use the ordinary downstream pipeline.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from nvidia_transcribe import embedded_text as text

SCHEMA = "nemovox-embedded-source-route/v1"
ROUTES = ("audio", "subtitle")
SOURCE_KIND = "embedded_editorial_text"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(value, reason):
    text.require(value, reason)


def validate_settings(route, stream, language, *, media, retained=False, rerender=False,
                      review="off", translator="specialist", quality="auto", advanced=False):
    require(route in ROUTES, "unsupported_source_route")
    if route == "audio":
        require(stream is None, "subtitle_stream_requires_explicit_route")
        return
    require(not rerender and media is not None, "embedded_route_requires_original_media")
    require(type(stream) is int and stream >= 0 and language in text.LANGUAGES,
            "embedded_route_requires_explicit_stream_and_language")
    require(not advanced, "embedded_route_advanced_semantics_not_admitted")
    require(translator == "specialist", "embedded_route_requires_specialist")
    require(not retained and quality != "on", "editorial_route_cannot_import_or_assess_audio")
    require(review == "off", "editorial_route_requires_review_off")


def write_private(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _duration(observation):
    try:
        duration = float(observation["container"]["duration"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise text.EmbeddedTextError("unknown_container_duration") from exc
    require(math.isfinite(duration) and duration > 0, "unknown_container_duration")
    return duration


def _usable(cue):
    return (cue["normalization_status"] == "literal_projection" and
            isinstance(cue["normalized_text"], str) and bool(cue["normalized_text"].strip()) and
            not cue["role_hints"])


def validate_observation(observation):
    """Recompute every packet projection and reject altered observation authority."""
    try:
        doc = observation
        require(doc["schema"] == text.SCHEMA and doc["normalization_policy"] == text.NORMALIZATION_POLICY
                and doc["admission"] == "observation_only" and doc["source_kind"] == SOURCE_KIND
                and doc["track_role"] == "unknown" and doc["authority"] == {
                    "lexical": "written_observation_only", "temporal": "container_packet_pts_unaligned",
                    "speaker": "unknown", "coverage": "unknown", "edition": "unverified"},
                "embedded_observation_authority")
        media = doc["media_sha256"]
        require(isinstance(media, str) and re.fullmatch(r"[0-9a-f]{64}", media),
                "embedded_media_identity")
        stream, audio = doc["subtitle_stream"], doc["selected_audio"]
        language = doc["source_language"]
        index = doc["selected_subtitle_global_index"]
        codec = stream["codec_name"]
        require(language in text.LANGUAGES and type(index) is int and index >= 0
                and type(doc["selected_audio_ordinal"]) is int and doc["selected_audio_ordinal"] >= 0
                and stream["index"] == index and stream["codec_type"] == "subtitle"
                and codec in ("ass", "subrip") and audio["codec_type"] == "audio"
                and type(audio["index"]) is int and audio["index"] >= 0 and audio["index"] != index
                and text._language(stream.get("tags", {}).get("language")) == language
                and text._language(audio.get("tags", {}).get("language")) == language
                and doc["audio_language_status"] == "metadata_match", "embedded_stream_identity_or_language")
        require(doc["container"]["format_name"] == "matroska,webm", "embedded_container_identity")
        # Initial operating class is zero-origin, not calibrated speech sync.
        require(Fraction(doc["container"]["start_time"]) == 0 and
                all(text._integer(s["start_pts"]) == 0 and Fraction(s["time_base"]) > 0
                    for s in (stream, audio)), "embedded_nonzero_or_unknown_origin")
        duration = _duration(doc)
        tb = Fraction(stream["time_base"])
        require(0 < tb <= 1, "invalid_time_base")
        flags = stream.get("disposition", {})
        require(isinstance(flags, dict) and
                all(type(v) is int and v in (0, 1) for v in flags.values()) and
                not any(v for k, v in flags.items() if k not in ("default", "original")),
                "embedded_track_role_not_admitted")
        title = stream.get("tags", {}).get("title", "")
        require(isinstance(title, str) and not text.ROLE_HINT.search(title), "embedded_track_role_not_admitted")
        extra = doc["codec_private_utf8"].encode("utf-8")
        require(len(extra) <= text.MAX_METADATA // 4 and text.sha(extra) == doc["codec_private_sha256"]
                and (codec != "ass" or bool(extra)), "embedded_header_identity")
        cues = doc["cues"]
        require(isinstance(cues, list) and 0 < len(cues) <= text.MAX_PACKETS, "embedded_packet_population")
        total = 0
        for i, cue in enumerate(cues):
            raw = cue["raw_packet_utf8"].encode("utf-8")
            total += len(raw)
            require(total <= text.MAX_RAW, "aggregate_packet_limit")
            expected = text.cue_from_raw(raw, codec, index, i, media, tb,
                                         cue["pts"], cue["duration_ticks"])
            require(cue == expected and 0 <= cue["start_s"] < cue["end_s"] <= duration,
                    "embedded_packet_projection_mismatch")
        return duration
    except (KeyError, AttributeError, TypeError, OverflowError, ZeroDivisionError, UnicodeError) as exc:
        raise text.EmbeddedTextError("invalid_embedded_observation") from exc


def _admissible_track(observation, route):
    duration = validate_observation(observation)
    cues = observation["cues"]
    require(route == "subtitle", "invalid_embedded_route")
    # Keep all literal cue owners; the shared delivery scheduler must account
    # for each, including overlapping source intervals.
    require(all(_usable(c) for c in cues), "editorial_track_has_unadmitted_cues")
    require(all(not c["ass_fields"] or c["ass_fields"]["layer"] == "0" for c in cues),
            "editorial_multilayer_track_not_admitted")
    return duration


def acquire(media_path, *, route, stream, audio, language):
    """Authenticate actual media and bind a current policy projection."""
    require(route == "subtitle", "invalid_embedded_route")
    from nvidia_transcribe.media import _bounded_file_fingerprint, compute_file_sha256
    path = Path(media_path).resolve(strict=True)
    before = text._identity(path)
    media_sha = compute_file_sha256(path)
    observation = text.observe(path, expected_media_sha256=media_sha, audio_stream_index=audio,
                               subtitle_stream_index=stream, source_language=language)
    duration = _admissible_track(observation, route)
    fingerprint = _bounded_file_fingerprint(path)
    require(text._identity(path) == before, "media_changed_during_route_admission")
    source = {"path": str(path), "duration_s": duration,
              "format_name": observation["container"]["format_name"], "size_bytes": before[2],
              "selected_audio_stream": audio, "audio_codec": observation["selected_audio"]["codec_name"],
              "content_sha256": media_sha, "fingerprint_sha256": fingerprint}
    body = {"schema": SCHEMA, "route": route, "observation": observation,
            "media_fingerprint_sha256": fingerprint, "media_size_bytes": before[2]}
    return {"record": body, "sha256": digest(body)}, source


def validate_record(receipt):
    require(isinstance(receipt, dict) and set(receipt) == {"record", "sha256"},
            "embedded_route_receipt_shape")
    body = receipt["record"]
    require(isinstance(body, dict) and set(body) == {"schema", "route", "observation",
                "media_fingerprint_sha256", "media_size_bytes"} and body["schema"] == SCHEMA
            and body["route"] == "subtitle" and receipt["sha256"] == digest(body)
            and isinstance(body["media_fingerprint_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", body["media_fingerprint_sha256"])
            and type(body["media_size_bytes"]) is int and body["media_size_bytes"] > 0,
            "embedded_route_receipt_identity")
    _admissible_track(body["observation"], body["route"])
    return body


def summary(receipt):
    body = receipt["record"]
    obs = body["observation"]
    return {"route": body["route"], "receipt_sha256": receipt["sha256"],
            "stream_index": obs["selected_subtitle_global_index"],
            "audio_stream_ordinal": obs["selected_audio_ordinal"],
            "normalization_policy": obs["normalization_policy"], "cue_count": len(obs["cues"]),
            "usable_cues": sum(_usable(c) for c in obs["cues"]),
            "speaker_authority": "unknown_for_editorial_observation",
            "speech_coverage": "unknown", "speech_sync": "unmeasured",
            "edition": "unverified", "asr_acquisition": "skipped_editorial_route"}


def reserve_output(root, receipt):
    """Prevent cross-route continuation before any inference or output mutation.

    Existing audio-only roots are not repurposed. Same exact observation may
    continue in its owned output directory; the native journals remain binding.
    """
    root = Path(root)
    marker = root / "embedded-source-route.json"
    if receipt is None:
        require(not os.path.lexists(marker) and not os.path.lexists(root / "embedded-source.observation.json"),
                "embedded_route_output_requires_same_route")
        return
    identity = {"schema": SCHEMA, "route": receipt["record"]["route"],
                "receipt_sha256": receipt["sha256"]}
    if os.path.lexists(marker):
        require(marker.is_file() and not marker.is_symlink() and
                json.loads(marker.read_text(encoding="utf-8")) == identity,
                "embedded_route_output_identity_mismatch")
        return
    require(not root.exists() or not any(root.iterdir()), "embedded_route_requires_new_output_directory")
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(identity, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())


def _rows(receipt):
    obs = receipt["record"]["observation"]
    rows = []
    for cue in sorted(obs["cues"], key=lambda c: (c["pts"], c["ordinal"])):
        uid = "editorial-" + digest([receipt["sha256"], cue["id"]])
        rows.append({"id": uid, "source_text": cue["normalized_text"],
                     "source_language": obs["source_language"], "speaker_id": None,
                     "source_start": cue["start_s"], "source_end": cue["end_s"],
                     "source_unit_ids": [cue["id"]], "recognized_turn_ids": [],
                     "occurrence_span_ids": [], "source_words": [], "source_characters": [],
                     "alignment_status": "editorial_cue",
                     "timestamp_provenance": {"backend": SOURCE_KIND,
                         "timing_source": "container_subtitle_pts", "timing_status": "editorial_cue",
                         "speaker_scope": "unknown", "packet_sha256": cue["packet_sha256"],
                         "receipt_sha256": receipt["sha256"], "pts": cue["pts"],
                         "duration_ticks": cue["duration_ticks"], "time_base": obs["subtitle_stream"]["time_base"]}})
    return rows


def build_editorial(receipt, source):
    body = validate_record(receipt)
    require(body["route"] == "subtitle", "not_editorial_primary_route")
    contract = {"schema_version": "nemovox-recording-contract/v1", "source_kind": SOURCE_KIND,
                "source": deepcopy(source), "source_language": body["observation"]["source_language"],
                "language_provenance": "explicit_embedded_editorial_track",
                "model_provenance": {"adapter": SOURCE_KIND, "asr_acquired": False},
                "speakers": [], "utterances": _rows(receipt), "events": [],
                "processing": {"source": SOURCE_KIND}, "processing_warnings": [
                    "Selected editorial text; speech completeness, edition and speaker identity unverified."],
                "source_quality": {"status": "not_applicable_editorial", "applied_corrections": 0},
                "embedded_source": deepcopy(receipt)}
    validate_contract(contract)
    return contract


def validate_contract(contract):
    """Shared source boundary for generation, retained import and rendering."""
    receipt = contract.get("embedded_source")
    rows = contract.get("utterances", [])
    if receipt is None:
        require(contract.get("source_kind") != SOURCE_KIND and
                (contract.get("translation_review") or {}).get("embedded_source_review") is None and
                not any((r.get("timestamp_provenance") or {}).get("backend") == SOURCE_KIND for r in rows),
                "embedded_source_receipt_missing")
        return
    body = validate_record(receipt)
    obs, source = body["observation"], contract["source"]
    require(source.get("content_sha256") == obs["media_sha256"] and
            source.get("fingerprint_sha256") == body["media_fingerprint_sha256"] and
            source.get("size_bytes") == body["media_size_bytes"] and
            source.get("selected_audio_stream") == obs["selected_audio_ordinal"] and
            contract.get("source_language") == obs["source_language"], "embedded_source_media_binding")
    review = contract.get("translation_review")
    if review is not None:
        require(review.get("profile") == "off" and review.get("status") == "disabled"
                and review.get("reviewed") == 0 and review.get("changed") == 0
                and review.get("embedded_source_review") is None, "editorial_review_not_admitted")
    require(contract.get("source_kind") == SOURCE_KIND and contract.get("native_dialogue") is None
            and contract.get("source_interpretation") is None and contract.get("speakers") == []
            and contract.get("events") == [] and source.get("duration_s") == _duration(obs)
            and contract.get("language_provenance") == "explicit_embedded_editorial_track"
            and contract.get("model_provenance") == {"adapter": SOURCE_KIND, "asr_acquired": False}
            and contract.get("source_quality") == {"status": "not_applicable_editorial", "applied_corrections": 0},
            "editorial_source_authority")
    expected = _rows(receipt)
    require(len(expected) == len(rows), "editorial_owner_inventory")
    for actual, row in zip(rows, expected, strict=True):
        require(all(actual.get(k) == v for k, v in row.items()) and
                actual.get("utterance_id") in (None, row["id"]) and
                actual.get("grouped_utterance_ids") in (None, [row["id"]]) and
                not any(actual.get(k) for k in ("global_speaker_id", "local_speaker_id", "raw_speaker_tag",
                       "source_lineage", "source_caption_evidence", "source_semantic_resolution",
                       "translation_unit_candidate", "translation_unit", "source_turn_ids", "source_turn_id",
                       "merged_into", "fragment_suppressed", "overlay_suppressed",
                       "suppressed_duplicate_of")) and
                all(actual.get(k) in (None, row["source_text"]) for k in ("raw_source_text", "refined_text")),
                "editorial_owner_source_or_timing_changed")

    translation = contract.get("translation")
    if translation is not None:
        require(translation.get("backend") == "specialist"
                and translation.get("lang_pair") == obs["source_language"] + "-en"
                and not translation.get("errors") and review is not None
                and contract.get("target_language") == "en", "editorial_translation_binding")
        require(all(isinstance(r.get("translated_text"), str) and r["translated_text"].strip()
                    and r["translated_text"] == r.get("machine_translated_text")
                    and r.get("translation_review_status") == "off" for r in rows),
                "editorial_selected_translation_changed")
        from nvidia_transcribe.specialist_translation import validate_translated_rows
        validate_translated_rows(rows, translation)


def inspect_tracks(media_path):
    """Metadata-only selector for actual global indices; no content exposed."""
    try:
        doc = text._probe(Path(media_path).resolve(strict=True),
                          ["-select_streams", "s", "-show_entries",
                           "stream=index,codec_name:stream_tags=language,title:stream_disposition"],
                          limit=text.MAX_METADATA, timeout=30)
    except (OSError, text.EmbeddedTextError):
        return []
    result = []
    for stream in doc.get("streams", []):
        tags = stream.get("tags", {})
        codec = stream.get("codec_name")
        index = stream.get("index")
        if type(index) is int and index >= 0 and codec in ("ass", "subrip"):
            result.append({"index": index, "codec": codec, "language": text._language(tags.get("language")),
                           "title": str(tags.get("title", ""))[:200]})
    return result
