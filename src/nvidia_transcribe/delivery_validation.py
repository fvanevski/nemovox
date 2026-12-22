"""Canonical physical subtitle/lineage reconciliation, no inference or filesystem writes."""
from collections import Counter
import hashlib
import math
import re

from nvidia_transcribe import connected_units, subtitles
from nvidia_transcribe.sign_delivery import without_signs


def physical_events(data, fmt):
    """Parse generated SRT/ASS physical records without guessing speaker or text."""
    content = data.decode("utf-8")
    if fmt == "srt":
        events = []
        for index, block in enumerate(re.split(r"\n\s*\n", content.strip()), 1):
            if not block:
                continue
            lines = block.splitlines()
            if len(lines) < 3 or lines[0] != str(index):
                raise ValueError("Malformed physical SRT")
            start, end = lines[1].split(" --> ")
            events.append((start, end, None, None, None, None, " ".join(" ".join(lines[2:]).split())))
        return events
    events = []
    for line in content.splitlines():
        if not line.startswith("Dialogue: "):
            continue
        layer, start, end, style, speaker, _, _, _, _, text = line[10:].split(",", 9)
        position = re.match(r"^\{\\an5\\pos\((\d+),(\d+)\)\}", text)
        if position:
            text = text[position.end():]
        # Invert only the renderer's escape vocabulary; preserve literal backslashes.
        text = re.sub(r"\\(\\|N|\{|\})", lambda m: " " if m[1] == "N" else m[1], text)
        events.append((start, end, int(layer), style, speaker,
                       [int(position[1]), int(position[2])] if position else None, " ".join(text.split())))
    return events


def display_tokens(row):
    # Match only the renderer's actual whitespace and quote normalization.
    return subtitles._select_utterance_display_text(row).translate(
        str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})).split()


def render_inventory(contract, metadata, files, *, contract_sha256=None):
    """Reconcile each emitted physical event with the metadata's owner lineage.

    Ordinary metadata does not hash the original contract or physical files.
    The supplied frozen hashes bind this evidence packet; they do not prove
    historical contemporaneity by themselves. No claim of pixel-level replay.
    """
    if metadata is None:
        if files:
            raise ValueError("Physical files require render metadata")
        return {"state": "unavailable_no_metadata"}
    if metadata.get("render_status") == "failed_no_renderable_dialogue":
        state = "failed_no_renderable_dialogue"
    elif metadata.get("render_status") == "rendered_with_review_errors":
        state = "salvage_review_failed"
    else:
        state = "ordinary_render"
    rows = {connected_units.uid(r): r for r in contract["utterances"]}
    if len(rows) != len(contract["utterances"]):
        raise ValueError("Duplicate render occurrence")
    if state == "salvage_review_failed":
        receipt = metadata["salvage_render_receipt"]
        if (receipt["schema"] != "nemovox-failed-review-render/v1"
                or receipt["translated_contract_sha256"] != contract_sha256
                or (contract.get("translation_review") or {}).get("status") != "completed_with_errors"):
            raise ValueError("Invalid salvage render contract binding")
        for fmt, data in files.items():
            if receipt["outputs"][fmt]["sha256"] != hashlib.sha256(data).hexdigest():
                raise ValueError("Salvage physical output digest mismatch")
    # Signs are editorial additions with their own lineage: remove exactly the
    # reported ones, then reconcile the dialogue as usual.
    delivered = files
    files = {fmt: without_signs(data, fmt, metadata.get("sign_cues")) for fmt, data in files.items()}
    result = {}
    if metadata["subtitles"]["total_input_utterances"] != len(rows):
        raise ValueError("Render occurrence count mismatch")
    expected_formats = {fmt for fmt in ("srt", "ass") if fmt in metadata["files"]}
    if set(files) - expected_formats:
        raise ValueError("Unexpected physical subtitle format")
    for fmt, field in (("srt", "srt_cue_lineage"), ("ass", "cue_lineage")):
        if fmt not in expected_formats:
            result[fmt] = {"state": "not_requested"}
            continue
        lineage = metadata[field]
        groups = {}
        for item in lineage:
            uid = item["occurrence_id"]
            if uid not in rows or uid not in item["display_occurrence_ids"]:
                raise ValueError("Unbound render occurrence")
            row = rows[uid]
            if item["effective_event_interval"] != connected_units.interval(row):
                raise ValueError("Render occurrence interval mismatch")
            source_lineage = row.get("source_lineage") or {}
            if source_lineage.get("policy") == "source-recovery/v1":
                if (item.get("source_interpretation") != source_lineage
                        or item["actual_event_interval"] != source_lineage.get("native_interval")):
                    raise ValueError("Render source interpretation mismatch")
            elif (row.get("timestamp_provenance") or {}).get("timing_source") == "viewing_validation_overlay":
                if ((contract.get("validation_overlay") or {}).get("status") != "applied"
                        or item["actual_event_interval"] != connected_units.interval({
                            "source_start": row.get("raw_source_start"), "source_end": row.get("raw_source_end")})):
                    raise ValueError("Render viewing-overlay interval mismatch")
            elif item["actual_event_interval"] != connected_units.interval(row):
                raise ValueError("Render native interval mismatch")
            unit = rows[uid].get("translation_unit")
            if unit and (item["translation_unit_id"] != unit["unit_id"]
                         or item["unit_occurrence_ids"] != [r["id"] for r in unit["constituents"]]):
                raise ValueError("Render unit lineage mismatch")
            groups.setdefault(item["display_event_id"], []).append(item)
        expected = []
        dispositions = Counter()
        tokens_by_owner = {uid: [] for uid in rows}
        for event_id, members in sorted(groups.items()):
            if type(event_id) is not int or event_id < 0:
                raise ValueError("Invalid physical event identity")
            first = members[0]
            ids = first["display_occurrence_ids"]
            if len(ids) != len(set(ids)) or set(ids) != {r["occurrence_id"] for r in members} or len(ids) != len(members):
                raise ValueError("Incomplete physical event ownership")
            shared = ("display_occurrence_ids", "disposition", "display_interval", "lane", "text", "ass_position",
                      "display_text_segments", "display_anchor_occurrence_id")
            if any(any(r.get(k) != first.get(k) for k in shared) for r in members):
                raise ValueError("Conflicting physical event lineage")
            text = first["text"].split()
            segments = first.get("display_text_segments")
            if segments:
                if [s["occurrence_id"] for s in segments] != ids:
                    raise ValueError("Redistributed token owner mismatch")
                combined = []
                for segment in segments:
                    uid = segment["occurrence_id"]
                    lo, hi = segment["token_start"], segment["token_end"]
                    original = display_tokens(rows[uid])
                    if (type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(original)
                            or lo != len(tokens_by_owner[uid]) or segment["text"].split() != original[lo:hi]):
                        raise ValueError("Redistributed token range mismatch")
                    tokens_by_owner[uid].extend(original[lo:hi])
                    combined.extend(original[lo:hi])
                if combined != text:
                    raise ValueError("Redistributed display text mismatch")
            elif len(ids) == 1:
                tokens_by_owner[ids[0]].extend(text)
            else:
                # Co-display is allowed only for a complete proven joint unit.
                unit = rows[ids[0]].get("translation_unit")
                if (not unit or unit.get("selection") != "jointly_adjudicated"
                        or any(rows[uid].get("translation_unit") != unit for uid in ids)):
                    raise ValueError("Unbound grouped display allocation")
                combined = []
                for uid in ids:
                    tokens = display_tokens(rows[uid])
                    tokens_by_owner[uid].extend(tokens)
                    combined.extend(tokens)
                if combined != text:
                    raise ValueError("Grouped display text mismatch")
            disposition = first["disposition"]
            if disposition not in ("displayed", "overflow", "unrenderable"):
                raise ValueError("Unknown render disposition")
            dispositions[disposition] += 1
            if disposition != "displayed":
                if first["display_interval"] is not None:
                    raise ValueError("Nonemitted event carries display interval")
                continue
            start, end = first["display_interval"]
            if not all(type(x) in (int, float) and math.isfinite(x) for x in (start, end)) or not 0 <= start < end:
                raise ValueError("Invalid physical display interval")
            stamp = subtitles._srt_timestamp if fmt == "srt" else subtitles._ass_timestamp
            lane = first["lane"]
            style = None if fmt == "srt" else ("Main" if first["ass_position"] is not None or lane == 0 else "Top" if lane == 1 else "TopAlt")
            speakers = {str(rows[uid].get("speaker_id") or rows[uid].get("global_speaker_id") or "SPK_UNK") for uid in ids}
            if len(speakers) != 1:
                raise ValueError("Conflicting physical speaker allocation")
            speaker = next(iter(speakers)) if fmt == "ass" else None
            expected.append((start, event_id, (stamp(start), stamp(end), lane, style, speaker,
                                               first["ass_position"], " ".join(first["text"].split()))))
        for uid, row in rows.items():
            suppressed = any(row.get(k) for k in ("merged_into", "fragment_suppressed", "overlay_suppressed",
                                                  "suppressed_duplicate_of"))
            expected_tokens = [] if suppressed else display_tokens(row)
            if tokens_by_owner[uid] != expected_tokens:
                raise ValueError("Render selected-text conservation mismatch")
        expected.sort(key=lambda x: (x[0], x[1]))
        if len(expected) != metadata["subtitles"][fmt + "_displayed_cues"]:
            raise ValueError("Physical event count mismatch")
        observed = physical_events(files[fmt], fmt) if fmt in files else None
        if observed is not None and observed != [e[2] for e in expected]:
            raise ValueError("Physical subtitle text/timing/style mismatch")
        result[fmt] = {"state": "physical_events_reconciled" if observed is not None else "metadata_only",
                       "event_count": len(expected), "dispositions": dict(dispositions),
                       "lineage": lineage, "sha256": hashlib.sha256(delivered[fmt]).hexdigest() if fmt in files else None}
    return {"state": state, "formats": result,
            "scope": "event_owner_text_timing_style_reconciliation_not_pixel_or_historical_origin_proof"}
