"""Issue 54 A: experimental delivery policies, not production authority.

No policy mutates observations, translation, source ownership or the renderer.
All exclusions are counterfactual proposals until independently adjudicated.
"""
from __future__ import annotations

import math

from nvidia_transcribe import connected_units
from nvidia_transcribe.source_assessment import _intervals

POLICIES = ("retain", "local", "region", "context", "confirmed", "source_confirmed")
SKIP_FIELDS = ("merged_into", "fragment_suppressed", "overlay_suppressed",
               "suppressed_duplicate_of")
RISK_FIELDS = ("review_source_uncertainty", "source_quality_status",
               "speaker_uncertainty", "source_semantic_resolution",
               "source_caption_evidence", "semantic_context",
               "pre_overlay_translation_unit", "condensation_applied")
PAD_S = 0.25
MIN_SINGING = 0.90
EPS = 1e-9


def ids(rows):
    result = []
    for row in rows:
        uid = row.get("id")
        if not isinstance(uid, str) or not uid or row.get("utterance_id") not in (None, uid):
            raise ValueError("Expected explicit, unaliased occurrence ID")
        result.append(uid)
    if len(set(result)) != len(result):
        raise ValueError("Duplicate occurrence ID")
    return result


def overlap(spans, interval):
    s, e = interval
    return sum(max(0., min(e, b) - max(s, a)) for a, b in spans)


def union_tracks(tracks, duration):
    if not isinstance(tracks, dict) or set(tracks) != {"speech", "singing", "music"}:
        raise ValueError("Expected distinct speech/singing/music streams")
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid detector duration")
    return {kind: _intervals(spans, duration) for kind, spans in tracks.items()}


def protected_owners(rows):
    """Do not sever connected allocations, aliases or grouped source ownership."""
    known = set(ids(rows))
    protected = set()
    turns = {}
    for row in rows:
        uid = row["id"]
        unit = row.get("translation_unit") or {}
        members = [x["id"] for x in unit.get("constituents", [])]
        groups = row.get("grouped_utterance_ids") or [uid]
        if len(members) > 1 or set(groups) != {uid}:
            protected.update({uid, *members, *groups} & known)
        for key in ("merged_into", "suppressed_duplicate_of"):
            other = row.get(key)
            if isinstance(other, str) and other in known:
                protected.update((uid, other))
        refs = set(row.get("source_turn_ids") or [])
        if row.get("source_turn_id"):
            refs.add(row["source_turn_id"])
        for ref in refs:
            turns.setdefault(ref, set()).add(uid)
    for owners in turns.values():
        if len(owners) > 1:
            protected.update(owners)
    return protected


def decisions(rows, *, tracks=None, duration=None, native_rows=(), confirmations=None):
    """Predeclared, nested policies plus independent-evidence assisted alternative.

    tracks must have been bound to the exact original decoded audio by caller.
    confirmations are source-only observations, never outcome/reference labels.
    Their semantic validity requires independent adjudication outside this code.
    """
    ids(rows)
    native = {r["id"]: r for r in native_rows}
    protected = protected_owners(rows)
    observations = confirmations or {}
    if tracks is not None:
        tracks = union_tracks(tracks, duration)
    results = []
    for row in rows:
        uid = row["id"]
        span = connected_units.interval(row)
        origin = native.get(uid)
        origin_span = connected_units.interval(origin) if origin else None
        reasons = []
        if any(row.get(k) for k in SKIP_FIELDS):
            reasons.append("preexisting_renderer_skip")
        if uid in protected:
            reasons.append("connected_or_grouped_owner")
        if (origin is None or not span or origin_span != span or
                row.get("source_text") != origin.get("source_text") or
                row.get("speaker_id") != origin.get("speaker_id") or
                row.get("source_lineage") or
                (row.get("timestamp_provenance") or {}).get("timing_source") == "viewing_validation_overlay"):
            reasons.append("unbound_or_interpreted_native_occurrence")
        native_safe = not reasons and span is not None and duration is not None and span[1] <= duration
        competitors = []
        if span:
            for other in rows:
                if other["id"] == uid:
                    continue
                other_span = connected_units.interval(other)
                if other_span and overlap([other_span], span) > EPS:
                    competitors.append(other["id"])
        risks = [k for k in RISK_FIELDS if row.get(k)]
        if competitors:
            risks.append("concurrent_recognized_occurrence")
        positive_confirmation = (native_safe and not competitors and
                                 observations.get(uid, {}).get("modality") == "song_only_ineligible")
        record = {"occurrence_id": uid, "interval": span, "structural_vetoes": reasons,
                  "observation_status": "unavailable" if tracks is None else "observed",
                  "activity": None, "risk_vetoes": risks, "confirmation": observations.get(uid),
                  "concurrent_occurrence_ids": competitors,
                  "arms": {name: False for name in POLICIES}}
        if tracks is None or span is None or span[1] > duration:
            # Missing detector output is not a positive observation.
            record["arms"]["source_confirmed"] = bool(tracks is None and positive_confirmation)
            results.append(record)
            continue
        s, e = span
        width = e - s
        pad = [s - PAD_S, e + PAD_S]
        pad_valid = pad[0] >= 0 and pad[1] <= duration
        speech = overlap(tracks["speech"], span)
        singing = overlap(tracks["singing"], span)
        music = overlap(tracks["music"], span)
        padded_speech = overlap(tracks["speech"], pad) if pad_valid else None
        continuous = pad_valid and any(a <= pad[0] + EPS and b >= pad[1] - EPS
                                       for a, b in tracks["singing"])
        local = native_safe and singing / width >= MIN_SINGING - EPS and speech <= EPS
        region = local and continuous and padded_speech <= EPS
        context = region and not risks
        source_confirmed = bool(positive_confirmation and speech <= EPS)
        confirmed = local and source_confirmed
        record.update(activity={"speech_s": speech, "singing_s": singing, "music_s": music,
                                "speech_fraction": speech / width, "singing_fraction": singing / width,
                                "music_fraction": music / width, "padded_interval": pad if pad_valid else None,
                                "padded_speech_s": padded_speech, "continuous_padded_singing": continuous},
                      risk_vetoes=risks, concurrent_occurrence_ids=competitors,
                      arms={"retain": False, "local": local, "region": region,
                            "context": context, "confirmed": confirmed, "source_confirmed": source_confirmed})
        results.append(record)
    return results
