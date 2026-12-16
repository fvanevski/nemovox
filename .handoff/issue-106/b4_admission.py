"""B4 host-only, no-inference real-media admission and geometry evidence.

Use an explicit private input map from the already bounded retained inventory.
The only acquisition in this script is the production embedded-text FFprobe
path. Never invoke ASR, MT, review, a model client, or a service manager.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

from nvidia_transcribe import embedded_source as route, connected_units
from nvidia_transcribe.embedded_text import EmbeddedTextError, observe
from nvidia_transcribe.moss_recording import validate_moss_contract
from nvidia_transcribe.source_recovery_runtime import validate_interpretation
from nvidia_transcribe.specialist_translation import validate_translated_rows

ROOT = Path(__file__).resolve().parent
B1 = ROOT / "evidence/b1/observations.json"
F03_SELECTED = "3839c83b0d87fe0103106c8ea6429aad14e53eb5bc4a228829b7525862cf1b57"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("input_sha_mismatch")
    return json.loads(raw)


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def reason(exc):
    # Never publish arbitrary exception text, paths or private source content.
    msg = str(exc)
    return msg if isinstance(exc, EmbeddedTextError) and re.fullmatch(r"[a-z0-9_]{1,100}", msg) else type(exc).__name__


def geometry(rows, receipt):
    partitions = connected_units.groups(rows)
    groups = route.groups(receipt, rows, partitions)
    owners = {uid for g in groups for uid in g["owner_ids"]}
    cues = receipt["record"]["observation"]["cues"]
    valid = [(r["source_start"], r["source_end"]) for r in rows
             if type(r.get("source_start")) in (int, float)
             and type(r.get("source_end")) in (int, float)
             and 0 <= r["source_start"] < r["source_end"]]
    # This is overlap with retained recognition, not truth about missing speech.
    hits = sum(any(min(e, c["end_s"]) > max(s, c["start_s"]) for c in cues)
               for s, e in valid)
    return {
        "rows": len(rows), "timed_rows": len(valid), "partitions": len(partitions),
        "native_timed_rows_with_any_cue_overlap": hits,
        "eligible_groups": len(groups), "eligible_owners": len(owners),
        "eligible_groups_sha256": route.digest(groups),
        "global_untimed_abstention": len(valid) != len(rows),
        "authority": "geometry_only",
    }, groups


def run(inputs, out):
    b1 = json.loads(B1.read_text(encoding="utf-8"))
    prior = b1["exposed_primary_correlation_group"]
    additional = b1["additional_retained_media_from_105_inventory"]
    positives = [prior, additional["positive_supported_codec_class"]]
    negative = additional["negative_classes"]
    permitted = {p["anon_family_id"]: p["media_sha256"] for p in positives + negative}
    if set(inputs) - set(permitted):
        raise ValueError("unregistered_family")
    public = {"schema": "nemovox-b4-admission/v1", "b1_sha256": sha(B1),
              "families": [], "negative_controls": [], "inference_authorized": 0}
    private = {"inputs": inputs, "families": {}, "negative_controls": []}
    for family in positives:
        fid = family["anon_family_id"]
        entry = inputs.get(fid, {})
        result = {"family": fid, "media_sha256": permitted[fid], "tracks": []}
        public["families"].append(result)
        if not entry.get("media"):
            result["status"] = "media_unavailable"
            continue
        try:
            p = Path(entry["media"]).resolve(strict=True)
            actual_sha = sha(p)
        except OSError:
            result["status"] = "media_unavailable"
            continue
        if actual_sha != permitted[fid]:
            result["status"] = "media_identity_mismatch"
            continue
        result["status"] = "observed"
        private["families"][fid] = detail = {"tracks": [], "contracts": {}}
        native = selected = None
        for name in ("native", "selected"):
            spec = entry.get(name)
            if not spec:
                result[name] = {"status": "unavailable"}
                continue
            try:
                if name == "selected" and fid == "retained-family-03" and spec["sha256"] != F03_SELECTED:
                    raise ValueError("original_selected_identity_mismatch")
                doc = load(spec["path"], spec["sha256"])
                if doc["source"]["content_sha256"] != permitted[fid] or doc["source_language"] != "zh":
                    raise ValueError("contract_media_or_language_mismatch")
                if name == "native":
                    validate_moss_contract(doc, source_language="zh")
                    native = doc
                else:
                    validate_interpretation(doc)
                    validate_translated_rows(doc["utterances"], doc.get("translation") or {})
                    selected = doc
                result[name] = {"status": "validated", "sha256": spec["sha256"]}
                detail["contracts"][name] = {"sha256": spec["sha256"], "row_count": len(doc["utterances"])}
            except (ValueError, KeyError, OSError, TypeError) as exc:
                result[name] = {"status": "rejected", "reason": reason(exc)}
        for index, track in enumerate(sorted(family["tracks"], key=lambda t: t["stream_selection"]["selected_subtitle_global_index"])):
            sel = track["stream_selection"]
            stream, audio = sel["selected_subtitle_global_index"], sel["selected_audio_ordinal"]
            rec = {"stream": stream, "selected_treatment": index == 0, "audio_ordinal": audio}
            result["tracks"].append(rec)
            item = {"stream": stream}
            detail["tracks"].append(item)
            start = time.monotonic()
            try:
                receipt, source = route.acquire(p, route="supplement", stream=stream, audio=audio, language="zh")
                obs = route.validate_record(receipt)["observation"]
                item["supplement_receipt"] = receipt
                rec["supplement"] = {"status": "admitted", **route.summary(receipt)}
            except (ValueError, OSError, KeyError, TypeError) as exc:
                rec["supplement"] = {"status": "rejected", "reason": reason(exc)}
                receipt = None
                try:
                    obs = observe(p, expected_media_sha256=permitted[fid],
                                  audio_stream_index=audio, subtitle_stream_index=stream, source_language="zh")
                except (ValueError, OSError, KeyError, TypeError) as obs_exc:
                    rec["observation"] = {"status": "rejected", "reason": reason(obs_exc)}
                    continue
            item["observation"] = obs
            cues = obs["cues"]
            rec["observation"] = {
                "status": "observed", "normalization_policy": obs["normalization_policy"],
                "packet_count": len(cues), "packet_bytes": sum(c["packet_bytes"] for c in cues),
                "codec_private_sha256": obs["codec_private_sha256"],
                "packet_identity_sha256": route.digest([[c["id"], c["pts"], c["duration_ticks"], c["packet_sha256"]] for c in cues]),
                "normalization_counts": dict(Counter(c["normalization_status"] for c in cues)),
                "role_hint_cues": sum(bool(c["role_hints"]) for c in cues),
                "b1_population_and_header_match": len(cues) == track["packet_population"]["packet_count"]
                    and sum(c["packet_bytes"] for c in cues) == track["packet_population"]["total_packet_bytes"]
                    and obs["codec_private_sha256"] == track["commitments"]["codec_private_sha256"],
                "elapsed_s": round(time.monotonic() - start, 3),
            }
            if index != 0:
                continue
            if receipt is not None:
                if native is not None:
                    try:
                        attached = route.attach_supplement(native, receipt)
                        if {k:v for k,v in attached.items() if k != "embedded_source"} != native:
                            raise ValueError("native_source_changed")
                        rec["native_attach"] = {"status": "unchanged"}
                        rec["native_geometry"], item["native_groups"] = geometry(native["utterances"], receipt)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        rec["native_attach"] = {"status": "rejected", "reason": reason(exc)}
                if selected is not None:
                    try:
                        # Historical selected geometry only, not a fresh MT equivalence claim.
                        if native is None or any(selected["source"].get(k) != native["source"].get(k)
                                for k in ("content_sha256", "fingerprint_sha256", "selected_audio_stream")):
                            raise ValueError("native_selected_binding_unavailable")
                        rec["retained_selected_geometry"], item["selected_groups"] = geometry(selected["utterances"], receipt)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        rec["retained_selected_geometry"] = {"status": "rejected", "reason": reason(exc)}
            start = time.monotonic()
            try:
                editorial_receipt, editorial_source = route.acquire(p, route="subtitle", stream=stream, audio=audio, language="zh")
                editorial = route.build_editorial(editorial_receipt, editorial_source)
                route.validate_contract(editorial)
                item["editorial_receipt"] = editorial_receipt
                rec["subtitle"] = {"status": "admitted", **route.summary(editorial_receipt),
                                   "editorial_rows": len(editorial["utterances"]),
                                   "unknown_speaker_rows": sum(r["speaker_id"] is None for r in editorial["utterances"]),
                                   "native_dialogue_present": "native_dialogue" in editorial,
                                   "elapsed_s": round(time.monotonic() - start, 3)}
                # This is construction, NOT evidence that a live job skipped ASR.
                rec["subtitle"]["asr_execution_evidence"] = "not_run"
            except (ValueError, OSError, KeyError, TypeError) as exc:
                rec["subtitle"] = {"status": "rejected", "reason": reason(exc),
                                   "elapsed_s": round(time.monotonic() - start, 3)}
        result["media_unchanged"] = sha(p) == permitted[fid]
        result["contract_preservation"] = {name: sha(entry[name]["path"]) == entry[name]["sha256"]
            for name in ("native", "selected") if name in detail["contracts"]}
    controls = list(negative) + [{
        "anon_family_id": "retained-family-29",
        "media_sha256": permitted["retained-family-29"],
        "selected_audio_ordinal": 0, "subtitle_stream_index": 2, "requested_source_language": "zh",
        "error_reason": "subtitle_language_mismatch_or_unknown",
    }]
    for control in controls:
        fid = control["anon_family_id"]
        entry = inputs.get(fid, {})
        rec = {"family": fid, "stream": control["subtitle_stream_index"],
               "expected_reason": control["error_reason"]}
        public["negative_controls"].append(rec)
        if not entry.get("media"):
            rec["status"] = "media_unavailable"
            continue
        try:
            p = Path(entry["media"]).resolve(strict=True)
            actual_sha = sha(p)
        except OSError:
            rec["status"] = "media_unavailable"
            continue
        if actual_sha != control["media_sha256"]:
            rec["status"] = "media_identity_mismatch"
            continue
        for kind in ("supplement", "subtitle"):
            try:
                receipt, _ = route.acquire(p, route=kind, stream=control["subtitle_stream_index"],
                    audio=control["selected_audio_ordinal"], language=control["requested_source_language"])
                rec[kind] = {"status": "unexpected_admission", "receipt_sha256": receipt["sha256"]}
            except (ValueError, OSError, KeyError, TypeError) as exc:
                rec[kind] = {"status": "rejected", "reason": reason(exc),
                             "expected_boundary": reason(exc) == control["error_reason"]}
        rec["media_unchanged"] = sha(p) == control["media_sha256"]
    save(out / "private-observations.json", private)
    save(out / "real-media.json", public)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(mode=0o700, exist_ok=False)
    run(json.loads(args.inputs.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
