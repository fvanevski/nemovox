"""Post-freeze private reference QC. Never imported by production code.

A subtitle witness is not source truth. Timing-only alignments are candidate
evidence, not semantic labels. Unknown provenance is diagnostic only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess

from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.semantic_processing import unique_object

SCHEMA = "nemovox-reference-qc/v1"
CLASSES = ("agrees_original", "agrees_proposal", "both_equivalent", "neither",
           "reference_divergent_or_condensed", "unalignable")
TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
INELIGIBLE = re.compile(r"\b(forced|signs|songs.only|dubtitles?|dubbed|commentary|karaoke)\b", re.I)
TIME = re.compile(r"^(\d{1,3}):([0-5]\d):([0-5]\d)[,.](\d{3})$")
CUE_TIME = re.compile(r"^(\d{1,3}:[0-5]\d:[0-5]\d[,.]\d{3})\s+-->\s+(\d{1,3}:[0-5]\d:[0-5]\d[,.]\d{3})(?:\s.*)?$")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha_file(path):
    p = Path(path)
    before = p.stat()
    require(stat.S_ISREG(before.st_mode), "Expected regular file")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    after = p.stat()
    require(_stat(before) == _stat(after), "File changed while hashing")
    return h.hexdigest()


def _stat(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object,
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def write_new(path, value):
    p = Path(path)
    require(p.parent.is_dir() and not (p.parent.stat().st_mode & 0o077), "Private output directory required")
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def number(v):
    return type(v) in (float, int) and math.isfinite(v)


def validate_cases(cases):
    require(isinstance(cases, list) and cases, "Missing cases")
    owners, members = set(), set()
    for case in cases:
        require(isinstance(case, dict) and isinstance(case.get("id"), str)
                and case["id"] and case["id"] not in owners
                and isinstance(case.get("rows"), list) and case["rows"], "Invalid decision owner")
        owners.add(case["id"])
        for row in case["rows"]:
            require(isinstance(row, dict) and isinstance(row.get("id"), str)
                    and row["id"] and row["id"] not in members
                    and isinstance(row.get("original"), str) and isinstance(row.get("proposal"), str),
                    "Invalid/overlapping owned allocation")
            members.add(row["id"])
            start, end = row.get("start"), row.get("end")
            require((start is None and end is None) or
                    (number(start) and number(end) and 0 <= start < end), "Invalid occurrence interval")
    return owners


def freeze(evaluation):
    """Seal every requested arm, choices and comparator-selected allocations.

    A comparator-only allocation is explicitly not rendered production output.
    Terminal incomplete cases remain visible, never filled with a guessed choice.
    """
    require(evaluation.get("scope") in ("comparator_only", "production_selected"),
            "Unspecified output authority")
    require(is_sha(evaluation.get("media_sha256")), "Missing media identity")
    require(is_sha(evaluation.get("plan_sha256")), "Missing prospective plan identity")
    cases = evaluation["cases"]
    owners = validate_cases(cases)
    by_id = {c["id"]: c for c in cases}
    arms = evaluation["arms"]
    requested = evaluation["requested_arms"]
    require(isinstance(requested, list) and requested and requested[0] == "A"
            and len(set(requested)) == len(requested) and set(arms) == set(requested),
            "Missing or duplicate terminal arms")
    for arm, results in arms.items():
        require(isinstance(results, dict) and set(results) == owners, "Incomplete arm denominator")
        for owner, result in results.items():
            state = result.get("status")
            require(state in ("complete", "invalid", "blocked", "not_run"), "Nonterminal decision")
            if state == "complete":
                choice = result.get("choice")
                require(choice in ("original", "proposal") and is_sha(result.get("request_sha256"))
                        and is_sha(result.get("response_sha256")), "Unbound decision")
                # Actual selection may be vetoed in production; do not synthesize it.
                if evaluation["scope"] == "production_selected":
                    require(result.get("selected_choice") in ("original", "proposal")
                            and not (choice == "original" and result["selected_choice"] == "proposal"),
                            "Invalid selected production choice")
                    selected_choice = result["selected_choice"]
                else:
                    selected_choice = choice
                expected = [r[selected_choice] for r in by_id[owner]["rows"]]
                require(result.get("selected") == expected, "Selection/allocation mismatch")
            else:
                require(not any(k in result for k in ("choice", "selected", "selected_choice")),
                        "Incomplete decision has invented output")
    return {"schema": SCHEMA, "evaluation": evaluation, "evaluation_sha256": digest(evaluation)}


def verify_seal(seal, expected):
    require(is_sha(expected) and digest(seal) == expected, "Freeze digest mismatch")
    require(seal == freeze(seal["evaluation"]), "Invalid frozen decision envelope")
    return seal["evaluation"]


def corpus_tier(row):
    """Capability classification, not automatic source or reference qualification."""
    audio = row.get("source_audio_verified") is True
    source = row.get("source_subtitle_fidelity_verified") is True
    target = row.get("professional_reference_admitted") is True
    if audio and source and target:
        return "three_channel"
    if audio and target:
        return "audio_destination"
    if audio and source:
        return "source_reconstruction"
    return "provisional_diagnostic"


def track_admission(track, media_sha):
    require(track.get("media_sha256") == media_sha and is_sha(media_sha), "Wrong reference media")
    require(track.get("language") == "en" and track.get("codec") in TEXT_CODECS, "Unsupported reference track")
    require(all(type(track.get(flag)) is bool for flag in ("forced", "sdh", "commentary", "dubtitle")),
            "Missing reference flag")
    require(not any(track[f] for f in ("forced", "commentary", "dubtitle")), "Ineligible reference track")
    require(track.get("kind") in ("embedded", "sidecar"), "Missing track binding")
    if track["kind"] == "embedded":
        require(type(track.get("index")) is int and track["index"] >= 0, "Invalid stream index")
    else:
        require(is_sha(track.get("sha256")), "Missing sidecar digest")
    origin = track.get("origin")
    require(origin in ("professional_documented", "unknown", "fan", "machine"), "Unknown provenance category")
    if origin == "professional_documented":
        require(isinstance(track.get("provenance_basis"), str) and len(track["provenance_basis"].strip()) >= 20
                and is_sha(track.get("provenance_evidence_sha256")), "Missing professional provenance evidence")
        return "primary_eligible_provenance_attested"
    return "diagnostic_only"


def seconds(s):
    m = TIME.fullmatch(s)
    require(m is not None, "Invalid subtitle time")
    h, mi, se, ms = map(int, m.groups())
    return 3600*h + 60*mi + se + ms/1000


def strip_sdh(text):
    # Keep ordinary spoken parentheses and inline bracketed content. Strip
    # standalone bracketed cues and an explicit all-caps speaker prefix.
    lines = []
    for line in text.splitlines():
        line = re.sub(r"<[^>]*>", "", line).strip()
        if re.fullmatch(r"\[[^\[\]]+\]", line):
            continue
        line = re.sub(r"^\[[A-Z][A-Z0-9 .'-]{0,40}\]\s*", "", line)
        line = re.sub(r"^[A-Z][A-Z0-9 .'-]{0,40}:\s+", "", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def parse_srt(text, *, sdh):
    require(isinstance(text, str), "Expected subtitle text")
    events = []
    for block in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n").replace("\r", "\n").strip("\ufeff\n ")):
        if not block.strip():
            continue
        lines = block.splitlines()
        if lines[0].strip().isdigit():
            lines = lines[1:]
        m = CUE_TIME.fullmatch(lines[0].strip()) if lines else None
        require(m is not None and len(lines) > 1, "Malformed SRT event")
        start, end = map(seconds, m.groups())
        require(0 <= start < end, "Invalid subtitle event interval")
        raw = "\n".join(lines[1:]).strip()
        content = strip_sdh(raw) if sdh else raw
        if content:
            events.append({"id": f"ref-{len(events):06d}", "start": start, "end": end,
                           "text": content, "raw_sha256": digest(raw)})
    return events


def calibration(anchors):
    """Fit source_time = offset + rate * reference_time from external anchors.

    Do not learn alignment from translation similarity or selected alternatives.
    Missing anchors retain explicit uncalibrated identity timing. Reject
    implausible drift or residuals instead of choosing a favorable fit.
    """
    if not anchors:
        return {"offset": 0., "rate": 1., "status": "uncalibrated_identity", "anchors": 0}
    require(isinstance(anchors, list) and len(anchors) >= 3, "Need at least three independent time anchors")
    for a in anchors:
        require(set(a) == {"reference_s", "source_s"} and
                all(number(v) and v >= 0 for v in a.values()), "Invalid alignment anchor")
    xs = [a["reference_s"] for a in anchors]
    ys = [a["source_s"] for a in anchors]
    require(len(set(xs)) == len(xs) and max(xs)-min(xs) >= 60, "Insufficient calibration span")
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    rate = sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
    offset = my-rate*mx
    residual = max(abs(offset+rate*x-y) for x,y in zip(xs,ys))
    require(.94 <= rate <= 1.06 and abs(offset) <= 60 and residual <= .5, "Unreliable offset/drift calibration")
    return {"offset": offset, "rate": rate, "status": "externally_anchored", "anchors": len(anchors),
            "max_residual_s": residual, "anchor_sha256": digest(anchors)}


def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s,e])
    return out


def overlap(a,b):
    return max(0., min(a[1],b[1])-max(a[0],b[0]))


def align(cases, events, fit):
    """Many-to-many timing graph over full owned allocations.

    References crossing owners are ambiguous for per-owner attribution.
    Do not bridge gaps or pretend merged events have one-to-one semantics.
    """
    validate_cases(cases)
    require(number(fit.get("offset")) and number(fit.get("rate")) and .94 <= fit["rate"] <= 1.06,
            "Invalid alignment calibration")
    ids = set()
    ref = {}
    for event in events:
        require(isinstance(event.get("id"), str) and event["id"] not in ids
                and number(event.get("start")) and number(event.get("end"))
                and 0 <= event["start"] < event["end"], "Invalid reference event")
        ids.add(event["id"])
        ref[event["id"]] = [fit["offset"]+fit["rate"]*event["start"],
                            fit["offset"]+fit["rate"]*event["end"]]
    spans = {c["id"]: union([(r["start"],r["end"]) for r in c["rows"]
                            if r.get("start") is not None]) for c in cases}
    hits = {owner: [rid for rid, interval in ref.items()
                    if sum(overlap(span,interval) for span in ss) >= .05]
            for owner,ss in spans.items()}
    reverse = Counter(rid for refs in hits.values() for rid in refs)
    result = {}
    for c in cases:
        owner = c["id"]
        ss, refs = spans[owner], hits[owner]
        denom = sum(e-s for s,e in ss)
        covered = sum(overlap(a,b) for a in ss for b in union([ref[rid] for rid in refs]))
        coverage = covered/denom if denom else 0.
        # Shared events and partially untimed owners are not attributable.
        if not refs or not denom:
            status = "unaligned"
        elif (any(reverse[rid] > 1 for rid in refs) or coverage < .5
              or any(r.get("start") is None for r in c["rows"])):
            status = "ambiguous_alignment"
        else:
            # A cue mostly outside the owned allocation may include a
            # neighboring unselected owner. Keep it ambiguous.
            status = ("ambiguous_alignment" if any(
                sum(overlap(span,ref[rid]) for span in ss)/(ref[rid][1]-ref[rid][0]) < .5
                for rid in refs) else "aligned")
        result[owner] = {"status": status, "reference_ids": refs, "coverage": coverage,
                         "owner_intervals": ss}
    return result


def extract_reference(media, track, *, ffprobe, ffmpeg):
    """Read the exact admitted text stream after the caller verifies the seal."""
    media = Path(media).resolve(strict=True)
    before = _stat(media.stat())
    actual = sha_file(media)
    eligibility = track_admission(track, actual)
    if track["kind"] == "embedded":
        p = subprocess.run([ffprobe, "-v", "error", "-nofind_stream_info",
             "-protocol_whitelist", "file,pipe", "-select_streams", "s", "-show_entries",
             "stream=index,codec_name:stream_tags=language,title:stream_disposition=forced,hearing_impaired,comment",
             "-of", "json", str(media)], capture_output=True, timeout=30, check=True)
        streams = json.loads(p.stdout, object_pairs_hook=unique_object)["streams"]
        found = [s for s in streams if s["index"] == track["index"]]
        require(len(found) == 1, "Reference stream missing")
        s = found[0]
        tags, flags = s.get("tags", {}), s.get("disposition", {})
        require(tags.get("language", "").casefold() in ("en", "eng", "english")
                and s["codec_name"] == track["codec"]
                and not flags.get("forced") and not flags.get("comment")
                and not INELIGIBLE.search(tags.get("title", "")), "Reference stream metadata mismatch")
        actual_sdh = bool(flags.get("hearing_impaired") or re.search(r"\b(sdh|hi)\b", tags.get("title", ""), re.I))
        require(actual_sdh == track["sdh"], "Reference SDH flag mismatch")
        source, mapping = media, "0:"+str(track["index"])
    else:
        source = Path(track["path"]).resolve(strict=True)
        require(source.parent in (media.parent, media.parent/"Subs", media.parent/"Subtitles",
                                  media.parent/"subtitles")
                and source.stem.casefold().startswith(media.stem.casefold()+"."),
                "Reference sidecar association mismatch")
        require(source.stem[len(media.stem)+1:].split(".")[0].casefold() in ("en","eng","english")
                and not INELIGIBLE.search(source.stem[len(media.stem)+1:]), "Ineligible sidecar name")
        require(sha_file(source) == track["sha256"], "Reference sidecar digest mismatch")
        mapping = "0:s:0"
    source_before = _stat(source.stat())
    out = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-nofind_stream_info",
           "-codec_whitelist", "srt,subrip,ass,ssa,webvtt,mov_text,text",
           "-vn","-an","-dn","-protocol_whitelist","file,pipe","-i",str(source),
           "-map",mapping,"-c:s","srt","-f","srt","pipe:1"],
           capture_output=True, timeout=180, check=True)
    require(_stat(media.stat()) == before and _stat(source.stat()) == source_before,
            "Media/reference changed during extraction")
    require(len(out.stdout) <= 16*1024*1024, "Reference exceeds extraction bound")
    return parse_srt(out.stdout.decode("utf-8-sig"), sdh=track["sdh"]), eligibility, hashlib.sha256(out.stdout).hexdigest()


def prepare(seal, expected, media, track, *, ffprobe, ffmpeg, anchors=None, allow_diagnostic=False,
            provenance_evidence=None):
    evaluation = verify_seal(seal, expected)
    eligibility = track_admission(track, evaluation["media_sha256"])
    require(eligibility != "diagnostic_only" or allow_diagnostic, "Unqualified reference requires diagnostic admission")
    if eligibility != "diagnostic_only":
        require(provenance_evidence is not None and sha_file(provenance_evidence)==track["provenance_evidence_sha256"],
                "Professional provenance evidence file identity not established")
    events, actual_eligibility, extraction_sha = extract_reference(media, track, ffprobe=ffprobe, ffmpeg=ffmpeg)
    require(eligibility == actual_eligibility, "Reference eligibility mismatch")
    fit = calibration(anchors)
    alignment = align(evaluation["cases"], events, fit)
    by_ref = {r["id"]: r for r in events}
    questions = []
    mapping = {}
    for c in evaluation["cases"]:
        owner = c["id"]
        info = alignment[owner]
        if info["status"] != "aligned":
            continue
        key = digest([expected, owner, extraction_sha])
        choices = [[r["original"] for r in c["rows"]], [r["proposal"] for r in c["rows"]]]
        reversed_order = int(key[-1],16) % 2 == 1
        if reversed_order:
            choices.reverse()
        questions.append({"case": key, "first": choices[0], "second": choices[1],
                          "reference": [by_ref[rid]["text"] for rid in info["reference_ids"]]})
        mapping[key] = {"owner": owner, "first_is": "proposal" if reversed_order else "original"}
    return {"schema": SCHEMA, "seal_sha256": expected, "eligibility": eligibility,
            "extraction_sha256": extraction_sha, "track_sha256": digest(track), "calibration": fit,
            "alignment": alignment, "questions": questions, "mapping": mapping}


def summarize(seal, expected, prepared, labels):
    evaluation = verify_seal(seal, expected)
    require(prepared.get("seal_sha256") == expected and labels.get("prepared_sha256") == digest(prepared),
            "Unbound reference assessment")
    require(labels.get("assessor_kind") in ("human", "fixed_independent_model") and
            isinstance(labels.get("assessor_id"), str) and labels["assessor_id"].strip(),
            "Assessor identity required")
    require(labels.get("independent_of_comparator") is True, "Reference self-grading is not admitted")
    allowed = ("first", "second", "both_equivalent", "neither", "reference_divergent_or_condensed", "unalignable")
    require(isinstance(labels.get("labels"), dict) and set(labels["labels"]) <= set(prepared["mapping"]),
            "Invalid assessment keys")
    owners={c["id"] for c in evaluation["cases"]}
    require(set(prepared["alignment"])==owners, "Alignment denominator mismatch")
    mapped=set()
    for key,m in prepared["mapping"].items():
        owner=m["owner"]
        require(owner in owners and owner not in mapped and prepared["alignment"][owner]["status"]=="aligned"
                and m["first_is"] in ("original","proposal")
                and key==digest([expected,owner,prepared["extraction_sha256"]]), "Invalid blinded case binding")
        mapped.add(owner)
    by_owner = {}
    for key, label in labels["labels"].items():
        require(label in allowed, "Invalid reference classification")
        m = prepared["mapping"][key]
        if label in ("first","second"):
            choice = m["first_is"]
            if label == "second":
                choice = "original" if choice == "proposal" else "proposal"
            label = "agrees_" + choice
        by_owner[m["owner"]] = label
    counts = {}
    queue = set()
    for arm, values in evaluation["arms"].items():
        tally = Counter()
        for owner, result in values.items():
            align_status = prepared["alignment"][owner]["status"]
            label = by_owner.get(owner)
            if align_status != "aligned":
                tally[align_status] += 1
                continue
            if label is None:
                tally["unassessed"] += 1
                continue
            tally[label] += 1
            if result["status"] != "complete":
                tally["decision_incomplete"] += 1
                continue
            choice = result.get("selected_choice",result["choice"])
            base = evaluation["arms"]["A"][owner]
            flip = base["status"] == "complete" and choice != base.get("selected_choice",base["choice"])
            if flip:
                tally["flips_from_A"] += 1
            if label in ("agrees_original", "agrees_proposal"):
                agreement = label == "agrees_" + choice
                tally["agrees_selected" if agreement else "disagrees_selected"] += 1
                if flip:
                    tally["flip_agrees" if agreement else "flip_disagrees"] += 1
                if not agreement:
                    queue.add(owner)
            elif label in ("neither", "reference_divergent_or_condensed"):
                queue.add(owner)
        counts[arm] = dict(tally)
    return {"scope": "reference_agreement_not_source_relative_accuracy",
            "assessment_authority": "assessor_attestation_not_independently_verified",
            "eligibility": prepared["eligibility"], "assessor_kind": labels["assessor_kind"],
            "owner_count": len(evaluation["cases"]), "assessed": len(by_owner),
            "alignment": dict(Counter(v["status"] for v in prepared["alignment"].values())),
            "per_arm": counts, "prioritized_owner_ids": sorted(queue)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    seal = sub.add_parser("seal")
    seal.add_argument("--evaluation", required=True)
    seal.add_argument("--evaluation-sha256", required=True)
    seal.add_argument("--output", required=True)
    prep = sub.add_parser("prepare")
    for arg in ("seal","seal-sha256","media","track","ffprobe","ffmpeg","output","questions-output"):
        prep.add_argument("--"+arg, required=True)
    prep.add_argument("--anchors")
    prep.add_argument("--provenance-evidence")
    prep.add_argument("--allow-diagnostic", action="store_true")
    score = sub.add_parser("summarize")
    for arg in ("seal","seal-sha256","prepared","prepared-sha256","labels","output"):
        score.add_argument("--"+arg, required=True)
    a = p.parse_args(argv)
    if a.command == "seal":
        require(sha_file(a.evaluation) == a.evaluation_sha256, "Evaluation file digest mismatch")
        doc = freeze(read(a.evaluation))
        write_new(a.output, doc)
        print(json.dumps({"seal_sha256": digest(doc), "owners": len(doc["evaluation"]["cases"])}))
    elif a.command == "prepare":
        doc = prepare(read(a.seal), a.seal_sha256, a.media, read(a.track),
                      ffprobe=a.ffprobe, ffmpeg=a.ffmpeg,
                      anchors=read(a.anchors) if a.anchors else None, allow_diagnostic=a.allow_diagnostic,
                      provenance_evidence=a.provenance_evidence)
        write_new(a.output, doc)
        write_new(a.questions_output, {"prepared_sha256": digest(doc), "questions": doc["questions"]})
        print(json.dumps({"prepared_sha256":digest(doc), "eligibility":doc["eligibility"],
                          "alignment":dict(Counter(v["status"] for v in doc["alignment"].values()))}))
    else:
        prepared = read(a.prepared)
        require(digest(prepared)==a.prepared_sha256, "Prepared reference assessment digest mismatch")
        doc = summarize(read(a.seal), a.seal_sha256, prepared, read(a.labels))
        write_new(a.output, doc)
        print(json.dumps({k:v for k,v in doc.items() if k != "prioritized_owner_ids"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
