"""CPU-only comparison of emitted subtitles from a frozen selected contract.

Run from the source checkout under test using its explicit PYTHONPATH. This
script never opens media or an embedded subtitle track and never calls a model.
Full output and lineage are private; metrics.json contains no dialogue text.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import statistics
import math
import time
from collections import defaultdict
from unittest.mock import patch
from contextlib import ExitStack
from pathlib import Path

from nvidia_transcribe import subtitles, delivery_validation, connected_units


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seconds(value):
    h, m, s = value.replace(",", ".").split(":")
    whole, _, frac = s.partition(".")
    return (int(h)*3600 + int(m)*60 + int(whole))*1000 + int(frac.ljust(3,"0"))


def events(path, fmt):
    # Share the canonical physical-event parser, including literal backslashes.
    return [(seconds(s), seconds(e), style if fmt == "ass" else "SRT", len(text))
            for s, e, _, style, _, _, text in
            delivery_validation.physical_events(path.read_bytes(), fmt)]


def rate_distribution(rates, target):
    ordered = sorted(rates)
    return {"count": len(ordered),
            "above_target": sum(r > target for r in ordered),
            "above_warning": sum(r > target + 4 for r in ordered),
            "median": statistics.median(ordered) if ordered else None,
            "p95": ordered[math.ceil(.95 * len(ordered)) - 1] if ordered else None,
            "max": max(ordered, default=None)}


def metrics(rows, fmt, target=18.0):
    invalid = sum(end <= start for start, end, _, _ in rows)
    valid = [(s, e, lane, n) for s, e, lane, n in rows if e > s]
    durations = [e-s for s, e, _, _ in valid]
    rates = [1000*n/(e-s) for s, e, _, n in valid]
    points = sorted({v for s, e, _, _ in valid for v in (s, e)})
    peak_count = peak_chars = peak_rate = overlap_s = same_lane_s = 0
    pressure_s = 0
    for left, right in zip(points, points[1:]):
        active = [(s, e, lane, n) for s, e, lane, n in valid if s <= left < e]
        count = len(active)
        chars = sum(n for _, _, _, n in active)
        rate = sum(1000*n/(e-s) for s, e, _, n in active)
        peak_count = max(peak_count, count)
        peak_chars = max(peak_chars, chars)
        peak_rate = max(peak_rate, rate)
        if count > 1:
            overlap_s += right-left
        if count > len({lane for _, _, lane, _ in active}):
            same_lane_s += right-left
        if count > 1 and (chars > 100 or rate > 32.4):
            pressure_s += right-left
    return {
        "events": len(rows),
        "cps_distribution": rate_distribution(rates, target), "invalid_duration": invalid,
        "chronological": all(a[0] <= b[0] for a, b in zip(rows, rows[1:])),
        "above_20_cps": sum(1000*n > 20*(e-s) for s,e,_,n in valid),
        "above_22_cps": sum(1000*n > 22*(e-s) for s,e,_,n in valid),
        "median_duration_s": statistics.median(durations)/1000 if durations else None,
        "above_25_cps": sum(1000*n > 25*(e-s) for s,e,_,n in valid),
        "under_1s": sum(x < 1000 for x in durations),
        "under_1_2s": sum(x < 1200 for x in durations),
        "median_cps": statistics.median(rates) if rates else None,
        "max_cps": max(rates, default=None),
        "peak_simultaneous_events": peak_count,
        "peak_simultaneous_chars": peak_chars,
        "peak_sum_event_cps": peak_rate,
        "overlap_seconds": overlap_s/1000,
        "same_style_overlap_seconds": same_lane_s/1000 if fmt == "ass" else None,
        "high_simultaneous_pressure_seconds": pressure_s/1000,
    }


def lineage_metrics(lineage):
    displayed = [r for r in lineage if r["disposition"] == "displayed"
                 and r.get("display_interval") is not None]
    shifts = [r["display_interval"][0] - r["display_allocation_interval"][0]
              for r in displayed if r["display_allocation_interval"][0] is not None]
    constituent_shifts = [r["display_interval"][0] - r["effective_event_interval"][0]
                          for r in displayed if r.get("effective_event_interval")]
    return {
        "max_positive_constituent_onset_shift_s": max([0.,*constituent_shifts]),
        "max_negative_constituent_onset_shift_s": min([0.,*constituent_shifts]),
        "accounted_occurrences": len({r["occurrence_id"] for r in lineage}),
        "displayed_occurrences": len({r["occurrence_id"] for r in displayed}),
        "overflow_occurrences": len({r["occurrence_id"] for r in lineage
                                    if r["disposition"] == "overflow"}),
        "unrenderable_occurrences": len({r["occurrence_id"] for r in lineage
                                         if r["disposition"] == "unrenderable"}),
        "max_positive_allocation_onset_shift_s": max([0.0, *shifts]),
        "max_negative_allocation_onset_shift_s": min([0.0, *shifts]),
    }


def composition_metrics(path, fmt, lineage, contract, config):
    """Actual emitted owner exposure and overlap, not acoustic word timing.

    Grouped owner exposure shares a physical event's dwell; it is not a
    claim of independent per-owner reading time.
    """
    rows = {connected_units.uid(r): r for r in contract["utterances"]}
    by_event = defaultdict(list)
    owner_chars, owner_dwell, owner_peak = defaultdict(int), defaultdict(float), defaultdict(float)
    for item in lineage:
        if item["disposition"] != "displayed":
            continue
        by_event[item["display_event_id"]].append(item)
        uid = item["occurrence_id"]
        start, end = (round(v * 1000) for v in item["display_interval"])
        segments = item.get("display_text_segments")
        if segments:
            text = " ".join(s["text"] for s in segments if s["occurrence_id"] == uid)
        elif len(item["display_occurrence_ids"]) > 1:
            text = " ".join(delivery_validation.display_tokens(rows[uid]))
        else:
            text = item["text"]
        owner_chars[uid] += len(text)
        owner_dwell[uid] += end - start
        owner_peak[uid] = max(owner_peak[uid], 1000 * len(text) / (end - start))
    shown = sorted(by_event.values(), key=lambda group: (group[0]["display_interval"][0],
                                                         group[0]["display_event_id"]))
    pairs = {k: {"pairs": 0, "pair_seconds": 0.0}
             for k in ("same_owner", "concurrent_source", "sequential_or_subthreshold")}
    for i, left in enumerate(shown):
        ls, le = left[0]["display_interval"]
        for right in shown[i+1:]:
            rs, re_ = right[0]["display_interval"]
            if rs >= le:
                break
            overlap = min(le, re_) - max(ls, rs)
            if overlap <= 0:
                continue
            a, b = {r["occurrence_id"] for r in left}, {r["occurrence_id"] for r in right}
            kind = "same_owner" if a & b else "sequential_or_subthreshold"
            if not a & b:
                for l in left:
                    for r in right:
                        ia, ib = l.get("effective_event_interval"), r.get("effective_event_interval")
                        if ia and ib:
                            o = min(ia[1], ib[1]) - max(ia[0], ib[0])
                            shorter = min(ia[1]-ia[0], ib[1]-ib[0])
                            if o > 0 and shorter > 0 and o >= min(config.overlap_threshold_s, .5*shorter):
                                kind = "concurrent_source"
            pairs[kind]["pairs"] += 1
            pairs[kind]["pair_seconds"] += overlap
    # Fixed diagnostic vocabulary in both arms; count actual explicit breaks.
    weak = set("a an the my your his her its our their of to in on at for with from by into and or but because if although while when will would can could should must may might not".split())
    content = path.read_text(encoding="utf-8")
    if fmt == "ass":
        blocks = []
        for line in content.splitlines():
            if line.startswith("Dialogue: "):
                value = line[10:].split(",", 9)[9]
                value = re.sub(r"^\{\\an5\\pos\(\d+,\d+\)\}", "", value)
                value = re.sub(r"\\(\\|N|\{|\})", lambda m: "\n" if m[1] == "N" else m[1], value)
                blocks.append(value.splitlines())
    else:
        blocks = [block.splitlines()[2:] for block in re.split(r"\n\s*\n", content.strip()) if block]
    breaks = [line.split()[-1] for block in blocks for line in block[:-1] if line.split()]
    owners = {uid: {"characters": owner_chars[uid], "shared_display_seconds": owner_dwell[uid]/1000,
                    "exposure_cps": 1000 * owner_chars[uid]/owner_dwell[uid],
                    "peak_attributed_event_cps": owner_peak[uid]}
              for uid in owner_chars}
    cue_breaks = set()
    for left, right in zip(shown, shown[1:]):
        if ({r["occurrence_id"] for r in left} & {r["occurrence_id"] for r in right}
                and left[0]["text"].split()[-1].lstrip("\"'([{“‘").casefold() in weak):
            cue_breaks.add((left[0]["display_event_id"], right[0]["display_event_id"]))
    return {"weak_adjacent_same_owner_cue_breaks": len(cue_breaks),
            "owner_exposure_cps": rate_distribution([v["exposure_cps"] for v in owners.values()], config.target_cps),
            "owner_peak_cps": rate_distribution(list(owner_peak.values()), config.target_cps),
            "owners": owners, "overlap_pairs": pairs,
            "explicit_line_breaks": len(breaks),
            "weak_line_breaks": sum(w.lstrip("\"'([{“‘").casefold() in weak for w in breaks),
            "events_over_line_count": sum(len(block) > config.max_lines for block in blocks),
            "lines_over_character_count": sum(len(line) > config.max_chars for block in blocks for line in block)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True,
                        help="Authenticated SubtitleConfig JSON object")
    parser.add_argument("--observations", type=Path, help="Persisted recording-bound presentation observations")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode-stem", default="comparison", help="Original export stem for byte replay")
    parser.add_argument("--no-sequential-stacking", action="store_true",
                        help="Diagnostic control only: disable discretionary stacking in both formats")
    parser.add_argument("--no-connected-redistribution", action="store_true",
                        help="Diagnostic ablation: keep scheduler/style, retain original allocation")
    args = parser.parse_args()
    expected = args.repo.resolve() / "src/nvidia_transcribe/subtitles.py"
    if Path(subtitles.__file__).resolve() != expected:
        raise SystemExit("Wrong renderer import: " + str(subtitles.__file__))
    source_hash = digest(args.contract)
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    config = subtitles.SubtitleConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    args.output.mkdir()
    kwargs = ({"presentation_observations": json.loads(args.observations.read_text(encoding="utf-8"))}
              if args.observations else {})
    config_hash = digest(args.config)
    observations_hash = digest(args.observations) if args.observations else None
    original_scheduler = subtitles.assign_subtitle_lanes

    def control_scheduler(*pos, **kw):
        kw["allow_sequential_stacking"] = False
        return original_scheduler(*pos, **kw)

    def render_pair():
        return tuple(subtitles.render_subtitles(
            contract, output_dir=args.output / name, episode_stem=args.episode_stem,
            config=config, **kwargs) for name in ("first", "repeat"))

    started = time.perf_counter()
    with ExitStack() as stack:
        if args.no_sequential_stacking:
            stack.enter_context(patch.object(subtitles, "assign_subtitle_lanes", control_scheduler))
        if args.no_connected_redistribution:
            stack.enter_context(patch.object(subtitles, "_redistribute_connected_display",
                                             lambda cues, *args, **kwargs: cues))
        first, second = render_pair()
    render_wall_s = time.perf_counter() - started
    report = {"diagnostic_no_sequential_stacking": args.no_sequential_stacking,
              "diagnostic_no_connected_redistribution": args.no_connected_redistribution,
              "contract_sha256": source_hash, "renderer_sha256": digest(expected),
              "two_render_wall_s": render_wall_s, "inference_calls_requested": 0,
              "config": dataclasses.asdict(config), "config_sha256": digest(args.config),
              "stats": first["stats"], "presentation": first.get("presentation"),
              "observations_sha256": digest(args.observations) if args.observations else None, "formats": {},
              "ass_lineage": lineage_metrics(first["cue_lineage"]),
              "srt_lineage": (lineage_metrics(first["srt_cue_lineage"])
                              if "srt_cue_lineage" in first else None)}
    metadata = {"files": first["outputs"], "subtitles": first["stats"],
                "cue_lineage": first["cue_lineage"], "srt_cue_lineage": first["srt_cue_lineage"]}
    # Reconcile the same JSON representation as the offline and Studio readers.
    metadata = json.loads(json.dumps(metadata))
    inventory = delivery_validation.render_inventory(
        contract, metadata, {fmt: Path(path).read_bytes() for fmt, path in first["outputs"].items()},
        contract_sha256=source_hash)
    report["physical_reconciliation"] = {fmt: v["state"] for fmt, v in inventory["formats"].items()}
    private_composition = {}
    for fmt in ("ass", "srt"):
        first_path, repeat_path = Path(first["outputs"][fmt]), Path(second["outputs"][fmt])
        composition = composition_metrics(first_path, fmt, inventory["formats"][fmt]["lineage"], contract, config)
        private_composition[fmt] = composition.pop("owners")
        report["formats"][fmt] = {**metrics(events(first_path, fmt), fmt, config.target_cps), **composition,
                                  "sha256": digest(first_path),
                                  "repeat_sha256": digest(repeat_path),
                                  "byte_reproducible": first_path.read_bytes() == repeat_path.read_bytes()}
    report["input_unchanged"] = (source_hash == digest(args.contract)
                                 and config_hash == digest(args.config)
                                 and observations_hash == (digest(args.observations) if args.observations else None))
    report["lineage_reproducible"] = (
        first["cue_lineage"] == second["cue_lineage"]
        and first.get("srt_cue_lineage") == second.get("srt_cue_lineage"))
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "private-composition.json").write_text(json.dumps(private_composition, indent=2) + "\n")
    (args.output / "private-lineage.json").write_text(
        json.dumps({"ass": first["cue_lineage"], "srt": first.get("srt_cue_lineage"),
                    "conflicts": first["conflicts"]}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not (report["input_unchanged"] and report["lineage_reproducible"]
            and all(f["byte_reproducible"] and f["invalid_duration"] == 0
                    for f in report["formats"].values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
