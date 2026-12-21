"""Deterministic placement, geometry and reading-pressure inventory of one render.

Read-only. Inputs are a job output's ``subtitles.metadata.json`` (actual emitted
cue lineage for both formats), its presentation observations and, optionally,
the admitted source media. Nothing is re-rendered into the job.

For every displayed ASS cue it reports the emitted position and libass-measured
bounds, the occupancy group, the vertical region the canonical placement solver
used, and how much of that region was lost to caption candidates sampled far
from the cue in time ("nonlocal reservation": local-only region floor minus
the actual emitted bottom edge). With ``--media`` it extracts the
source frame at selected cue midpoints, measures lower-frame caption candidates
with the same detector placement uses (a *detector measurement*, not caption
truth), and reports clearance/collision in source pixels; ``--frames-dir``
additionally writes paired source and burned-in PNGs for visual inspection.

Reading pressure is computed for both emitted formats from the actual display
intervals. The per-cue output contains dialogue and is private diagnostic
material; the ``summary`` block contains counts only.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

from nvidia_transcribe.presentation import _regions, observe_frame
from nvidia_transcribe.subtitles import SubtitleConfig

SCHEMA = "nemovox-private-presentation-audit/v1"
CPS_THRESHOLDS = (18, 22, 25)


def _config(render_config):
    fields = SubtitleConfig.__dataclass_fields__
    values = {k: (tuple(v) if isinstance(v, list) else v)
              for k, v in (render_config or {}).items() if k in fields}
    return SubtitleConfig(**values)


def _displayed(lineage):
    return [c for c in lineage or [] if c.get("disposition") == "displayed"]


def _cps(cue):
    start, end = cue["display_interval"]
    return len(cue.get("text") or "") / (end - start) if end > start else math.inf


def pressure(lineage):
    cues = _displayed(lineage)
    values = sorted(_cps(c) for c in cues)
    durations = [c["display_interval"][1] - c["display_interval"][0] for c in cues]
    return {
        "cues": len(cues),
        **{f"over_{t}_cps": sum(v > t for v in values) for t in CPS_THRESHOLDS},
        "max_cps": round(values[-1], 1) if values else None,
        "p90_cps": round(values[int(.9 * (len(values) - 1))], 1) if values else None,
        "median_duration_s": round(statistics.median(durations), 2) if durations else None,
    }


def overlaps(lineage):
    """Display-interval overlaps between emitted cues of one format."""
    cues = sorted(_displayed(lineage), key=lambda c: c["display_interval"])
    pairs = 0
    for i, c in enumerate(cues):
        for n in cues[i + 1:]:
            if n["display_interval"][0] >= c["display_interval"][1]:
                break
            pairs += 1
    return pairs


def _groups(cues):
    group, end = [], -1.
    for c in sorted(cues, key=lambda c: c["display_interval"]):
        start, stop = c["display_interval"]
        if group and start >= end:
            yield group
            group = []
        end = max(end, stop) if group else stop
        group.append(c)
    if group:
        yield group


def _local_doc(doc, start, end, window_s):
    """Observation view retaining only samples taken near the group."""
    if not doc:
        return doc
    if window_s is None:
        count = max(len(doc.get("samples", [])), int(doc.get("requested_sample_count") or 0), 1)
        window_s = doc["duration_s"] / count
    samples = [s for s in doc.get("samples", [])
               if start - window_s <= s["time_s"] <= end + window_s]
    return {**doc, "samples": samples}


def placement(metadata, doc, *, window_s):
    cfg = _config(metadata.get("render_config"))
    presentation = metadata.get("presentation") or {}
    if presentation.get("play_res"):
        cfg = replace(cfg, play_res=tuple(presentation["play_res"]))
    width, height = cfg.play_res
    cues = [c for c in _displayed(metadata.get("cue_lineage")) if c.get("ass_bounds")]
    reserved = [{"time_s": s["time_s"], "band": b} for s in (doc or {}).get("samples", [])
                for b in s["caption_candidates"]]
    rows, lost = [], []
    for group in _groups(cues):
        start = min(c["display_interval"][0] for c in group)
        end = max(c["display_interval"][1] for c in group)
        need = max(c["ass_bounds"][3] for c in group) - min(c["ass_bounds"][1] for c in group)
        used_floor = max(c["ass_bounds"][3] for c in group)
        def fitting(view):
            regions, _ = _regions(cfg, view, start, end)
            return next((hi for lo, hi in regions if hi - lo >= need), None)
        top_local = fitting(_local_doc(doc, start, end, window_s))
        top_used = used_floor  # actual emitted bottom edge of the group
        # Pixels the group sits above where only nearby evidence would place it.
        nonlocal_px = max(0, (top_local or used_floor) - used_floor)
        for c in group:
            lost.append(nonlocal_px)
            x0, y0, x1, y1 = c["ass_bounds"]
            rows.append({
                "occurrence_id": c["occurrence_id"], "display_interval": c["display_interval"],
                "lane": c.get("lane"), "group_size": len(group), "text": c.get("text"),
                "ass_position": c.get("ass_position"), "ass_bounds": c["ass_bounds"],
                "bottom_fraction": round(y1 / height, 4),
                "region_floor_px": top_used, "local_region_floor_px": top_local,
                "nonlocal_reservation_px": nonlocal_px,
                "conflicts": [v for v in c.get("conflicts", []) if v.startswith("placement")]})
    bottoms = sorted(r["bottom_fraction"] for r in rows)
    summary = {
        "play_res": [width, height], "frame_size": (doc or {}).get("frame_size"),
        "active_picture": (doc or {}).get("active_picture"),
        "sampled_frames": len((doc or {}).get("samples", [])),
        "reserved_candidate_bands": len(reserved),
        "reserved_candidate_sample_times_s": sorted({r["time_s"] for r in reserved}),
        "placed_cues": len(rows),
        "median_bottom_fraction": bottoms[len(bottoms) // 2] if bottoms else None,
        "min_bottom_fraction": bottoms[0] if bottoms else None,
        "groups_over_one_cue": sum(1 for g in _groups(cues) if len(g) > 1),
        "cues_with_nonlocal_reservation": sum(v > 0 for v in lost),
        "median_nonlocal_reservation_px": statistics.median(lost) if lost else None,
        "window_s": window_s,
        "placement_conflicts": dict(Counter(v for r in rows for v in r["conflicts"])),
    }
    return summary, rows


def _frame(media, time_s, stream, width, height):
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-ss", f"{time_s:.3f}", "-i", str(media), "-map", f"0:{stream}",
         "-an", "-sn", "-dn", "-frames:v", "1",
         "-vf", f"scale={width}:{height},setsar=1,format=gray",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"], timeout=30)


def measure_frames(rows, doc, play_res, media, *, count, frames_dir=None, ass_path=None):
    """Detector-measured lower captions at cue midpoints vs emitted English bounds."""
    if not doc or not doc.get("frame_size"):
        return {"status": "no_frame_geometry"}, []
    fw, fh = doc["frame_size"]
    stream = doc.get("video_stream_index", 0)
    sw, sh = 480, max(32, round(480 * fh / fw))
    step = max(1, math.ceil(len(rows) / max(1, count)))
    chosen = rows[::step][:count]
    out = []
    for r in chosen:
        mid = sum(r["display_interval"]) / 2
        obs = observe_frame(_frame(media, mid, stream, sw, sh), sw, sh)
        scale_y = fh / play_res[1]
        english_top = r["ass_bounds"][1] * scale_y
        english_bottom = r["ass_bounds"][3] * scale_y
        bands = [[b[1] * fh, b[3] * fh] for b in obs["caption_candidates"]]
        below = [b for b in bands if b[0] >= english_bottom - 1]
        hit = [b for b in bands if b[0] < english_bottom and b[1] > english_top]
        item = {"occurrence_id": r["occurrence_id"], "time_s": round(mid, 3),
                "english_source_px": [round(english_top, 1), round(english_bottom, 1)],
                "detected_bands_source_px": [[round(a, 1), round(b, 1)] for a, b in bands],
                "clearance_px": round(min(b[0] for b in below) - english_bottom, 1) if below else None,
                "collision": bool(hit)}
        if frames_dir:
            frames_dir.mkdir(parents=True, exist_ok=True)
            stem = frames_dir / r["occurrence_id"]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{mid:.3f}", "-copyts", "-i", str(media),
                            "-frames:v", "1", f"{stem}.source.png"], check=True, timeout=60)
            if ass_path:
                escaped = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{mid:.3f}", "-copyts", "-i", str(media),
                                "-vf", f"subtitles='{escaped}'", "-frames:v", "1", f"{stem}.ass.png"],
                               check=True, timeout=60)
            item["frames"] = stem.name
        out.append(item)
    clear = [i["clearance_px"] for i in out if i["clearance_px"] is not None]
    return {"status": "measured", "detector": "observe_frame (candidate detector, not caption truth)",
            "frames": len(out), "frames_with_detected_band": sum(bool(i["detected_bands_source_px"]) for i in out),
            "collisions": sum(i["collision"] for i in out),
            "median_clearance_px": statistics.median(clear) if clear else None,
            "max_clearance_px": max(clear) if clear else None}, out


def audit(output_dir, *, media=None, frames=0, frames_dir=None, window_s=None):
    output_dir = Path(output_dir)
    metadata = json.loads((output_dir / "subtitles.metadata.json").read_text())
    obs_path = output_dir / "presentation.observations.json"
    doc = json.loads(obs_path.read_text()) if obs_path.exists() else None
    summary, rows = placement(metadata, doc, window_s=window_s)
    result = {
        "schema": SCHEMA,
        "summary": {
            "placement": summary,
            "presentation_report": {k: v for k, v in (metadata.get("presentation") or {}).items()
                                    if k not in ("observations_sha256",)},
            "ass": {**pressure(metadata.get("cue_lineage")), "display_overlaps": overlaps(metadata.get("cue_lineage"))},
            "srt": {**pressure(metadata.get("srt_cue_lineage")), "display_overlaps": overlaps(metadata.get("srt_cue_lineage"))},
            "conflicts": dict(Counter(v.split(":")[0] for c in metadata.get("subtitle_conflicts") or []
                                      for v in c.get("conflicts", []))),
            "schedule_aware_dwell": {k: v for k, v in (metadata.get("schedule_aware_dwell") or {}).items()
                                     if k != "decisions"},
        },
        "cues": rows,
    }
    if media and frames:
        ass_path = (metadata.get("files") or {}).get("ass")
        result["summary"]["frames"], result["frames"] = measure_frames(
            rows, doc, summary["play_res"], media, count=frames,
            frames_dir=Path(frames_dir) if frames_dir else None,
            ass_path=ass_path if ass_path and Path(ass_path).exists() else None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output_dir")
    parser.add_argument("--media", help="admitted source media for frame measurement")
    parser.add_argument("--frames", type=int, default=0, help="cue midpoints to measure (evenly spaced)")
    parser.add_argument("--frames-dir", help="write paired source/burned PNGs here (private)")
    parser.add_argument("--window-s", type=float, default=None,
                        help="time window treated as local (default: one sampling spacing)")
    parser.add_argument("--out", help="write the full private audit JSON here")
    args = parser.parse_args(argv)
    result = audit(args.output_dir, media=args.media, frames=args.frames,
                   frames_dir=args.frames_dir, window_s=args.window_s)
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
