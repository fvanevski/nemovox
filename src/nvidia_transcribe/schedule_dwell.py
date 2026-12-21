"""Guarded minimax dwell on already scheduled, isolated coarse partitions,
and bounded lead-in for pressured cues."""
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import heapq
import math

# Deterministic work bounds, not reading-speed targets. A capped group retains
# the witnessed ordinary allocation; no extra acquisition or model work.
MAX_OWNER_TICKS = 12_000
MAX_JOB_TICKS = 250_000
MAX_OWNER_FRAGMENTS = 32
MAX_EXAMINED_GROUPS = 256

# A pressured cue may appear at most this long before its own onset, a fixed
# perceptual tolerance rather than a tuned value.
LEAD_IN_LIMIT_TICKS = 30
LEAD_IN = "display_lead_in:"
# Derived from emitted duration and text; recomputed whenever timing changes.
READING_HOLD = "display_reading_hold:"
PRESSURE_DERIVED = ("high_reading_speed:", LEAD_IN, READING_HOLD)


def lead_in_seconds(conflicts):
    """Lead-in recorded on an emitted cue, as exact decimal seconds."""
    return sum((Decimal(v[len(LEAD_IN):-1]) for v in conflicts if v.startswith(LEAD_IN)),
               Decimal(0))


def apply_lead_in(cues, cfg, *, windows=(), scene_boundaries=(), region_key=None):
    """Start a pressured cue earlier into free display time before it.

    One format's final displayed cues, after lanes, placement and dwell. Only
    a cue above target+4 CPS moves, by at most LEAD_IN_LIMIT_TICKS and only as
    far as needed to reach target+4 CPS. It never overlaps an earlier displayed
    cue, crosses a known scene boundary, starts before 0 or exceeds the maximum
    display. The lead interval must be covered by an observed onset window
    (no window, no lead-in), and a cue never starts before a shot change that
    window observed up to one frame after its onset. Raw and source bounds are
    untouched. With region_key (positioned
    ASS), the move is kept only when its occupancy group's caption region is
    unchanged, so the solved position remains valid. Returns moved count.
    """
    from nvidia_transcribe.presentation import _components
    warning = Fraction(str(cfg.target_cps)) + 4
    cap = math.floor(Fraction(str(cfg.max_display_s)) * 100)
    group_end = {}
    for group in _components(cues):
        end = max(c.end for c in group)
        for c in group:
            group_end[id(c)] = end
    moved = 0
    for cue in cues:
        start, end = round(cue.start * 100), round(cue.end * 100)
        if not cue.text or end <= start or Fraction(100 * len(cue.text), end - start) <= warning:
            continue
        free = max((round(o.end * 100) for o in cues if o is not cue and round(o.start * 100) < start),
                   default=0)
        need = math.ceil(Fraction(100 * len(cue.text)) / warning) - (end - start)
        lead = min(LEAD_IN_LIMIT_TICKS, need, start - free, start, cap - (end - start))
        new = start - lead
        for b in scene_boundaries:
            if new < b * 100 <= start:
                new = max(new, math.ceil(Fraction(str(b)) * 100))
        covering = [w for w in windows if w["window_s"][0] * 100 <= start <= w["window_s"][1] * 100]
        if not covering:
            continue
        w = min(covering, key=lambda w: w["window_s"][0])
        new = max(new, math.ceil(Fraction(str(w["window_s"][0])) * 100))
        for t in w["cuts_s"]:
            if t <= start / 100 + w["frame_interval_s"]:
                new = max(new, math.ceil(Fraction(str(t)) * 100))
        if new >= start:
            continue
        if region_key is not None and (region_key(new / 100, group_end[id(cue)])
                                       != region_key(start / 100, group_end[id(cue)])):
            continue
        cue.start = new / 100
        cue.conflicts = [v for v in cue.conflicts if not v.startswith(PRESSURE_DERIVED)]
        cue.conflicts.append(f"{LEAD_IN}{(start - new) / 100:.2f}s")
        cps = Fraction(100 * len(cue.text), end - new)
        if cps > warning:
            cue.conflicts.append(f"high_reading_speed:{float(cps):.1f}cps")
        moved += 1
    return moved


def optimal_ticks(weights, total, floors, caps):
    """Minimize the maximum exact rational character/tick rate at fixed dwell.

    At each extra tick, reduce the greatest reducible current rate; a capped
    rate cannot be reduced by any feasible allocation. Stable index tie-break.
    """
    if (not weights or not len(weights) == len(floors) == len(caps)
            or any(type(v) is not int or v <= 0 for v in (*weights, *floors, *caps))
            or type(total) is not int or any(f > c for f, c in zip(floors, caps))
            or not sum(floors) <= total <= sum(caps)):
        return None
    result = list(floors)
    heap = [(-Fraction(w, f), i) for i, (w, f, c) in
            enumerate(zip(weights, floors, caps)) if f < c]
    heapq.heapify(heap)
    for _ in range(total - sum(floors)):
        _, i = heapq.heappop(heap)
        result[i] += 1
        if result[i] < caps[i]:
            heapq.heappush(heap, (-Fraction(weights[i], result[i]), i))
    return result


def _ticks(value):
    return round(value * 100)


def _owners(cue):
    return cue.display_occurrence_ids or [cue.utterance_id]


def _groups(cues):
    result = defaultdict(list)
    for cue in cues:
        for owner in _owners(cue):
            result[owner].append(cue)
    for group in result.values():
        group.sort(key=lambda c: (c.start, c.display_order))
    return result


def _span(row):
    start, end = row.get("source_start"), row.get("source_end")
    if (type(start) in (float, int) and type(end) in (float, int)
            and math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        return (start, end)
    return None


def improve_schedule(utterances, original, ass, srt, excluded, cfg, *, region_key,
                     scene_boundaries=(), measurement_available=True):
    """Retiming only; native and initial estimated allocation bounds stay intact.

    Both already-final format schedules must witness the same exact owner text,
    contiguous physical horizon and isolation. Do not rerun placement or lanes;
    each proposal preserves the already-admitted region policy and occupancy.
    Mutate only start/end and the derived reading-pressure conflict after all
    guards pass for both formats. Returned diagnostics never imply source truth.
    """
    report = {"schema": "nemovox-schedule-aware-dwell/v1", "state": "evaluated",
              "decisions": [], "examined": 0, "allocated_ticks": 0,
              "budget_skipped": 0}
    if not measurement_available:
        report["state"] = "placement_measurement_unavailable"
        return report
    by_id = {str(r.get("utterance_id") or r.get("id") or f"utt-{i:04d}"): r
             for i, r in enumerate(utterances)}
    if len(by_id) != len(utterances):
        report["state"] = "ambiguous_owner_identity"
        return report
    initial, a_groups, s_groups = map(_groups, (original, ass, srt))
    excluded_ids = {uid for c in excluded for uid in _owners(c)}
    all_display = [*ass, *srt, *excluded]
    try:
        warning = Fraction(str(cfg.target_cps)) + 4
        cap = math.floor(Fraction(str(cfg.max_display_s)) * 100)
    except (ValueError, OverflowError):
        report["state"] = "invalid_reading_target"
        return report
    if warning <= 0 or cap <= 0:
        report["state"] = "invalid_reading_target"
        return report
    for uid, source in initial.items():
        if len(source) < 2:
            continue
        if report["examined"] >= MAX_EXAMINED_GROUPS:
            report["budget_skipped"] += 1
            continue
        report["examined"] += 1
        decision = {"owner": uid, "state": "ineligible"}
        report["decisions"].append(decision)
        row = by_id.get(uid)
        ac = _span(row) if row is not None else None
        if (ac is None or uid in excluded_ids or row.get("source_lineage")
                or (row.get("timestamp_provenance") or {}).get("timing_source") == "viewing_validation_overlay"
                or len(source) > MAX_OWNER_FRAGMENTS):
            decision["reason"] = "unsupported_owner_or_timing"
            continue
        groups = (a_groups.get(uid, []), s_groups.get(uid, []))
        if (any(len(group) != len(source) for group in groups)
                or any(c.utterance_id != uid or _owners(c) != [uid]
                       or len(c.unit_occurrence_ids) > 1 or c.display_text_segments
                       or c.unrenderable or c.overflow or not c.text
                       or c.display_allocation_basis != "coarse_event_text_partition"
                       or c.source_intervals != [ac] or c.lane != 0
                       or any(not (v.startswith("high_reading_speed:")
                                   or v == "display_clamped_before_next_cue") for v in c.conflicts)
                       for group in groups for c in group)
                or any([c.text for c in group] != [c.text for c in source] for group in groups)):
            decision["reason"] = "unsupported_partition_or_conflict"
            continue
        spans = [[(_ticks(c.start), _ticks(c.end)) for c in group] for group in groups]
        prior = spans[0]
        if (prior != spans[1] or any(e <= b for b, e in prior)
                or any(a[1] != b[0] for a, b in zip(prior, prior[1:]))):
            decision["reason"] = "different_or_discontinuous_format_schedule"
            continue
        start, end = prior[0][0], prior[-1][1]
        total = end - start
        if (start != _ticks(ac[0]) or end < _ticks(ac[1])
                or any(start / 100 < cut < end / 100 for cut in scene_boundaries)
                or any(other != uid and (span := _span(r)) is not None
                       and span[0] < end / 100 and span[1] > start / 100
                       for other, r in by_id.items())
                or any(_owners(c) != [uid] and _ticks(c.start) < end
                       and _ticks(c.end) > start for c in all_display)):
            decision["reason"] = "other_occupancy_or_scene_boundary"
            continue
        if total > MAX_OWNER_TICKS or report["allocated_ticks"] + total > MAX_JOB_TICKS:
            decision["reason"] = "work_bound"
            report["budget_skipped"] += 1
            continue
        weights = [len(c.text) for c in source]
        old = [e - b for b, e in prior]
        before = max(Fraction(100 * w, d) for w, d in zip(weights, old))
        decision.update(state="eligible", prior_ticks=old, prior_peak_cps=float(before))
        if before <= warning:
            decision["reason"] = "no_reading_pressure"
            continue
        floor = max(1, min(_ticks(cfg.min_display_s), min(old), total // len(old)))
        floors = [floor] * len(old)
        # Last fragment begins strictly within the native event, even when
        # the witnessed final display end contains discretionary padding.
        floors[-1] = max(floor, end - math.ceil(Fraction(str(ac[1])) * 100) + 1)
        for i, (w, d) in enumerate(zip(weights, old)):
            if Fraction(100 * w, d) <= warning:
                floors[i] = max(floors[i], math.ceil(Fraction(100 * w) / warning))
        report["allocated_ticks"] += total
        alloc = optimal_ticks(weights, total, floors, [cap] * len(old))
        if alloc is None:
            decision["reason"] = "no_feasible_allocation"
            continue
        after = max(Fraction(100 * w, d) for w, d in zip(weights, alloc))
        if before - after < 1 or any(Fraction(100 * w, b) <= warning < Fraction(100 * w, a)
                                     for w, b, a in zip(weights, old, alloc)):
            decision["reason"] = "no_guarded_material_peak_gain"
            continue
        cursor = start
        proposed = []
        for d in alloc:
            proposed.append((cursor / 100, (cursor + d) / 100))
            cursor += d
        if any(region_key(c.start, c.end) != region_key(b, e)
               for c, (b, e) in zip(groups[0], proposed)):
            decision["reason"] = "caption_region_policy_changed"
            continue
        for group in groups:
            for c, (b, e), w, d in zip(group, proposed, weights, alloc):
                c.start, c.end = b, e
                c.conflicts = [v for v in c.conflicts if not v.startswith("high_reading_speed:")]
                if Fraction(100 * w, d) > warning:
                    c.conflicts.append(f"high_reading_speed:{100 * w / d:.1f}cps")
        decision.update(state="applied", proposed_ticks=alloc, proposed_peak_cps=float(after))
    return report
