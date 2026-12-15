"""Issue #97 physical acceptance diagnostic for complete reconciled allocations.

Input snapshots must be produced by pressure_delivery.physical_snapshot.
This is evaluation, not an alternative production selection authority.
"""
from decimal import Decimal

FORMATS = ("ass", "srt")


def seconds(stamp):
    h, m, s = stamp.replace(",", ".").split(":")
    return Decimal(h)*3600 + Decimal(m)*60 + Decimal(s)


def merged_intervals(events):
    intervals = sorted((seconds(e["event"][0]), seconds(e["event"][1])) for e in events)
    out = []
    for lo, hi in intervals:
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def conflicts(events):
    return {c for e in events for c in e["conflicts"] if not c.startswith("high_reading_speed:")}


def allocation_gain(before, after, members):
    """Pair actual physical events without averaging away a dense fragment.

    A selected group may split/merge its own events, but it cannot borrow
    another owner's text, introduce nonpressure conflicts, extend into new
    display time, or remove/change another owner's physical event. Position
    changes are reported; a new lane/style/speaker is not admitted here.
    """
    owners = set(members)
    if not owners or len(owners) != len(members):
        raise ValueError("Expected complete distinct owned members")
    result = {}
    for fmt in FORMATS:
        a, b = before[fmt], after[fmt]
        ax = [e for e in a["events"] if owners.intersection(e["ids"])]
        bx = [e for e in b["events"] if owners.intersection(e["ids"])]
        reasons = []
        if not ax or not bx:
            reasons.append("no_complete_display")
        if any(not set(e["ids"]) <= owners for e in ax+bx):
            reasons.append("cross_allocation_event")
        if any({i for e in group for i in e["ids"]} != owners for group in (ax, bx)):
            reasons.append("incomplete_displayed_owners")
        if a["nondisplay"] != b["nondisplay"]:
            reasons.append("nondisplay_changed")
        if [e for e in a["events"] if not owners.intersection(e["ids"])] != [
                e for e in b["events"] if not owners.intersection(e["ids"])]:
            reasons.append("other_owner_geometry_or_text_changed")
        if conflicts(bx) - conflicts(ax):
            reasons.append("new_nonpressure_conflict")
        if {tuple(e["event"][2:5]) for e in bx} - {tuple(e["event"][2:5]) for e in ax}:
            reasons.append("new_lane_style_or_speaker")
        intervals = merged_intervals(ax)
        if any(not any(lo <= seconds(e["event"][0]) <= seconds(e["event"][1]) <= hi
                       for lo, hi in intervals) for e in bx):
            reasons.append("new_display_time")
        x = max((e["cps"] for e in ax), default=None)
        y = max((e["cps"] for e in bx), default=None)
        gain = (x is not None and y is not None and x > 25 and
                ((x-y)/x >= .15 or (y <= 25 and x-y >= 2)))
        worse = (x is not None and y is not None and y-x >= 2
                 and (y > 1.1*x or x <= 25 < y))
        result[fmt] = {"before_peak": x, "after_peak": y, "gain": gain,
                       "material_worsening": worse, "protected": not reasons,
                       "reasons": reasons, "before_events": ax, "after_events": bx,
                       "positions_changed": [e["event"][5] for e in ax] !=
                                            [e["event"][5] for e in bx]}
    return {"members": list(members), "formats": result,
            "physical_gain": any(x["gain"] for x in result.values())
                and all(x["protected"] and not x["material_worsening"] for x in result.values()),
            "scope": "physical only; independently supported communicative adequacy required"}
