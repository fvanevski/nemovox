"""Conservative, allocation-local supplementary evidence admission.

A terminal acquisition is not proof that its requested modality yielded useful
content. Keep all actual receipts, including incidental scene observations.
This policy does not resolve source uncertainty or select a translation.
"""
from nvidia_transcribe import connected_units
from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION
from nvidia_transcribe.review_execution import visual_digest

POLICY = "proportional-evidence-reconsideration/v1"
ROW_KEY = "translation_review_caption_reconsideration"
REPORT_KEY = "caption_reconsideration"
ENTRY_KEY = "caption_reconsideration"
INCOMPATIBLE = (
    "supplement_request_sha256", "initial_proposal", "caption_evidence_ids",
    "caption_observations_used", "supplement_error", "budget_limited_review",
)


def active(adaptive, provider):
    identity = getattr(provider, "identity", None)
    return adaptive is True and isinstance(identity, dict) and identity.get("available") is True


def capability_guidance(provider):
    identity = getattr(provider, "identity", {})
    if "acoustic_resource" not in identity:
        return ""
    if not identity["acoustic_resource"]:
        return " Acoustic acquisition is unavailable; do not nominate it."
    return (
        " Acoustic acquisition returns an alternative crop transcript and timing "
        "from the configured source recognizer, not independent acoustic truth. "
        "It does not report prosody, intonation, emphasis, emotion or speaker identity. "
        "Nominate acoustic only if an alternative lexical or timing observation "
        "could discriminate the material uncertainty; do not use it merely to "
        "ask for an interpretation of tone or delivery."
    )


def caption_disposition(ids, entries):
    """Only an entirely settled caption-only allocation with no visible literal.

    Any literal (including non-dialogue or wrong-language text), mixed
    modality, incomplete acquisition or malformed receipt defeats admission.
    Scene-only receipts are retained, not asserted irrelevant or absent.
    """
    if not ids or len(set(ids)) != len(ids):
        return None
    observations = []
    for uid in ids:
        item = entries[uid]
        nomination = item.get("evidence_request")
        obs = item.get("supplementary_observation")
        if not isinstance(nomination, dict):
            return None
        if nomination.get("kind") == "none":
            if obs is not None:
                return None
            continue
        request = {k: nomination.get(k) for k in ("kind", "reference_id", "question", "focus")}
        if (request["kind"] != "visual" or request["focus"] != CAPTION_FOCUS
                or request["question"] != CAPTION_QUESTION
                or not isinstance(request["reference_id"], str)
                or not request["reference_id"] or not isinstance(obs, dict)
                or obs.get("target_id") != uid or obs.get("request") != request
                or obs.get("kind") != "visual" or obs.get("status") != "observed"
                or obs.get("focus") != CAPTION_FOCUS or obs.get("visible_text") != []
                or not isinstance(obs.get("frames"), list) or not obs["frames"]
                or not isinstance(obs.get("observations"), list)
                or not (obs["observations"] or obs.get("caption_absent_frame_ids"))):
            return None
        sha = obs.get("observation_sha256")
        if not isinstance(sha, str) or len(sha) != 64 or sha != visual_digest(obs):
            return None
        observations.append({"target_id": uid, "observation_sha256": sha})
    if not observations:
        return None
    return {"policy": POLICY, "disposition": "caption_literal_not_observed",
            "target_ids": list(ids), "observations": observations}


def validate_group(ids, entries, *, enabled):
    expected = caption_disposition(ids, entries) if enabled else None
    present = any(ENTRY_KEY in entries[uid] for uid in ids)
    done = all(entries[uid].get("supplement_done") is True for uid in ids)
    if present:
        if (expected is None or not done
                or any(entries[uid].get(ENTRY_KEY) != expected
                       or any(k in entries[uid] for k in INCOMPATIBLE) for uid in ids)):
            raise ValueError("Native progress caption reconsideration mismatch")
    elif expected is not None and done:
        raise ValueError("Native progress missing caption reconsideration disposition")


def report_markers(rows, report):
    """Bind projected markers to complete canonical ownership and actual receipts."""
    by_uid = {connected_units.uid(row): row for row in rows}
    marked = {uid: row[ROW_KEY] for uid, row in by_uid.items() if ROW_KEY in row}
    if REPORT_KEY not in report:
        if marked:
            raise ValueError("Missing caption reconsideration report")
        return {}
    value = report[REPORT_KEY]
    if (not isinstance(value, dict) or set(value) != {"policy", "groups", "unresolved_caption_requests"}
            or value["policy"] != POLICY or not isinstance(value["groups"], list)
            or (report.get("adaptive_semantics") or {}).get("mode") != "auto"):
        raise ValueError("Invalid caption reconsideration report")
    groups = [[connected_units.uid(rows[i]) for i in group] for group in connected_units.groups(rows)]
    bound = {}
    count = 0
    for marker in value["groups"]:
        if not isinstance(marker, dict) or marker.get("target_ids") not in groups:
            raise ValueError("Caption reconsideration ownership mismatch")
        ids = marker["target_ids"]
        entries = {uid: {"evidence_request": by_uid[uid].get("translation_review_evidence_assessment"),
                         "supplementary_observation": by_uid[uid].get("translation_review_evidence")}
                   for uid in ids}
        if (caption_disposition(ids, entries) != marker
                or any(uid in bound or marked.get(uid) != marker
                       or "translation_review_supplement_request_sha256" in by_uid[uid]
                       or "translation_review_initial_proposal" in by_uid[uid]
                       for uid in ids)):
            raise ValueError("Caption reconsideration receipt mismatch")
        count += len(marker["observations"])
        bound.update({uid: marker for uid in ids})
    if marked != bound or type(value["unresolved_caption_requests"]) is not int or value["unresolved_caption_requests"] != count:
        raise ValueError("Caption reconsideration report projection mismatch")
    return bound
