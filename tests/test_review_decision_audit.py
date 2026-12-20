"""Issue #120 B1: receipt-held allocation and decision-path reconstruction."""
import json

from test_recording_review import row, Model, run

from scripts.review_decision_audit import reconstruct


def test_reconstruction_lists_only_actual_allocations_and_delivery(tmp_path):
    rows = [row(0, "他走了。", "He walked."), row(1, "我们走吧。", "Let us go.")]
    def propose(t, p):
        return {"corrected_text": "He left." if t["utterance_id"] == "event-00000" else "Let us go."}
    cp = tmp_path / "cp.json"
    out, report = run(rows, Model(propose), checkpoint_path=cp)
    contract = {"utterances": out, "translation_review": report, "source_language": "zh"}
    meta = {"cue_lineage": [{"occurrence_id": "event-00000", "disposition": "displayed", "text": "He left."}]}
    result = reconstruct(contract, json.loads(cp.read_text()), meta)
    assert result["schema"] == "nemovox-private-decision-path/v1"
    owner = next(o for o in result["owners"] if o["members"] == ["event-00000"])
    roles = {r: c["allocation"] for c in owner["candidates"] for r in c["roles"]}
    assert roles["primary"] == [{"id": "event-00000", "english": "He walked."}]
    assert roles["delivered_review_text"] == [{"id": "event-00000", "english": out[0]["translated_text"]}]
    # Deduplicated by complete allocation; no role is invented without a receipt.
    keys = [c["allocation_sha256"] for c in owner["candidates"]]
    assert len(keys) == len(set(keys))
    assert not any(r.startswith(("corrective_", "initial_proposal", "connected_unit")) for r in roles)
    assert owner["delivered"]["event-00000"]["ass"] == ["He left."]
    assert owner["comparison"]["choice"] in ("original", "proposal")
