import pytest

from scripts.audit_native_prefix import checkpoint_rows, compare, lcp, sha
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.recording_context import digest


def fixture(content, ident, *, session="s", corrupt=False):
    messages = [{"role": "system", "content": "same"},
                {"role": "user", "content": content}]
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    raw = wire_bytes(wire_body(messages, 512, 0, "none",
                               {"type": "json_schema", "schema": schema}, 0.0)[0])
    receipt = {"session_id": session, "server_instance_id": session,
               "native_request_id": ident, "max_tokens": 512,
               "thinking_budget_sent": 0, "reasoning_effort_sent": "none",
               "request_sha256": "0"*64 if corrupt else sha(raw), "cached_prompt_tokens": 0}
    request = {"stage": "comparison", "messages": messages, "schema": schema,
               "diagnostics": {"completion_attempts": [receipt]}}
    record = {"base_sha256": "base", "requests": {digest(request): request}}
    document = {"schema": "native-review-progress/v6",
                "records": {"base": {"record": record, "sha256": digest(record)}}}
    return document, raw


def test_digest_matched_geometry_and_no_token_inference():
    a, raw_a = fixture("你好", 1)
    b, raw_b = fixture("你好啊", 2)
    report = compare([*checkpoint_rows(a), *checkpoint_rows(b)])
    pair, = report["adjacent_pairs"]
    assert pair["wire_lcp_bytes"] == lcp(raw_a, raw_b)
    assert pair["field_lcp_bytes"]["system"] == len(wire_bytes("same"))
    assert pair["engine_token_lcp"] is None
    assert all(r["state"] == "digest_matched_reconstruction" for r in report["rows"])
    assert "你好" not in str(report)


def test_mismatch_missing_and_session_boundaries():
    a, _ = fixture("A", 1, corrupt=True)
    b, _ = fixture("B", 2)
    c, _ = fixture("C", 4)
    d, _ = fixture("D", 3, session="other")
    report = compare([*checkpoint_rows(a), *checkpoint_rows(b),
                      *checkpoint_rows(c), *checkpoint_rows(d)])
    pair, = report["adjacent_pairs"]
    assert pair["wire_lcp_bytes"] is None
    assert report["rows"][0]["state"] == "wire_reconstruction_unverified"
    assert report["rows"][0]["wire_bytes"] is None


def test_tamper_and_duplicate_rejected():
    doc, _ = fixture("A", 1)
    doc["records"]["base"]["sha256"] = "bad"
    with pytest.raises(ValueError, match="checkpoint_record_digest"):
        list(checkpoint_rows(doc))
    doc, _ = fixture("A", 1)
    rows = list(checkpoint_rows(doc))
    with pytest.raises(ValueError, match="duplicate_physical_identity"):
        compare(rows + rows)
