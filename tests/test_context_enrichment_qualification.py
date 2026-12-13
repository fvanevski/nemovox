"""P1 coverage admission, frozen canonical execution and negative boundaries."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import connected_units
from nvidia_transcribe.recording_context import RecordingContext, digest
from nvidia_transcribe.review_projection import replay_comparisons
from scripts.context_enrichment_admission import enrich
from scripts.qualify_context_enrichment import (
    comparison_kwargs, inspect_batch, preflight_case, select_cases, FrozenBatchClient)
from test_recording_review import Model, config, row, structured_term, run


def fixture(tmp_path, *, provider=False):
    # Real canonical request/receipt, synthetic semantic inputs. The remote
    # cited row is deliberately omitted from the ordinary bounded table.
    rows = [row(i, "甲"*70, "English "*15) for i in range(7)]
    rows[3] = row(3, "王来了。" + "甲"*120, "A ruler came. " + "word "*25)
    rows[4] = row(4, "请走。" + "甲"*65, "Please go. " + "word "*15)
    rows[0] = row(0, "王走了。" + "甲"*150, "The king left. " + "word "*20)
    target = [rows[3]["id"], rows[4]["id"]]
    cfg = config(context_max_bytes=1800, context_utterances_before=0,
                 context_utterances_after=0, batch_size=2, max_evidence_requests_per_batch=3 if provider else 0)
    def propose(t, p):
        if t["utterance_id"] == target[0]:
            return {"corrected_text": "The King arrived.",
                    "discourse_terms": [structured_term("王", "King", rows[0]["id"])]}
        return {"corrected_text": "Please leave."}
    path = tmp_path/"retained.json"
    class Provider:
        identity = {"fixture": True}
        telemetry = {}
        def caption_context(self, *args):
            return {"video_status": "no_video"}
        def collect(self, *args):
            raise AssertionError("unexpected acquisition")
    selected, report = run(rows, Model(propose), cfg=cfg, checkpoint_path=path,
                           target_utterance_ids=set(target),
                           evidence_provider=Provider() if provider else None)
    assert report["status"] == "completed", report["errors"]
    # Non-targets are independently bound primary units.
    connected_units.bind_selected_units(selected, connected_units.groups(selected),
        {r["id"] for r in selected if r["id"] not in target})
    contract = {"utterances": selected, "translation_review": report, "source_language": "zh"}
    checkpoint = json.loads(path.read_text())
    replay = replay_comparisons(contract, checkpoint)
    batch, = checkpoint["records"]
    item = {"language": "zh", "known_scored_ids": [], "parent_media_sha256": "a"*64,
            "contract_sha256": "b"*64, "exposure": "development_only"}
    bundle = inspect_batch(contract, checkpoint, replay, cfg, item, batch, context_limit=262144)
    return rows, cfg, item, contract, bundle


def test_real_canonical_coverage_and_zero_call_replay(tmp_path):
    rows, cfg, item, contract, bundle = fixture(tmp_path)
    case, _, _, _, control, treatment = bundle
    assert case["admission"]["status"] == "admitted"
    assert case["admission"]["added_ids"] == [rows[0]["id"]]
    assert case["admission"]["protected_owners"] == [rows[4]["id"]]
    assert control["messages"][0] == treatment["messages"][0]
    assert control["response_format"] == treatment["response_format"]
    before, after = [json.loads(x["messages"][-1]["content"]) for x in (control, treatment)]
    assert before.pop("recording_context") != after.pop("recording_context")
    assert before == after
    out = tmp_path/"preflight"
    out.mkdir(mode=0o700)
    preflight_case(contract, cfg, item, bundle, out)


@pytest.mark.parametrize("mode", ["disabled", "incompatible_route", "no_reference", "foreign_owner", "foreign_reference"])
def test_bypass_exact_request(tmp_path, mode):
    rows, cfg, _, _, bundle = fixture(tmp_path)
    case, _, _, _, control, _ = bundle
    nominations = case["nominations"]
    if mode == "no_reference":
        nominations = {}
    if mode == "foreign_owner":
        nominations = {"not-owned": [rows[0]["id"]]}
    if mode == "foreign_reference":
        nominations = {rows[3]["id"]: ["not-present"]}
    actual, receipt = enrich(control, rows, nominations,
        max_bytes=cfg.context_max_bytes, context_limit=262144,
        enabled=mode != "disabled",
        route="offline" if mode == "incompatible_route" else "ordinary_native_bilingual")
    assert actual == control and receipt["status"] != "admitted"
    assert receipt["original_sha256"] == receipt["effective_sha256"]


def test_capacity_no_fit_and_stale_source(tmp_path):
    rows, cfg, _, _, bundle = fixture(tmp_path)
    case, _, _, _, control, _ = bundle
    changed = deepcopy(rows)
    changed[0]["source_text"] = "王" + "甲"*5000
    actual, receipt = enrich(control, changed, case["nominations"],
        max_bytes=cfg.context_max_bytes, context_limit=262144)
    assert actual == control and receipt["status"] == "no_fit"
    changed = deepcopy(rows)
    changed[3]["source_text"] += "changed"
    with pytest.raises(ValueError, match="stale"):
        enrich(control, changed, case["nominations"],
               max_bytes=cfg.context_max_bytes, context_limit=262144)


def test_complete_or_already_exposed(tmp_path):
    rows, cfg, _, _, bundle = fixture(tmp_path)
    _, _, _, _, control, _ = bundle
    actual, receipt = enrich(control, rows, {rows[3]["id"]: [rows[4]["id"]]},
        max_bytes=cfg.context_max_bytes, context_limit=262144)
    assert actual == control and receipt["status"] == "complete_or_no_omitted_reference"


def test_frozen_client_denies_unexpected_or_repeated_calls(tmp_path):
    _, _, _, _, bundle = fixture(tmp_path)
    _, proposal, comparison, _, control, treatment = bundle
    client = FrozenBatchClient(proposal, treatment, comparison["response"])
    with pytest.raises(ValueError, match="unexpected"):
        client.complete(**control)
    assert client.violated and client.comparisons == 0


def test_selection_requires_three_disjoint_batches_two_families_and_protected():
    def case(family, uid, protected):
        return {"family": family, "contract_sha256": family+uid, "batch_key": uid,
                "targets": [uid], "admission": {"protected_owners": [uid] if protected else []}}
    a,b,c = case("a","1",True),case("a","2",False),case("b","3",False)
    assert select_cases([c,b,a]) == [a,b,c]
    assert select_cases([a,b,case("a","3",False)]) == []
    assert select_cases([case("a","1",False),b,c]) == []
    assert select_cases([a,case("a","1",False),c]) == []


def test_retained_non_acquiring_provider_and_atomic_scope(tmp_path):
    rows, cfg, item, contract, bundle = fixture(tmp_path, provider=True)
    out = tmp_path/"provider-preflight"
    out.mkdir(mode=0o700)
    preflight_case(contract, cfg, item, bundle, out)
    # A complete atomic keyed allocation must remain one owner.
    from nvidia_transcribe.review_execution import keyed_schema, comparison_ownership
    from nvidia_transcribe.semantic_context import text_digest
    case, _, _, _, control, _ = bundle
    atomic = deepcopy(control)
    payload = json.loads(atomic["messages"][-1]["content"])
    members = case["targets"]
    owner = "passage:" + text_digest(json.dumps(members))
    aliases, schema = keyed_schema([owner])
    constituents = [r for block in payload["ordered_passage"] for r in block["constituents"]]
    payload["ordered_passage"] = [{"key": next(iter(aliases)), "atomic": True,
                                   "constituents": constituents}]
    atomic["response_format"]["schema"] = schema
    atomic["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    effective, receipt = enrich(atomic, rows, {owner: [rows[0]["id"]]},
        max_bytes=cfg.context_max_bytes, context_limit=262144)
    assert receipt["status"] == "admitted"
    assert comparison_ownership(json.loads(effective["messages"][-1]["content"]), schema)[2] == {owner: members}


def test_tampered_retained_snapshot_or_response_is_not_dispatched(tmp_path):
    _, cfg, item, contract, bundle = fixture(tmp_path)
    case, proposal, comparison, snapshot, control, treatment = bundle
    bad = deepcopy(proposal)
    bad["messages"][0]["content"] += "changed"
    out = tmp_path/"tampered"
    out.mkdir(mode=0o700)
    with pytest.raises(ValueError, match="reconstruction_or_execution"):
        preflight_case(contract, cfg, item, (case, bad, comparison, snapshot, control, treatment), out)
