"""Deterministic narrative-catalog authority and checkpoint boundaries."""
from copy import deepcopy
import json

import pytest

from nvidia_transcribe import narrative_context as nc
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import ReviewProgress
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig

MEDIA = "a" * 64


def rows():
    return [{"id": "a", "source_text": "La clé est sous le tapis.", "speaker_id": "s",
             "source_start": 0., "source_end": 1., "machine_translated_text": "PRIVATE_MT",
             "translated_text": "PRIVATE_PROPOSAL", "reference": "PRIVATE_REFERENCE"},
            {"id": "b", "source_text": "Elle a retrouvé la clé.", "source_start": 5.,
             "source_end": 6.}]


def answer(arcs):
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"arcs": arcs})}}]}


def arc():
    return {"meaning": "The key is hidden and recovered.", "function": "setup and callback",
            "citations": [{"id": "a", "quote": "sous le tapis"}, {"id": "b", "quote": "retrouvé"}]}


class Client:
    def __init__(self):
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return answer([arc()])


def test_source_only_and_exact_citations():
    view = nc.source_input(rows(), "fr", MEDIA)
    assert "PRIVATE" not in json.dumps(nc.request(view))
    result = nc.parse(view, answer([arc()]))
    assert len(result["arcs"]) == 1
    for cite in result["arcs"][0]["citations"]:
        row = next(r for r in view["rows"] if r["id"] == cite["id"])
        assert row["source"][cite["start"]:cite["end"]] == cite["quote"]
        assert digest(row) == cite["row_sha256"]
    assert result["arcs"][0]["status"] == nc.STATUS


@pytest.mark.parametrize("bad", ["foreign", "changed", "uncited", "duplicate"])
def test_invalid_arcs_unavailable(bad):
    view = nc.source_input(rows(), "fr", MEDIA)
    item = arc()
    if bad == "foreign":
        item["citations"][0]["id"] = "retired"
    elif bad == "changed":
        item["citations"][0]["quote"] = "sur le tapis"
    elif bad == "uncited":
        item["citations"] = []
    else:
        item["citations"].append(deepcopy(item["citations"][0]))
    result = nc.parse(view, answer([item]))
    assert result["arcs"] == [] and result["rejected_arcs"] == 1


def test_durable_catalog_and_cross_recording_rejection(tmp_path):
    path = tmp_path / "review.json"
    view = nc.source_input(rows(), "fr", MEDIA)
    client = Client()
    first = ReviewProgress(path, False)
    catalog, sha, _ = nc.acquire(client, first, view, {"runtime": "fake"})
    assert len(client.calls) == 1
    second = ReviewProgress(path, True)
    assert nc.acquire(client, second, view, {"runtime": "fake"}) == (catalog, sha, [])
    assert len(client.calls) == 1
    with pytest.raises(ValueError, match="Stale"):
        nc.acquire(client, second, nc.source_input(rows(), "fr", "b" * 64), {"runtime": "fake"})
    changed = rows()
    changed[0]["source_text"] = "changed"
    with pytest.raises(ValueError, match="Stale"):
        nc.acquire(client, second, nc.source_input(changed, "fr", MEDIA), {"runtime": "fake"})
    doc = json.loads(path.read_text())
    doc["narrative_catalog"]["record"]["catalog"]["arcs"][0]["meaning"] = "tampered"
    doc["narrative_catalog"]["sha256"] = digest(doc["narrative_catalog"]["record"])
    with pytest.raises(ValueError, match="receipt mismatch"):
        nc.acquire(client, _load(doc, path),
                   view, {"runtime": "fake"})


def _load(doc, path):
    path.write_text(json.dumps(doc))
    return ReviewProgress(path, True)


def test_pending_never_replayed(tmp_path):
    p = ReviewProgress(tmp_path / "review.json", False)
    p.narrative_catalog = {"status": "pending"}
    p.save()
    client = Client()
    with pytest.raises(ValueError, match="unresolved"):
        nc.acquire(client, ReviewProgress(p.path, True), nc.source_input(rows(), "fr", MEDIA), {})
    assert not client.calls


def test_owner_projection_and_disabled_identity():
    catalog = nc.parse(nc.source_input(rows(), "fr", MEDIA), answer([arc()]))
    payload = {"ordered_passage": [
        {"key": "k0", "atomic": True, "constituents": [{"utterance_id": "a"}, {"utterance_id": "b"}]},
        {"context_only": True, "row": {"utterance_id": "c"}}]}
    messages = [{"role": "system", "content": "strict findings"},
                {"role": "user", "content": json.dumps(payload)}]
    assert nc.condition(messages, None, None) is messages
    augmented = nc.condition(messages, catalog, "receipt")
    data = json.loads(augmented[-1]["content"])
    assert data.pop("narrative_context")["owned_arcs"] == {"k0": [catalog["arcs"][0]["arc_id"]]}
    assert data == payload
    nc.validate_projection(augmented, catalog, "receipt")
    tampered = json.loads(augmented[-1]["content"])
    tampered["narrative_context"]["owned_arcs"] = {}
    augmented[-1]["content"] = json.dumps(tampered)
    with pytest.raises(ValueError, match="projection"):
        nc.validate_projection(augmented, catalog, "receipt")


def test_config_admission():
    assert "narrative_context" not in SemanticProcessingConfig().as_dict()
    cfg = SemanticProcessingConfig.from_mapping({"narrative_context": "source"})
    assert cfg.active and cfg.as_dict()["narrative_context"] == "source"
    with pytest.raises(ValueError):
        cfg.validate_route(translator="specialist", review_profile="balanced", native=False)
    with pytest.raises(ValueError):
        SemanticProcessingConfig.from_mapping({"narrative_context": "source", "context_mode": "english"})

def test_canonical_native_catalog_integration_and_resume(tmp_path):
    from test_recording_review import Model, config, row
    from dataclasses import replace
    from nvidia_transcribe.translation_review import review_translated_utterances
    from nvidia_transcribe.review_projection import replay_comparisons
    data = [row(0, "La clé est sous le tapis.", "The key is on the mat."),
            row(1, "Elle a retrouvé la clé.", "She found the key.")]
    base = config(max_evidence_requests_per_batch=0)
    enabled = replace(base, semantic_processing=SemanticProcessingConfig(narrative_context="source"))

    class NarrativeModel(Model):
        def complete(self, *, messages, **kw):
            payload = json.loads(messages[-1]["content"])
            if payload.get("schema") == nc.SCHEMA:
                self.calls.append(payload)
                item = arc()
                for c, r in zip(item["citations"], data):
                    c["id"] = r["id"]
                return answer([item])
            return super().complete(messages=messages, **kw)

    # Fixed fixture outputs are independent of the model-visible payload.
    # Native source-first proposals deliberately withhold detailed target MT.
    proposals = {data[0]["id"]: "The key is under the mat.",
                 data[1]["id"]: "She found the key."}

    def propose(target, payload):
        assert "machine_translation" not in target
        return {"corrected_text": proposals[target["utterance_id"]]}

    def run(rows, client, *, cfg, **kw):
        return review_translated_utterances(rows, source_language="fr",
                                            config=cfg, text_client=client, **kw)

    control = Model(propose)
    a, report_a = run(data,control,cfg=base,checkpoint_path=tmp_path/"a.json")
    assert report_a["status"] == "completed", report_a["errors"]
    assert len(control.calls) == 2
    assert [r["translated_text"] for r in a] == list(proposals.values())
    explicit_off = Model(propose)
    a2, report_a2 = run(data,explicit_off,cfg=replace(base,semantic_processing=
             SemanticProcessingConfig.from_mapping({"narrative_context":"off"})),checkpoint_path=tmp_path/"a2.json")
    assert report_a2["status"] == "completed", report_a2["errors"]
    assert a == a2
    assert (tmp_path/"a.json").read_bytes() == (tmp_path/"a2.json").read_bytes()
    assert control.calls == explicit_off.calls
    active = NarrativeModel(propose)
    path = tmp_path/"b.json"
    b, report_b = run(data,active,cfg=enabled,checkpoint_path=path,recording_media_sha256=MEDIA)
    assert report_b["status"] == "completed", report_b["errors"]
    assert report_b["narrative_catalog"]["admitted_arcs"] == 1
    assert [r["translated_text"] for r in b] == list(proposals.values())
    for original, selected in zip(data, b, strict=True):
        assert all(original[k] == selected[k] for k in ("id", "source_text", "source_start",
                   "source_end", "speaker_id", "machine_translated_text"))
    assert len(active.calls) == len(control.calls)+1
    assert active.calls[1] == control.calls[0]
    comparable = deepcopy(active.calls[2])
    narrative = comparable.pop("narrative_context")
    assert len(narrative["arcs"]) == 1
    assert list(narrative["owned_arcs"].values()) == [[narrative["arcs"][0]["arc_id"]]]
    assert comparable == control.calls[1]
    before = path.read_bytes()
    contract = {"source": {"content_sha256": MEDIA}, "source_language": "fr",
                "utterances": b, "translation_review": report_b}
    replay = replay_comparisons(contract, json.loads(before))
    assert replay["decision_count"] == 1
    assert replay["decisions"][0]["owner"] == data[0]["id"]
    assert replay["decisions"][0]["replayed_choice"] == "proposal"
    second = NarrativeModel(propose)
    b2, report2 = run(data,second,cfg=enabled,checkpoint_path=path,recording_media_sha256=MEDIA)
    assert report2["status"] == "completed", report2["errors"]
    assert not second.calls and b2 == b and report2["api_calls"] == 0
    assert path.read_bytes() == before
    assert report2["narrative_catalog"] == report_b["narrative_catalog"]
