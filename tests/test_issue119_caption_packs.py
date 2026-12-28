"""Issue #119: trigger-gated packed caption reads under the per-batch acquisition budget."""
from copy import deepcopy
import json

import pytest

from test_recording_review import row, config, Model, run, visual_fixture, FixtureVision

from nvidia_transcribe.caption_context import CAPTION_QUESTION
from nvidia_transcribe.review_evidence import caption_pack_chunks, caption_pack_seeks, caption_pack_context


def caption_request(uid):
    return {"kind": "visual", "reference_id": uid, "question": CAPTION_QUESTION,
            "focus": "caption", "reason": "Garbled lyric."}


def rows_for(n):
    return [row(i, f"歌词{i}。", f"Lyric {i}.", start=1+10*i, end=3+10*i) for i in range(n)]


def nominate_all(cited=None):
    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            found = p["caption_literal_alternatives"][uid]
            if cited is not None:
                cited[uid] = [x["literal_text"] for x in found]
            return {"corrected_text": f"Read {uid}.", "caption_evidence_ids": [x["caption_id"] for x in found]}
        return {"corrected_text": f"Draft {uid}.", "evidence_request": caption_request(uid)}
    return propose


def test_pack_chunks_and_frame_shares_are_bounded():
    assert [len(p) for p in caption_pack_chunks(list("abc"), 6)] == [3]
    assert [len(p) for p in caption_pack_chunks(list("abcd"), 6)] == [2, 2]
    assert [len(p) for p in caption_pack_chunks(list("abcde"), 6)] == [3, 2]
    assert [len(p) for p in caption_pack_chunks(list("abcdefg"), 6)] == [3, 2, 2]
    assert [len(p) for p in caption_pack_chunks(list("abcd"), 8)] == [4]
    rows = {r["id"]: r for r in rows_for(3)}
    pack = caption_pack_context(rows, list(rows), 60)
    seeks = caption_pack_seeks(60, 6, pack)
    assert [len(x) for x in seeks] == [2, 2, 2]
    assert all(rows[u]["source_start"] <= t <= rows[u]["source_end"] for u, line in zip(rows, seeks) for t in line)
    two = caption_pack_context(rows, list(rows)[:2], 60)
    assert [len(x) for x in caption_pack_seeks(60, 7, two)] == [4, 3]
    assert caption_pack_context(rows, [list(rows)[1], list(rows)[0]], 60) is None
    assert caption_pack_context(rows, [list(rows)[0]], 60) is None


def test_trigger_not_fired_keeps_v6_single_reads(tmp_path, monkeypatch):
    rows = rows_for(3)
    vision = FixtureVision({"observations": [], "visible_text": [], "caption_absent_frame_ids": ["frame-1"]})
    out, report = run(rows, Model(nominate_all()), evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision),
                      checkpoint_path=tmp_path/"cp.json")
    assert report["status"] == "completed" and len(vision.calls) == 3
    assert all("caption_targets" not in json.loads(c["messages"][-1]["content"][0]["text"]) for c in vision.calls)
    assert all("caption_pack" not in r["translation_review_evidence"] for r in out)
    assert "caption_pack_requests" not in report["review_execution"]


def test_fired_trigger_packs_reads_with_per_line_attribution_and_replay(tmp_path, monkeypatch):
    from nvidia_transcribe.review_projection import replay_comparisons
    from nvidia_transcribe.review_execution import visual_digest
    rows = rows_for(5)
    ids = [r["id"] for r in rows]
    body = {"observations": [], "visible_text": [
        {"frame_ids": ["frame-1"], "literal_text": "甲", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""},
        {"frame_ids": ["frame-3"], "literal_text": "乙", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""},
        {"frame_ids": ["frame-5", "frame-6"], "literal_text": "丙", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""},
        {"frame_ids": ["frame-2", "frame-3"], "literal_text": "跨", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""}]}
    vision = FixtureVision(body)
    cited = {}
    cp = tmp_path/"packed.json"
    out, report = run(rows, Model(nominate_all(cited)), evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision),
                      checkpoint_path=cp)
    assert report["status"] == "completed"
    # Five self-referencing caption nominations, three slots: two packed physical reads.
    assert len(vision.calls) == 2
    first = json.loads(vision.calls[0]["messages"][-1]["content"][0]["text"])
    assert first["reference_occurrence_id"] == ids[0]
    assert [t["occurrence_id"] for t in first["caption_targets"]] == ids[1:3]
    assert "3 separate occurrences" in vision.calls[0]["messages"][0]["content"]
    assert report["review_execution"]["caption_pack_requests"] == 2
    assert report["review_execution"]["caption_pack_lines"] == 5
    # Pack 1 (3 lines, 2 frames each): the spanning reading is withheld from every line.
    assert cited[ids[0]] == ["甲"] and cited[ids[1]] == ["乙"] and cited[ids[2]] == ["丙"]
    # Pack 2 (2 lines, 3 frames each): frames 1-3 belong to the first line.
    assert sorted(cited[ids[3]]) == sorted(["甲", "乙", "跨"]) and cited[ids[4]] == ["丙"]
    receipts = [r["translation_review_evidence"] for r in out]
    assert [r["caption_pack"]["unattributed_count"] for r in receipts] == [1, 1, 1, 0, 0]
    assert all(v["reference_occurrence_id"] == r["target_id"] for r in receipts for v in r["visible_text"])
    assert len({r["caption_pack"]["physical_receipt_sha256"] for r in receipts[:3]}) == 1
    replay_comparisons({"utterances": out, "translation_review": report, "source_language": "zh"}, json.loads(cp.read_text()))
    forged = deepcopy(out)
    observed = forged[1]["translation_review_evidence"]
    observed["frames"][-1]["requested_seek_s"] = 12.9
    observed["observation_sha256"] = visual_digest(observed)
    with pytest.raises(ValueError, match="caption pack frame geometry"):
        replay_comparisons({"utterances": forged, "translation_review": report, "source_language": "zh"}, json.loads(cp.read_text()))
    forbidden = FixtureVision(error=AssertionError("unexpected reacquisition"))
    again, resumed = run(rows, Model(lambda *_: pytest.fail("unexpected model call")),
                         evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, forbidden), checkpoint_path=cp)
    assert again == out and resumed["api_calls"] == 0 and not forbidden.calls


def test_pack_line_without_own_evidence_is_a_terminal_limitation(tmp_path, monkeypatch):
    rows = rows_for(4)
    body = {"observations": [], "visible_text": [
        {"frame_ids": ["frame-1"], "literal_text": "甲", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""}]}
    provider = visual_fixture(tmp_path, monkeypatch, rows, FixtureVision(body))
    ids = [r["id"] for r in rows][:2]
    first, second = provider.collect_caption_pack(ids, [{k: v for k, v in caption_request(u).items() if k != "reason"} for u in ids])
    assert first["status"] == "observed" and [v["literal_text"] for v in first["visible_text"]] == ["甲"]
    # Inspected but unattributable: never relabelled observed, never retried.
    assert second["status"] == "caption_pack_unattributed" and second["target_id"] == ids[1]
    assert "visible_text" not in second and "frames" not in second
    assert second["caption_pack"]["position"] == 1
    assert second["caption_pack"]["physical_receipt_sha256"] == first["caption_pack"]["physical_receipt_sha256"]
    with pytest.raises(ValueError, match="Invalid caption pack"):
        provider.collect_caption_pack(ids, [{"kind": "visual", "reference_id": ids[1], "question": CAPTION_QUESTION,
                                             "focus": "caption"}] * 2)


def test_unattributed_pack_line_is_still_reviewed_not_deferred(tmp_path, monkeypatch):
    rows = rows_for(4)
    ids = [r["id"] for r in rows]
    # Two packs of two lines; only each pack's first line has readable writing.
    vision = FixtureVision({"observations": [], "visible_text": [
        {"frame_ids": ["frame-1"], "literal_text": "甲", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""}]})
    cited = {}
    cp = tmp_path/"unattributed.json"
    out, report = run(rows, Model(nominate_all(cited)), evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision),
                      checkpoint_path=cp)
    assert report["status"] == "completed" and len(vision.calls) == 2
    statuses = [r["translation_review_evidence"]["status"] for r in out]
    assert statuses == ["observed", "caption_pack_unattributed", "observed", "caption_pack_unattributed"]
    assert report["supplementary_proposal_errors"] == []
    assert all("translation_review_evidence_error" not in r for r in out)
    assert all(r["translation_review_status"] != "review_deferred_evidence_preserved_machine_translation" for r in out)
    # The unattributed lines keep their ordinary (initial) proposal through review.
    assert [(out[i]["translated_text"], out[i]["translation_review_status"]) for i in (1, 3)] == [
        (f"Draft {ids[1]}.", "corrected"), (f"Draft {ids[3]}.", "corrected")]
    assert all(out[i]["translation_comparative_review"]["choice"] == "proposal" for i in (1, 3))
    assert cited == {ids[0]: ["甲"], ids[2]: ["甲"]}
    forbidden = FixtureVision(error=AssertionError("unexpected reacquisition"))
    again, resumed = run(rows, Model(lambda *_: pytest.fail("unexpected model call")),
                         evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, forbidden), checkpoint_path=cp)
    assert again == out and resumed["api_calls"] == 0 and not forbidden.calls


def test_other_nominations_share_the_budget_with_packs(tmp_path, monkeypatch):
    rows = rows_for(5)
    ids = [r["id"] for r in rows]
    vision = FixtureVision({"observations": [], "visible_text": [], "caption_absent_frame_ids": ["frame-1", "frame-4"]})
    def propose(t, p):
        uid = t["utterance_id"]
        if "supplementary_observations" in p:
            return {"corrected_text": f"Read {uid}."}
        if uid == ids[0]:
            return {"corrected_text": "Draft.", "evidence_request": {"kind": "visual", "reference_id": uid,
                    "question": "Who is speaking here?", "focus": "scene", "reason": "Addressee."}}
        return {"corrected_text": "Draft.", "evidence_request": caption_request(uid)}
    out, report = run(rows, Model(propose), evidence_provider=visual_fixture(tmp_path, monkeypatch, rows, vision),
                      checkpoint_path=tmp_path/"mixed.json")
    # Four caption lines exceed three slots: one scene read plus two packs of two.
    assert report["status"] == "completed" and len(vision.calls) == 3
    statuses = [r["translation_review_evidence"].get("status") for r in out]
    assert "batch_budget_exhausted" not in statuses
    assert ["caption_pack" in r["translation_review_evidence"] for r in out] == [False, True, True, True, True]


def test_pack_from_media_changed_during_the_read_is_refused(tmp_path, monkeypatch):
    rows = rows_for(4)
    provider = visual_fixture(tmp_path, monkeypatch, rows, FixtureVision({"observations": [], "visible_text": [
        {"frame_ids": ["frame-1"], "literal_text": "甲", "text_kind": "dialogue_caption", "language": "zh", "uncertainty": ""}]}))
    real = provider._visual
    def read_then_change(*args, **kwargs):
        result = real(*args, **kwargs)
        provider.path.write_bytes(b"other media")
        return result
    monkeypatch.setattr(provider, "_visual", read_then_change)
    ids = [r["id"] for r in rows][:2]
    with pytest.raises(ValueError, match="changed during acquisition"):
        provider.collect_caption_pack(ids, [{k: v for k, v in caption_request(u).items() if k != "reason"} for u in ids])


def test_stream_choice_from_changed_media_is_refused(tmp_path, monkeypatch):
    from nvidia_transcribe import review_evidence
    provider = visual_fixture(tmp_path, monkeypatch, rows_for(1), FixtureVision())
    monkeypatch.setattr(review_evidence, "visual_stream_index",
                        lambda path, **kw: path.write_bytes(b"other media") and 0)
    with pytest.raises(ValueError, match="changed during visual inspection"):
        provider._visual_index()
