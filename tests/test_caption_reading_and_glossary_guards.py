from __future__ import annotations

from pathlib import Path

from nvidia_transcribe import series_glossary, term_consistency


def _caption_ev(literal: str) -> dict:
    return {
        "status": "observed",
        "visible_text": [{
            "text_kind": "dialogue_caption",
            "source_language_match": True,
            "literal_text": literal,
        }],
    }


def test_term_consistency_blocks_convergence_on_caption_contradicted_term() -> None:
    window = {
        "lines": [
            {"id": "u1", "source": "徐霄来了", "english": "Xu Xiao arrived.", "editable": True},
            {"id": "u2", "source": "徐霄走了", "english": "General Xu left.", "editable": True},
        ]
    }
    # Both u1 and u2 have observed caption reading '徐骁' contradicting ASR '徐霄'
    caps = {"u1": ["徐骁来了"], "u2": ["徐骁走了"]}
    edits, disp = term_consistency.admit(
        window,
        [{
            "source_term": "徐霄",
            "preferred": "Xu Xiao",
            "sense": "name",
            "revisions": [{"id": "u2", "english": "Xu Xiao left."}],
        }],
        caption_literals_by_id=caps,
    )
    assert edits == []
    assert disp[0]["rejected"] == [{"id": "u2", "reason": "contradicted_by_caption_reading"}]


def test_series_glossary_skips_contradicted_saves_same_reading_and_reports_stored(tmp_path: Path) -> None:
    identity = {"series": "Test Series", "key": "test-series", "source_language": "zh"}

    # Episode 1 stored the misheard spelling '徐霄' and a wrong term '妃子坟'
    ep1_contract = {
        "utterances": [
            {"id": "u1", "source_start": 10.0, "source_text": "徐霄来了", "translated_text": "Xu Xiao arrived."},
            {"id": "u2", "source_start": 100.0, "source_text": "打妃子坟", "translated_text": "Attack Feizi Tomb."},
        ],
        "translation_review": {
            "status": "completed",
            "discourse_terms": [
                {"source": "徐霄", "english": "Xu Xiao", "accepted_target_id": "u1",
                 "status": "advisory_translation_interpretation",
                 "interpretation": {"kind": "entity", "confidence": "supported", "sense": "general"}},
                {"source": "妃子坟", "english": "Feizi Tomb", "accepted_target_id": "u2",
                 "status": "advisory_translation_interpretation",
                 "interpretation": {"kind": "entity", "confidence": "supported", "sense": "tomb"}},
            ],
        },
    }
    series_glossary.harvest(identity, {"id": "ep1", "name": "Ep 1"}, ep1_contract, root=tmp_path)

    # Episode 2 has caption readings: '徐骁' (same reading as '徐霄') and '肥子坡' (contradicts '妃子坟')
    ep2_contract = {
        "utterances": [
            {
                "id": "e1", "source_start": 10.0, "source_text": "徐霄来了",
                "translated_text": "Xu Xiao arrived.",
                "translation_review_evidence": _caption_ev("徐骁来了"),
            },
            {
                "id": "e2", "source_start": 100.0, "source_text": "打妃子坟",
                "translated_text": "Attack Feizi Tomb.",
                "translation_review_evidence": _caption_ev("打肥子坡"),
            },
        ],
        "translation_review": {
            "status": "completed",
            "discourse_terms": [
                {"source": "徐霄", "english": "Xu Xiao", "accepted_target_id": "e1",
                 "status": "advisory_translation_interpretation",
                 "interpretation": {"kind": "entity", "confidence": "supported", "sense": "general"}},
                {"source": "妃子坟", "english": "Feizi Tomb", "accepted_target_id": "e2",
                 "status": "advisory_translation_interpretation",
                 "interpretation": {"kind": "entity", "confidence": "supported", "sense": "tomb"}},
            ],
        },
    }
    harvested = series_glossary.harvestable(ep2_contract)
    # '妃子坟' is contradicted by caption '打肥子坡' -> NOT saved
    # '徐霄' has same-reading caption spelling '徐骁' -> saved under '徐骁'!
    assert [t["source"] for t in harvested] == ["徐骁"]
    assert harvested[0]["english"] == "Xu Xiao"

    # Harvesting ep2 reports affected ep1 entries without rewriting ep1!
    receipt = series_glossary.harvest(identity, {"id": "ep2", "name": "Ep 2"}, ep2_contract, root=tmp_path)
    affected = receipt.get("affected_stored_terms") or []
    assert len(affected) == 2
    by_src = {a["source"]: a for a in affected}
    assert by_src["徐霄"]["reason"] == "same_reading_spelling_superseded"
    assert by_src["徐霄"]["supported_source"] == "徐骁"
    assert by_src["妃子坟"]["reason"] == "contradicted_by_caption_reading"

    # Verify ep1's stored terms were NOT rewritten automatically
    stored = series_glossary._load(series_glossary._path(identity, tmp_path), identity)
    ep1_sources = [t["source"] for t in stored["episodes"]["ep1"]["terms"]]
    assert ep1_sources == ["妃子坟", "徐霄"]
