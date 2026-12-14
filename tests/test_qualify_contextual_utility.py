from pathlib import Path
from scripts import qualify_contextual_utility as q


def test_frozen_contrasts_and_protected_allocations():
    groups,keys=q.fixture_docs(Path(__file__).resolve().parents[1])
    assert len(groups)==16 and len(keys)==16
    for family in ("referent","scope","identity","restriction"):
        pos=next(g for g in groups if g["family"]==family and g["kind"]=="context_positive")
        neg=next(g for g in groups if g["family"]==family and g["kind"]=="context_negative")
        assert pos["rows"][1]==neg["rows"][1]
        assert pos["rows"][0]!=neg["rows"][0]
        assert keys[pos["id"]]["foil"]==keys[neg["id"]]["foil"]
        assert keys[pos["id"]]["foil_expected"]=="adequate"
        assert keys[neg["id"]]["foil_expected"]=="misleading"
    for g in groups:
        c,obs=q.authored(g)
        q.connected_units.validate_selected_units(c["utterances"],require_complete=True)
        assert q.presentation.admit_observations(obs,c["source"])==obs
        ctx=q.context(c,g["target"])
        assert set(ctx)=={"source_language","source","target_id","english_before","english_after"}
        assert len(ctx["english_before"])==1


def test_trial_preserves_source_and_neighbor():
    groups,keys=q.fixture_docs(Path(__file__).resolve().parents[1])
    g=next(x for x in groups if x["id"]=="refund")
    c,obs=q.authored(g);trial=q.text_trial(c,1,keys[g["id"]]["good"])
    assert trial["utterances"][0]==c["utterances"][0]
    assert trial["utterances"][2]==c["utterances"][2]
    assert q.q.immutable(trial["utterances"][1])==q.q.immutable(c["utterances"][1])
    assert trial["utterances"][1]["translated_text"]==keys[g["id"]]["good"]
    assert trial["utterances"][1]["machine_translated_text"]!=trial["utterances"][1]["translated_text"]


def test_physical_comparison_excludes_source_script_credit():
    assert not q.u.comparable_english("Take 山の札.","Take the mountain tag.")
    assert q.u.comparable_english("Take only the blue badge.","Take the blue badge.")


def test_new_trials_require_actual_selected_unit():
    import pytest
    groups,keys=q.fixture_docs(Path(__file__).resolve().parents[1])
    g=next(x for x in groups if x["id"]=="connected")
    c,_=q.authored(g)
    with pytest.raises(ValueError):
        q.text_trial(c,g["target"],"Turn back now.")
