"""Lexical selector guards and supported configuration combinations."""
from copy import deepcopy
import pytest
from nvidia_transcribe import lexical_evidence as le
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from scripts.qualify_issue80_lexical import fixtures, fixture_observations, target_entry


@pytest.mark.parametrize("source,caption,expected", [
    ("Ne prends pas le quart avant midi.", "Ne prends pas le car avant midi.", ("quart", "car")),
    ("Demain ils ont caché le seau sous la table puis sont partis.", "ils ont caché le sceau sous la table", ("seau","sceau")),
    ("他把小狗放在桌子上。", "他把小猫放在桌子上。", ("狗","猫")),
    ("Ils ont caché le seau sous la table.", "Ils ont caché le seau sous la table.", None),
    ("Ils ont caché le grand seau sous la table.", "Ils ont caché le seau sous la table.", None),
    ("Ils ont caché le seau sous la table puis ils ont caché le seau sous la table.", "ils ont caché le sceau sous la table", None),
    ("Ils ont caché le seau sous la table.", "Un récipient est caché.", None),
])
def test_unique_local_conflict(source,caption,expected):
    result=le.conflict(source,caption)
    if expected is None:
        assert result is None
    else:
        assert (result["source_literal"],result["caption_literal"])==expected
        assert source[slice(*result["source_span"])]==expected[0]
        assert caption[slice(*result["caption_span"])]==expected[1]


@pytest.mark.parametrize("mutation", ["wrong_owner","wrong_request","uncertain","absent","joint",
                                     "wrong_language","stale_digest","outside_event","duplicate_caption"])
def test_selector_abstains(mutation):
    contract, specs=fixtures()
    row=contract["utterances"][0]
    target=target_entry(row)
    obs=deepcopy(fixture_observations(contract,specs)[row["id"]])
    assert le.build(target,obs,[]) is not None
    cap=obs["visible_text"][0]
    if mutation=="wrong_owner": cap["related_occurrence_ids"]=["other"]
    elif mutation=="wrong_request": obs["request"]["reference_id"]="other"
    elif mutation=="uncertain": cap["uncertainty"]="illegible"
    elif mutation=="absent": obs["caption_absent_frame_ids"]=["frame-1"]
    elif mutation=="joint": target["connected_hypothesis"]={"id":"group"}
    elif mutation=="wrong_language": cap["source_language_match"]=False
    elif mutation=="stale_digest": obs["observation_sha256"]="0"*64
    elif mutation=="outside_event": obs["frames"][0]["requested_seek_s"]=10000
    elif mutation=="duplicate_caption": obs["visible_text"].append(deepcopy(cap))
    if mutation!="stale_digest":
        from nvidia_transcribe.recording_context import digest
        from nvidia_transcribe.review_execution import visual_digest
        for c in obs["visible_text"]:
            c["caption_id"]="visible-"+digest({"media":obs["provider"]["media_sha256"],
                       "record":{k:v for k,v in c.items() if k!="caption_id"}})
        obs["observation_sha256"]=visual_digest(obs)
    assert le.build(target,obs,[]) is None


def test_default_and_route():
    assert "lexical_evidence" not in SemanticProcessingConfig().as_dict()
    assert SemanticProcessingConfig.from_mapping({"lexical_evidence":"off"}).as_dict()==SemanticProcessingConfig().as_dict()
    for mode in ("linked","linked_masked"):
        cfg=SemanticProcessingConfig(lexical_evidence=mode,staged_selection=True,comparison_context="practical")
        cfg.validate_route(translator="specialist",review_profile="balanced",native=True,context_mode="bilingual")
        with pytest.raises(ValueError):
            cfg.validate_route(translator="specialist",review_profile="balanced",native=True,context_mode="english")
        with pytest.raises(ValueError):
            cfg.validate_route(translator="specialist",review_profile="balanced",native=False)
        with pytest.raises(ValueError):
            cfg.validate_route(translator="specialist",review_profile="off")
    with pytest.raises(ValueError):
        SemanticProcessingConfig(lexical_evidence="unrecognized")
    with pytest.raises(ValueError):
        SemanticProcessingConfig(lexical_evidence="linked_masked",proposal_source_projection="mask_targets")


def test_mask_proxy_and_retained_projection_tamper():
    contract,specs=fixtures()
    t=target_entry(contract["utterances"][0])
    initial={"context_before":[],"target_utterances":[t],"context_after":[],
             "recording_context":{"columns":["id","provisional_english"],
                 "dialogue":[[t["utterance_id"],t["machine_translation"]]]}}
    entry={"supplementary_observation":fixture_observations(contract,specs)[t["utterance_id"]],
           "corrected_text":t["machine_translation"]}
    assert le.plan("linked_masked",t,entry,initial)[1]
    assert not le.plan("linked",t,entry,initial)[1]
    assert not le.plan("linked_masked",t,{**entry,"corrected_text":"Another draft."},initial)[1]
    assert not le.plan("linked_masked",t,entry,{**initial,"operator_translation_examples":[{}]})[1]
    import json
    payload={**initial,"target_utterances":[{k:v for k,v in t.items() if k!="machine_translation"}],
             "initial_affected_proposals":[{"id":t["utterance_id"],"english":t["machine_translation"]}]}
    messages=[{"role":"system","content":"test"},{"role":"user","content":json.dumps(payload)}]
    assert le.apply(messages,"off",t,entry,initial) is messages
    actual=json.loads(le.apply(messages,"linked_masked",t,entry,initial)[-1]["content"])
    le.validate_supplement("linked_masked",t,entry,initial,actual)
    for altered in ("lexical_conflicts","initial_affected_proposals","recording_context"):
        changed=deepcopy(actual)
        changed[altered]=payload.get(altered,[])
        with pytest.raises(ValueError):
            le.validate_supplement("linked_masked",t,entry,initial,changed)
