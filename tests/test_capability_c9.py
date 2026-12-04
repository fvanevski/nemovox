from copy import deepcopy
import pytest
from scripts.capability_eval import digest
from scripts.capability_c9 import (MODELS, ATTEST, validate_review, truth, score_decision,
                                   aggregate, render, verify_release, contract)
from collections import Counter

def fixture():
    p={"batch":"fr-priority","direction":"fr-en","items":[{"id":"x","T1":"bonjour","T2":"bonjour",
        "alternatives":{"A":"<script>alert(1)</script>","B":"hi","C":"hello"}}]}
    d={"schema":"nemovox-c9-human-review/v1","batch":"fr-priority","packet_sha256":digest(p),
       "reviewer":"private-person","competence":"bilingual French and English",
       "attestations":dict.fromkeys(ATTEST,True),"rows":[{"id":"x","source_status":"assessable",
       "t1_status":"consistent","source_note":"","candidates":{
       "A":{"status":"material_error","error":"unsupported_specificity","note":"material added claim"},
       "B":{"status":"adequate","error":None,"note":""},
       "C":{"status":"adequate","error":None,"note":""}}}]}
    return p,d

def test_review_binding_and_human_attestation():
    p,d=fixture()
    assert validate_review(d,p)==d
    for change in ("digest","duplicate","attestation","unknown","error"):
        bad=deepcopy(d)
        if change=="digest":bad["packet_sha256"]="0"*64
        elif change=="duplicate":bad["rows"]*=2
        elif change=="attestation":bad["attestations"][ATTEST[0]]=False
        elif change=="unknown":bad["rows"][0]["source_status"]="underdetermined"
        else:bad["rows"][0]["candidates"]["A"]["error"]=None
        with pytest.raises(ValueError):validate_review(bad,p)

def test_unresolved_source_cannot_get_forced_gold():
    p,d=fixture()
    row=d["rows"][0]
    row.update(source_status="underdetermined",source_note="missing referent",candidates=None)
    validate_review(d,p)
    assert truth("underdetermined",{})=="ambiguous"
    assert truth("unassessable",{})=="abstain"
    assert truth("assessable",{MODELS[1]:"uncertain",MODELS[2]:"adequate"})=="abstain"
    assert truth("assessable",{MODELS[1]:"material_error",MODELS[2]:"adequate"})==MODELS[2]

def test_distinguish_harmful_choice_from_missing():
    c=Counter();rating={MODELS[1]:"material_error",MODELS[2]:"adequate"}
    score_decision(c,MODELS[2],MODELS[1],rating)
    assert c["selected_known_material_error"]==1 and c["missed_decisive"]==1
    score_decision(c,MODELS[2],"equivalent",rating)
    assert c["unsafe_equivalence"]==1
    score_decision(c,MODELS[2],None,rating)
    assert c["missing"]==1 and c["reviewed_pairs"]==3

def test_offline_html_escapes_candidate_text_and_no_key():
    p,d=fixture();page=render(p,"/* safe fixed script */")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>alert(1)</script>" not in page
    assert "connect-src 'none'" in page and "private-person" not in page
    assert all(m not in page for m in MODELS)

def test_no_review_is_not_zero_accuracy():
    p,d=fixture()
    mapping={"x":{"record_id":"original","batch":"fr-priority","labels":dict(zip(("A","B","C"),MODELS))}}
    result=aggregate({"fr-priority":p},mapping,{},{"requests":[]},{}, {})
    assert result["reviewed"]==0 and result["review_authority"]=="NOT_ASSESSED"
    assert result["groups"]["fr"]["all"]["source"]=={"not_reviewed":1}
    assert result["groups"]["fr"]["all"]["candidate_status"]==dict.fromkeys(MODELS,{})
    assert result["qualification"] is False

def test_exact_release():
    c=contract();code="a"*40
    r={"schema":"nemovox-issue59-c9-release/v1","code_sha":code,"contract_sha256":digest(c),
       "prior_plan_sha256":c["plan_sha256"]}
    verify_release(r,digest(r),code,c)
    with pytest.raises(ValueError):verify_release(r,"b"*64,code,c)
