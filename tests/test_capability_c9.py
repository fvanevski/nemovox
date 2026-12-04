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
    import re
    assert all(re.search(r"\b"+re.escape(m)+r"\b",page) is None for m in MODELS)

def test_no_review_is_not_zero_accuracy():
    p,d=fixture()
    mapping={"x":{"record_id":"original","batch":"fr-priority","labels":dict(zip(("A","B","C"),MODELS))}}
    result=aggregate({"fr-priority":p},mapping,{},{"requests":[]},{}, {})
    assert result["reviewed"]==0 and result["review_authority"]=="NOT_ASSESSED"
    assert result["groups"]["fr"]["all"]["source"]=={"not_reviewed":1}
    assert result["groups"]["fr"]["all"]["candidate_status"]=={m:{"not_reviewed":1} for m in MODELS}
    assert result["qualification"] is False

def test_exact_release():
    c=contract();code="a"*40
    r={"schema":"nemovox-issue59-c9-release/v1","code_sha":code,"contract_sha256":digest(c),
       "prior_plan_sha256":c["plan_sha256"]}
    verify_release(r,digest(r),code,c)
    with pytest.raises(ValueError):verify_release(r,"b"*64,code,c)


def test_missing_t1_is_not_verified():
    p,d=fixture()
    p["items"][0]["T1"]=None
    d["packet_sha256"]=digest(p)
    with pytest.raises(ValueError,match="missing_t1_not_verified"):
        validate_review(d,p)
    d["rows"][0]["t1_status"]="unverifiable"
    validate_review(d,p)

def test_aggregate_matched_gains_and_harm_without_exporting_private_rationale():
    import json
    p,d=fixture()
    mapping={"x":{"record_id":"original","batch":"fr-priority",
                  "labels":{"A":"riva","B":MODELS[1],"C":MODELS[2]}}}
    # Riva and Hy materially wrong, PLaMo adequate. Reasoners differ.
    d["rows"][0]["candidates"]["B"]={"status":"material_error","error":"omission","note":"private rationale"}
    item={"id":"pair","kind":"natural","request":{"owners":[{"id":"original"}]},
          "mapping":{"A":MODELS[1],"B":MODELS[2]}}
    choice=lambda v:{"state":"succeeded","receipt":{"result":{"choice":v}}}
    score=lambda v:{"state":"succeeded","receipt":{"result":{"score":v}}}
    result=aggregate({"fr-priority":p},mapping,{"fr-priority":d},{"requests":[item]},
        {"ninfer":{"pair":choice("A")},"basalt":{"pair":choice("B")}},
        {"pair-A":score(1),"pair-B":score(2)})
    g=result["groups"]["fr"]["priority"]
    assert g["paired_vs_riva"][MODELS[2]]["gain_vs_riva"]==1
    assert g["paired_vs_riva"][MODELS[1]]["both_material_error"]==1
    assert g["pair_diagnostics"]["ninfer"]["selected_known_material_error"]==1
    assert g["pair_diagnostics"]["basalt"]["correct_decisive"]==1
    assert g["pair_diagnostics"]["metricx"]["rank_wrong"]==1
    assert g["common_reasoning"]["human_decisive"]==1
    assert "private rationale" not in json.dumps(result) and "private-person" not in json.dumps(result)
