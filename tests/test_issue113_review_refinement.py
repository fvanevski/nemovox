"""Deterministic editorial refinement coverage; no model acquisition."""
import json
from pathlib import Path
import sys
import tarfile

import pytest

HERE=Path(__file__).resolve().parents[1]/".handoff/issue-113"
sys.path.insert(0,str(HERE))
try:
    import review_refinement as r
finally:
    sys.path.pop(0)


def row(i,source,english="PRIVATE BASELINE"):
    return {"id":f"owner-{i}","source":source,"english":english,
            "start":float(i),"end":float(i+1)}


def test_distant_occurrences_exact_source_only_and_excludes_local():
    rows=[row(i,"普通文字") for i in range(20)]
    rows[1]=row(1,"此人名叫山竹")
    rows[5]=row(5,"树上有山竹")
    rows[10]=row(10,"山竹在等候")
    rows[11]=row(11,"山竹说话")
    rows[19]=row(19,"山竹的名字")
    got=r.distant_occurrences(rows,10)
    assert [x["index"] for x in got]==[1,19]
    assert all(x["matched_literal"]=="山竹" and x["source"]==rows[x["index"]]["source"]
               and set(x)=={"owner","index","source","matched_literal"} for x in got)
    assert "PRIVATE BASELINE" not in json.dumps(got)
    assert got==r.distant_occurrences(rows,10)


def test_distant_occurrences_byte_and_count_bounds():
    rows=[row(i,"山竹"*300) for i in range(20)]
    rows[10]=row(10,"山竹")
    assert r.distant_occurrences(rows,10)==[]
    rows=[row(i,"山竹出现") for i in range(20)]
    got=r.distant_occurrences(rows,10)
    assert len(got)==4
    assert len(json.dumps(got,ensure_ascii=False,separators=(",",":")).encode())<=r.ANCHOR_BYTES


def test_fresh_controls_and_budget():
    c=r.fresh()
    assert len(c["rows"])==24 and len(c["keys"])==12
    assert c["indices"]==list(range(1,24,2))
    assert sum(k["primary_class"]=="adequate" for k in c["keys"])==6
    assert all(set(x)=={"id","source","english","start","end"} for x in c["rows"])
    assert r.BUDGET["review_requests"]==2*sum(r.TARGET_COUNTS.values())
    assert r.BUDGET["review_context"]==144*262144
    assert r.BUDGET["review_output"]==144*r.cq.CAP
    assert r.BUDGET["mt_requests"]==r.BUDGET["asr"]==r.BUDGET["retries"]==0


def test_actual_reducer_augmented_proposal_and_comparison(tmp_path):
    from nvidia_transcribe.translation_review import TranslationReviewConfig,review_translated_utterances
    rows=[row(i,"等待") for i in range(14)]
    rows[0]=row(0,"此人名叫山竹")
    rows[10]=row(10,"山竹来啦","A mangosteen came.")
    guard=r.RefinementGuard(rows,{"owner-10"},tmp_path,tmp_path,float("inf"))
    cfg=TranslationReviewConfig(profile="balanced",batch_size=1,max_tokens=r.cq.CAP,
            thinking_budget=r.cq.THINK,reasoning_effort="high",max_evidence_requests_per_batch=0)
    seen=[]
    class Fake:
        def complete(self,*,messages,max_tokens,**kwargs):
            messages=guard.admit(messages,max_tokens,r.cq.qualification_controls(kwargs))
            payload=json.loads(messages[1]["content"])
            assert payload["distant_source_occurrences"]==[
                {"owner":"owner-0","index":0,"source":"此人名叫山竹","matched_literal":"山竹"}]
            assert r.SOURCE_GUIDANCE in messages[0]["content"]
            stage=guard.active[1]
            seen.append(stage)
            guard.active=None
            if stage=="proposal":
                assert r.COMPARISON_GUIDANCE not in messages[0]["content"]
                assert "A mangosteen came." not in messages[1]["content"]
                assert "PRIVATE BASELINE" not in messages[1]["content"]
                result={"reviews":[{"utterance_id":"owner-10","corrected_text":"Shanzhu is here.",
                                   "reason":"The written source identifies the name."}]}
            else:
                assert r.COMPARISON_GUIDANCE in messages[0]["content"]
                assert payload["comparisons"][0]["source_and_original"]["machine_translation"]=="A mangosteen came."
                result={"decisions":[{"utterance_id":"owner-10","choice":"proposal","reason":"Correct name."}]}
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}
    inputs=r.cq.projection(rows)
    out,summary=review_translated_utterances(inputs,source_language="zh",config=cfg,
            text_client=Fake(),target_utterance_ids={"owner-10"},resume=False)
    r.cq.preserved(inputs,out,{"owner-10"})
    assert summary["status"]=="completed",summary["errors"]
    assert summary["reviewed"]==1 and out[10]["translated_text"]=="Shanzhu is here."
    assert seen==["proposal","comparison"]


def test_refinement_rejects_primary_leak_and_source_drift(tmp_path):
    rows=[row(i,"山竹") for i in range(3)]
    guard=r.RefinementGuard(rows,{"owner-1"},tmp_path,tmp_path,float("inf"))
    mask=lambda e:{k:v for k,v in e.items() if k!="machine_translation"}
    args={"thinking_budget":r.cq.THINK,"reasoning_effort":"high","temperature":0.0}
    p={"target_utterances":[guard.entries[1]],
       "context_before":[mask(guard.entries[0])],"context_after":[mask(guard.entries[2])]}
    messages=lambda x:[{"role":"system","content":"test"},{"role":"user","content":json.dumps(x)}]
    with pytest.raises(RuntimeError):
        guard.admit(messages(p),r.cq.CAP,args)
    p["target_utterances"]=[mask(guard.entries[1])]
    p["context_before"][0]["source_text"]="mutated"
    with pytest.raises(RuntimeError):
        guard.admit(messages(p),r.cq.CAP,args)


def test_pack_refinement_only_and_partial_manifest(tmp_path):
    private=tmp_path/"private"
    public=tmp_path/"public"
    private.mkdir()
    public.mkdir()
    for name in ("plan.json","unrelated-secret.json"):
        path=private/name
        path.write_text("{}")
        path.chmod(0o600)
    r.cq.pack(tmp_path,cases=r.CASES,arms=(),archive_name=r.PACK_NAME,
              schema="nemovox-113-refinement-packet/v1")
    with tarfile.open(tmp_path/r.PACK_NAME) as tar:
        assert set(tar.getnames())=={"plan.json","manifest.json"}
        manifest=json.load(tar.extractfile("manifest.json"))
        assert manifest["missing"]==sorted(f"C/{c}/{name}" for c in r.CASES
                                for name in ("selected.json","checkpoint.json","owned-runtime.json"))
