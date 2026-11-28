"""CPU-only tests of evaluation boundaries; no provider or model calls."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import evaluate_translation_challenger as d


def test_expand_preserves_complete_groups():
    rows=[{"id":x} for x in "abcd"]
    assert d.expand(rows,[[0,1],[2],[3]],{"b","c"})=={"a","b","c"}


class Fake:
    def __init__(self):
        self.requests=[]
    def complete(self, *, messages, **kwargs):
        self.requests.append((messages,kwargs))
        return {"choices":[],"usage":{"input_tokens":5}}


def test_matched_injection_preserves_original_payload_and_exact_target(tmp_path):
    rows={"a":{"source_text":"source A"},"b":{"source_text":"source B"}}
    msgs=[{"role":"system","content":"normal instructions"},
          {"role":"user","content":json.dumps({"target_utterances":[
              {"utterance_id":"a","source_text":"source A"}]})}]
    original=d.digest(msgs)
    bodies={}
    for arm in ("D","C"):
        fake=Fake()
        wrapper=d.ExperimentalClient(fake,tmp_path/(arm+".jsonl"),rows,
                  {"a":"alt A","b":"alt B"},{"a":[{"observed":"source-only"}]},
                  {"a"},arm)
        wrapper.complete(messages=msgs,max_tokens=42)
        sent=fake.requests[0][0]
        body=json.loads(sent[-1]["content"])
        injected=body.pop("experimental_independent_mt")
        assert len(injected)==(1 if arm=="C" else 0)
        if injected:
            assert injected[0]["utterance_id"]=="a"
            assert injected[0]["source_text_sha256"]==d.text_sha("source A")
        bodies[arm]=(sent[0],body)
        wrapped=json.loads((tmp_path/(arm+".jsonl")).read_text())
        assert d.digest(wrapped["receipt"])==wrapped["sha256"]
    assert bodies["D"]==bodies["C"] and d.digest(msgs)==original


def test_comparator_payload_and_mismatched_source_rejected(tmp_path):
    fake=Fake()
    wrapper=d.ExperimentalClient(fake,tmp_path/"receipt.jsonl",
          {"a":{"source_text":"exact"}},{"a":"alternative"},{},{"a"},"C")
    def messages(source):
        return [{"role":"system","content":"compare"},
                {"role":"user","content":json.dumps({"complete_target_passage":[
                    {"utterance_id":"a","source_text":source}]})}]
    with pytest.raises(ValueError,match="ownership"):
        wrapper.complete(messages=messages("changed"))
    assert not fake.requests
    wrapper.complete(messages=messages("exact"))
    assert len(fake.requests)==1


def test_provider_requires_explicit_authorization(tmp_path,monkeypatch):
    monkeypatch.setattr(d,"load_plan",lambda args: {"cases":[]})
    args=SimpleNamespace(provider="google-gtx",authorize_transfer=False,
                         terms_confirmed=False,receipts=tmp_path/"out.json")
    with pytest.raises(ValueError,match="authorization"):
        d.acquire(args)
    assert not args.receipts.exists()


def test_provider_stops_on_rate_limit_no_retry(tmp_path,monkeypatch):
    cases=[{"recording":"hob","id":x,"source_text":"test",
            "source_sha256":d.text_sha("test")} for x in ("a","b")]
    monkeypatch.setattr(d,"load_plan",lambda args: {"cases":cases})
    import httpx
    calls=[]
    class Client:
        def __init__(self,**kwargs):
            assert kwargs["follow_redirects"] is False
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get(self,url,*,params):
            calls.append((url,params))
            assert set(params)=={"client","sl","tl","dt","q"}
            return SimpleNamespace(status_code=429,content=b"")
    monkeypatch.setattr(httpx,"Client",Client)
    path=tmp_path/"out.json"
    d.acquire(SimpleNamespace(provider="google-gtx",authorize_transfer=True,
               terms_confirmed=True,receipts=path,plan_sha256="plan"))
    receipt=d.read(path)
    assert receipt["complete"] and len(calls)==1
    assert [len(x["attempts"]) for x in receipt["items"]]==[1,0]
    assert all(x["status"]=="unavailable" for x in receipt["items"])
