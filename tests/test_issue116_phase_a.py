"""Offline Phase-A producer contract; no model/resource acquisition."""
import importlib.util
from pathlib import Path
import copy
import json
import unittest

SPEC=importlib.util.spec_from_file_location("phasea",Path(__file__).resolve().parents[1]/".handoff/issue-116/phase-a.py")
m=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)

def fixture():
    rec={"native_dialogue":{"decoded_duration_s":400},"utterances":[]}
    tr={"utterances":[]}; boundary=[]
    for n,k in enumerate(m.CASES):
        row={"id":f"owner-{n}","source_text":"native","speaker_id":"S",
             "source_start":10*n+1,"source_end":10*n+2}
        unit={"unit_id":f"unit-{n}","allocation":[{"id":row["id"],"english":"incumbent"}]}
        rec["utterances"].append(row);tr["utterances"].append(dict(row,translation_unit=unit,
             translated_text="incumbent",machine_translated_text="primary"))
        boundary.append({"case_id":k,"owners":[unit["unit_id"]],"event_ids":[row["id"]],
                         "target_s":[row["source_start"],row["source_end"]],"reference_excerpt":"SECRET ANSWER"})
    return boundary,rec,tr

def check_exact_cohort_and_treatment_delta():
    b,r,t=fixture(); plan=m.plan_cases(b,r,t)
    assert len(plan)==13
    assert sum(x["protected"] for x in plan)==3
    assert sum(x["visual_uid"] is not None for x in plan)==4
    c=plan[0]; assert c["primary"][0]["english"]=="primary"
    assert "SECRET ANSWER" not in json.dumps(plan)
    text=m.messages(c,[],[])
    acoustic=m.messages(c,[{"evidence_id":"independent:1","text":"hypothesis"}],[])
    visual=m.messages(c,[{"evidence_id":"independent:1","text":"hypothesis"}],[{"evidence_id":"visual:receipt"}])
    p=[json.loads(x[1]["content"]) for x in (text,acoustic,visual)]
    assert {k:v for k,v in p[0].items() if k!="acoustic"}=={k:v for k,v in p[1].items() if k!="acoustic"}
    assert {k:v for k,v in p[1].items() if k!="visual"}=={k:v for k,v in p[2].items() if k!="visual"}
    assert all(x[0]==text[0] for x in (acoustic,visual))

def check_bad_binding(change):
    b,r,t=fixture()
    if change=="missing": b.pop()
    elif change=="duplicate": b.append(b[0])
    elif change=="wrong_owner": b[0]["owners"]=["wrong"]
    elif change=="drift": t["utterances"][0]["source_text"]="changed"
    elif change=="overlong":
        r["utterances"][0]["source_end"]=28
        t["utterances"][0]["source_end"]=28
    else: t["utterances"][0]["translated_text"]="changed"
    try: m.plan_cases(b,r,t)
    except ValueError: pass
    else: raise AssertionError(change)

def check_allocation_validation():
    ids=["a","b"]
    v={"reading":"possible","uncertainty":"unknown","evidence_used":["independent:1"],
       "english":{"b":"second","a":"first"}}
    assert m.parse_answer(v,ids,{"independent:1"})==[{"id":"a","english":"first"},{"id":"b","english":"second"}]
    for patch in ({"evidence_used":["forged"]},{"english":{"a":"only"}},{"english":{"a":"a","b":""}},
                  {"english":{"a":"first","b":"second","c":"third"}}):
        try: m.parse_answer(dict(v,**patch),ids,{"independent:1"})
        except ValueError: pass
        else: raise AssertionError(patch)

class TestPhaseA(unittest.TestCase):
    def test_matched(self): check_exact_cohort_and_treatment_delta()
    def test_invalid_bindings(self):
        for change in ("missing","duplicate","wrong_owner","drift","overlong","wrong_allocation"):
            with self.subTest(change=change): check_bad_binding(change)
    def test_allocation(self): check_allocation_validation()

class TestReview(unittest.TestCase):
    def test_pack_and_comparison(self):
        import tempfile
        spec=importlib.util.spec_from_file_location("review",Path(__file__).resolve().parents[1]/".handoff/issue-116/phase-a-review.py")
        rev=importlib.util.module_from_spec(spec);spec.loader.exec_module(rev)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"campaign";root.mkdir()
            b,r,t=fixture(); cases=m.plan_cases(b,r,t)
            m.write(root/"freeze.json",{"cases":cases})
            for c in cases:
                for arm in ("T","A"):
                    d=root/c["case"]/arm;d.mkdir(parents=True)
                    m.write(d/"terminal.json",{"status":"DIAGNOSTIC_CANDIDATE"})
                    m.write(d/"allocation.json",c["baseline"])
            rev.blind(root)
            key=rev.read(root/"blind-key.json")
            grades={cid:{label:{"meaning":2 if arm=="A" else 1,
                       "exact_lexical":"unresolved","consequential_harm":"no","reason":"fixture"}
                       for label,arm in labels.items()} for cid,labels in key.items()}
            rev.write(root/"blind-grades.json",grades);rev.summarize(root)
            summary=rev.read(root/"comparison.json")
            assert summary["comparisons"]["A:T"]["gain"]==13
            assert summary["comparisons"]["AV:A"]["unavailable"]==13
            out=Path(tmp)/"packet";rev.pack(root,out)
            manifest=rev.read(out/"manifest.json")
            assert all((out/q["name"]).stat().st_size<=140000 and rev.sha(out/q["name"])==q["sha256"]
                       for q in manifest["parts"])
            assert set(p.name for p in out.iterdir())=={"manifest.json",*(q["name"] for q in manifest["parts"])}

if __name__=="__main__": unittest.main()
