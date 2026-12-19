import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

p=Path(__file__).resolve().parents[1]/".handoff/issue-116"
spec=importlib.util.spec_from_file_location("refinement",p/"phase-a-refinement.py")
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
spec=importlib.util.spec_from_file_location("review",p/"phase-a-refinement-review.py")
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)

def case():
    return {"case":"S01","owner":"owner","ids":["u"],"context":[{"id":"ctx","source_text":"near"},{"id":"u","source_text":"source"}],"baseline":[{"id":"u","english":"old"}],"primary":[{"id":"u","english":"primary"}],"protected":False}

def raw():return {"moss":[{"id":"m","source_text":"m","source_start":1,"source_end":2}],"independent":[{"id":"i","source_text":"i","source_start":1,"source_end":2}]}

class TestRefinement(unittest.TestCase):
    def test_channel_and_source_blinding(self):
        c=case();t,ti=r.evidence(c,raw(),"T");a,ai=r.evidence(c,raw(),"A")
        self.assertEqual(t["native_context"],a["native_context"])
        self.assertEqual(t["acoustic"],[])
        self.assertEqual(set(ai)-set(ti),{"moss:m","independent:i"})
        self.assertNotIn("incumbent",json.loads(r.messages(r.SOURCE,t)[1]["content"]))
        self.assertNotIn("primary",json.loads(r.messages(r.SOURCE,a)[1]["content"]))
    def test_citations(self):
        c=case();_,ids=r.evidence(c,raw(),"A")
        value={"owned":{"u":{"reading":"x","material_meaning":"y","uncertainty":"none","evidence_used":["native:u","independent:i"]}}}
        self.assertEqual(r.validate_reading(value,c,ids),value)
        for citations in (["native:ctx"],["native:u","foreign"],["native:u","native:u"],[]):
            with self.subTest(citations=citations):
                value["owned"]["u"]["evidence_used"]=citations
                with self.assertRaises(ValueError):r.validate_reading(value,c,ids)
        value["owned"]["u"]["evidence_used"]=["native:u","independent:i"]
        with self.assertRaises(ValueError):r.validate_reading(value,c,["native:u"])
    def test_allocation(self):
        self.assertEqual(r.allocation({"english":{"u":"new"}},case()),[{"id":"u","english":"new"}])
        for value in ({"english":{}},{"english":{"u":""}},{"english":{"u":"new","foreign":"x"}}):
            with self.assertRaises(ValueError):r.allocation(value,case())
    def test_blind_deduplicates_and_gate_missing_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r.a.write(root/"freeze.json",{"cases":[case()]})
            d=root/"S01"/"T";d.mkdir(parents=True)
            r.a.write(d/"selected.json",case()["baseline"])
            r.a.write(d/"candidate.json",case()["baseline"])
            review.blind(root)
            key=r.a.read(root/"blind-key.json")
            self.assertEqual(len(key["S01"]),1)
            label=next(iter(key["S01"]))
            r.a.write(root/"blind-grades.json",{"S01":{label:{"meaning":2,"exact_lexical":"supported","consequential_harm":"no","reason":"adequate"}}})
            r.a.write(root/"reading-grades.json",{"S01":{}})
            review.summarize(root)
            self.assertFalse(r.a.read(root/"comparison-refinement.json")["cohorts"]["exposed"]["numerical_direction_gate"])
            review.pack(root,root.parent/(root.name+"-out"))
    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):r.unique([("x",1),("x",2)])

if __name__=="__main__":unittest.main()
