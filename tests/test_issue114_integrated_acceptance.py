"""CPU-only final integrated campaign boundary (no model or host service)."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys
import hashlib
import json
import tarfile
import pytest

HERE=Path(__file__).resolve().parents[1]/".handoff/issue-114"
sys.path.insert(0,str(HERE))
try:
    spec=spec_from_file_location("issue114_integrated_acceptance",HERE/"integrated-acceptance.py")
    I=module_from_spec(spec); spec.loader.exec_module(I)
finally:
    sys.path.remove(str(HERE))


def test_only_original_and_matched_natural_arms():
    original={"label":"original"}; a={"label":"a"}; b={"label":"b"}
    assert I.job_list(original,[])==[("original",original,None,"original")]
    assert I.job_list(original,[a,b])==[
        ("original",original,None,"original"),
        ("natural-1-control",a,0,"natural"),("natural-1-candidate",a,None,"natural"),
        ("natural-2-candidate",b,None,"natural"),("natural-2-control",b,0,"natural")]
    with pytest.raises(ValueError): I.job_list(original,[a])
    assert I.LIMITS["synthetic"]==0
    assert I.LIMITS["calls"]==I.LIMITS["natural"]+I.LIMITS["original"]
    assert I.GATES["natural"]==I.q.GATES["natural"]


def test_prior_packet_rejects_wrong_commitment(tmp_path):
    p=tmp_path/"test.tar.gz"
    data=b"payload"
    m=json.dumps({"entries":[{"name":"data","size":len(data),
                                  "sha256":hashlib.sha256(data).hexdigest()}]}).encode()
    import io
    with tarfile.open(p,"w:gz") as t:
        for name,value in (("data",data),("manifest.json",m)):
            h=tarfile.TarInfo(name); h.size=len(value); t.addfile(h,io.BytesIO(value))
    sha=lambda x:hashlib.sha256(x).hexdigest()
    assert I.verify_packet(p,p.stat().st_size,sha(p.read_bytes()),sha(m),2)["entries"][0]["name"]=="data"
    with pytest.raises(ValueError): I.verify_packet(p,p.stat().st_size,sha(p.read_bytes()),"0"*64,2)


def test_unavailable_natural_no_synthetic_substitution(tmp_path):
    p=tmp_path/"inventory.json"
    p.write_text(json.dumps({"schema":"nemovox-114-integrated-natural/v1",
        "exposure_inventory_complete":True,"exposure_basis":"Private metadata-only fixture",
        "specimens":[],"unavailability_reason":"No independent media"}))
    assert I.natural_selection(p)==[]
    doc=json.loads(p.read_text()); del doc["unavailability_reason"]; p.write_text(json.dumps(doc))
    with pytest.raises(ValueError): I.natural_selection(p)


def test_retained_priority_distinct_family_and_digest_order(tmp_path,monkeypatch):
    specs=[]
    for i,family in enumerate(("family-a","family-a","family-b")):
        path=tmp_path/f"media-{i}"; path.write_bytes(str(i).encode())
        specs.append({"family":family,"media":str(path),"media_sha256":I.q.sha_file(path),
            "exposure_basis":"Independent fixture","kind":"retained","job_root":str(path)})
    monkeypatch.setattr(I.q,"admitted_job",lambda *a:({"rows":["fixture"]},None,None,None))
    monkeypatch.setattr(I.q,"spread_groups",lambda _:list(range(12)))
    p=tmp_path/"inventory.json"
    p.write_text(json.dumps({"schema":"nemovox-114-integrated-natural/v1",
        "exposure_inventory_complete":True,"exposure_basis":"Fixture metadata","specimens":specs}))
    chosen=I.natural_selection(p)
    assert len(chosen)==2 and {x["family"] for x in chosen}=={"family-a","family-b"}
    assert next(x["media_sha256"] for x in chosen if x["family"]=="family-a")==min(
        s["media_sha256"] for s in specs if s["family"]=="family-a")
