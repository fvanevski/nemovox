"""Preparation admission and one-use boundary: deterministic, no model calls."""
from types import SimpleNamespace
import pytest

from scripts import prepare_practical_input as p
from scripts import qualify_practical_review as q
from scripts.reference_qc import sha_file


def inventory():
    return {"schema":q.SCHEMA,"scope":"fixture","exposure_inventory_complete":True,
            "exposed":[{"parent_media_sha256":x,"evidence_sha256":"b"*64} for x in sorted(p.EXPOSED)],
            "inputs":[]}


def chosen(language):
    return {"language":language,"media_sha256":"c"*64,"contract_sha256":"d"*64,
            "checkpoint_sha256":"e"*64,"lineage_evidence_sha256":"f"*64,
            "indices":list(range(6)),"owners":[str(i) for i in range(6)],"mt_receipt_sha256":"a"*64}


def test_missing_language_blocks_before_any_preparation(tmp_path,monkeypatch):
    monkeypatch.setattr(q,"select_available",lambda _: ([],[]))
    monkeypatch.setattr(p,"prepare_one",lambda *a,**k: pytest.fail("No acquisition allowed"))
    with pytest.raises(ValueError,match="per missing required language"):
        p.assemble(inventory(),"a"*64,[{"language":"ja"}],tmp_path,"unused","b"*64,confirm_live=True)
    assert not (tmp_path/"inventory.json").exists()


def test_retained_both_preferred_without_acquisition(tmp_path,monkeypatch):
    selected=[dict(chosen("ja"),parent_media_sha256="c"*64),
              dict(chosen("zh"),parent_media_sha256="d"*64)]
    monkeypatch.setattr(q,"select_available",lambda _: (selected,[]))
    monkeypatch.setattr(q,"select",lambda _: (selected,[]))
    monkeypatch.setattr(p,"resources_for_preparation",lambda *_: {})
    monkeypatch.setattr(p,"sha_file",lambda _: "b"*64)
    monkeypatch.setattr(p,"prepare_one",lambda *a,**k: pytest.fail("Retained input must win"))
    p.assemble(inventory(),"a"*64,None,tmp_path,"unused","b"*64,confirm_live=False)
    assert p.read(tmp_path/"input-preparation.json")["status"]=="retained_only"


def test_both_preflight_then_each_reserved_once_and_original_gate(tmp_path,monkeypatch):
    inputs=[]
    seen=[]
    def select_available(inv):
        return [dict(chosen(x["language"]),parent_media_sha256=x["parent_media_sha256"])
                for x in inv["inputs"]],[]
    monkeypatch.setattr(q,"select_available",select_available)
    def preflight(item,*_):
        seen.append(("preflight",item["language"]))
    monkeypatch.setattr(p,"admit_fallback",preflight)
    monkeypatch.setattr(p,"resources_for_preparation",lambda *_: {})
    def prep(item,*args,**kwargs):
        seen.append(("prepare",item["language"]))
        inputs.append(item)
        return item
    monkeypatch.setattr(p,"prepare_one",prep)
    def gate(inv):
        assert inv["inputs"]==inputs
        raise ValueError("Original gate rejects new input")
    monkeypatch.setattr(q,"select",gate)
    items=[{"language":lang,"media_sha256":parent,"parent_media_sha256":parent,
            "lineage_evidence_sha256":"a"*64,"selection_evidence_sha256":"b"*64,
            "recovery_evidence_sha256":"c"*64,"audio_stream":0}
           for lang,parent in (("ja","c"*64),("zh","d"*64))]
    with pytest.raises(ValueError,match="Original gate"):
        p.assemble(inventory(),"a"*64,items,tmp_path,"unused","b"*64,confirm_live=True)
    assert seen==[("preflight","ja"),("preflight","zh"),("prepare","zh"),("prepare","ja")]
    assert not (tmp_path/"inventory.json").exists()


def test_duplicate_fallback_parent_blocks_before_acquisition(tmp_path,monkeypatch):
    monkeypatch.setattr(q,"select_available",lambda _: ([],[]))
    monkeypatch.setattr(p,"admit_fallback",lambda *a: None)
    monkeypatch.setattr(p,"prepare_one",lambda *a,**k:pytest.fail("duplicate parent"))
    items=[{"language":lang,"parent_media_sha256":"c"*64} for lang in ("ja","zh")]
    with pytest.raises(ValueError,match="Duplicate original"):
        p.assemble(inventory(),"a"*64,items,tmp_path,"unused","b"*64,confirm_live=True)


def fallback(media, **kw):
    parent=sha_file(media)
    return {"schema":p.SCHEMA,"inventory_sha256":"a"*64,"language":"ja",
            "lineage":"original_recording","recovery_exhausted":True,
            "media_sha256":parent,"parent_media_sha256":parent,"media":str(media),
            "lineage_evidence_sha256":"b"*64,"recovery_evidence_sha256":"b"*64,
            "selection_evidence_sha256":"b"*64,"retained_parent_sha256s":[],"audio_stream":0,**kw}


@pytest.mark.parametrize("change,reason",[
    ({"recovery_exhausted":False},"Unauthorized fallback"),
    ({"lineage":"derived"},"Unauthorized fallback"),
    ({"parent_media_sha256":"c"*64},"Not an original"),
    ({"audio_stream":True},"Explicit audio stream"),
    ({"media_sha256":sorted(p.EXPOSED)[0],"parent_media_sha256":sorted(p.EXPOSED)[0]},
     "Exposed or previously retained"),
])
def test_fallback_rejects_invalid_admission_before_probe(tmp_path,monkeypatch,change,reason):
    media=tmp_path/"media";media.write_bytes(b"fixture")
    item=fallback(media);item.update(change)
    monkeypatch.setattr(p,"probe_media",lambda *a,**k:pytest.fail("Invalid media reached probe"))
    with pytest.raises(ValueError,match=reason):
        p.admit_fallback(item,inventory(),"a"*64)


def test_retained_parent_and_duration_guard(tmp_path,monkeypatch):
    media=tmp_path/"media";media.write_bytes(b"fixture")
    item=fallback(media)
    item["retained_parent_sha256s"]=[item["media_sha256"]]
    with pytest.raises(ValueError,match="retained fallback"):
        p.admit_fallback(item,inventory(),"a"*64)
    item["retained_parent_sha256s"]=[]
    monkeypatch.setattr(p,"probe_media",lambda *a,**k:SimpleNamespace(duration_s=p.MAX_DURATION_S+1))
    with pytest.raises(ValueError,match="duration"):
        p.admit_fallback(item,inventory(),"a"*64)


def test_reservation_collision_prevents_dispatch(tmp_path,monkeypatch):
    tmp_path.chmod(0o700)
    media=tmp_path/"media";media.write_bytes(b"fixture")
    item=fallback(media)
    monkeypatch.setattr(p,"probe_media",lambda *a,**k:SimpleNamespace(duration_s=60))
    monkeypatch.setattr(p,"resources_for_preparation",lambda *_: {})
    monkeypatch.setattr(p,"process_moss_media",lambda *a,**k:pytest.fail("Reservation must prevent dispatch"))
    (tmp_path/"preparation-intent.json").write_text("{}")
    with pytest.raises(FileExistsError):
        p.prepare_one(item,inventory(),"a"*64,tmp_path,"unused","b"*64,__import__("time").monotonic(),confirm_live=True)


def test_original_scored_plan_still_requires_both_languages(monkeypatch):
    monkeypatch.setattr(q,"select_available",lambda _:([chosen("zh")],[]))
    with pytest.raises(ValueError,match="independent ja"):
        q.select(inventory())

def test_retained_zh_exception_never_waives_exposure(tmp_path,monkeypatch):
    media=tmp_path/"media";media.write_bytes(b"fixture")
    item=fallback(media)
    parent=item["media_sha256"]
    monkeypatch.setattr(p,"RETAINED_ZH",parent)
    monkeypatch.setattr(p,"probe_media",lambda *a,**k:SimpleNamespace(duration_s=60))
    item.update(language="zh",retained_parent_sha256s=[parent])
    p.admit_fallback(item,inventory(),"a"*64)
    inv=inventory()
    inv["exposed"].append({"parent_media_sha256":parent,"evidence_sha256":"b"*64})
    with pytest.raises(ValueError,match="Exposed"):
        p.admit_fallback(item,inv,"a"*64)


def test_second_preflight_failure_stops_before_first_dispatch(tmp_path,monkeypatch):
    monkeypatch.setattr(q,"select_available",lambda _: ([],[]))
    def preflight(item,*_):
        if item["language"]=="zh":
            raise ValueError("invalid original")
    monkeypatch.setattr(p,"admit_fallback",preflight)
    monkeypatch.setattr(p,"prepare_one",lambda *a,**k:pytest.fail("premature acquisition"))
    with pytest.raises(ValueError,match="invalid original"):
        p.assemble(inventory(),"a"*64,[{"language":"ja","parent_media_sha256":"c"*64},
                   {"language":"zh","parent_media_sha256":"d"*64}],tmp_path,"unused","b"*64,confirm_live=True)


def test_aggregate_elapsed_guard_prevents_reservation(tmp_path,monkeypatch):
    media=tmp_path/"media";media.write_bytes(b"fixture")
    monkeypatch.setattr(p,"probe_media",lambda *a,**k:SimpleNamespace(duration_s=60))
    monkeypatch.setattr(p,"resources_for_preparation",lambda *_:{})
    monkeypatch.setattr(p,"process_moss_media",lambda *a,**k:pytest.fail("expired budget"))
    with pytest.raises(ValueError,match="before ASR"):
        p.prepare_one(fallback(media),inventory(),"a"*64,tmp_path,"unused","b"*64,
                      __import__("time").monotonic()-p.MAX_TOTAL_PREPARATION_S,confirm_live=True)
    assert not (tmp_path/"preparation-intent.json").exists()
