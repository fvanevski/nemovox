"""Reference QC is separate from production and never changes candidates."""
import ast
from copy import deepcopy
from pathlib import Path
import pytest

from scripts import reference_qc as qc
from nvidia_transcribe.recording_context import digest


def cases():
    return [{"id":"a","rows":[{"id":"x","start":10.,"end":11.,"original":"A","proposal":"B"},
                             {"id":"y","start":11.,"end":12.,"original":"C","proposal":"D"}]},
            {"id":"b","rows":[{"id":"z","start":20.,"end":21.,"original":"E","proposal":"F"}]}]


def evaluation():
    return {"scope":"comparator_only","media_sha256":"a"*64,"plan_sha256":"b"*64,
            "cases":cases(),"requested_arms":["A","B"],"arms":{
              arm:{c["id"]:{"status":"complete","choice":choice,"request_sha256":"c"*64,
                            "response_sha256":"d"*64,"selected":[r[choice] for r in c["rows"]]}
                   for c in cases()} for arm,choice in [("A","original"),("B","proposal")]}}


def event(i,s,e):
    return {"id":str(i),"start":s,"end":e,"text":"synthetic"}


def test_freeze_rejects_missing_or_tampered_output():
    e = evaluation()
    before = deepcopy(e)
    seal = qc.freeze(e)
    assert qc.verify_seal(seal,digest(seal)) == e == before
    bad = deepcopy(e)
    bad["arms"]["B"]["a"]["selected"] = ["not the actual output"]
    with pytest.raises(ValueError,match="Selection"):
        qc.freeze(bad)
    bad = deepcopy(e)
    del bad["arms"]["B"]["a"]
    with pytest.raises(ValueError,match="denominator"):
        qc.freeze(bad)
    with pytest.raises(ValueError,match="digest"):
        qc.verify_seal(seal,"f"*64)


def test_calibration_and_split_merge():
    anchors = [{"reference_s":t,"source_s":2+1.04*t} for t in [0.,60.,120.]]
    fit = qc.calibration(anchors)
    assert fit["offset"] == pytest.approx(2)
    assert fit["rate"] == pytest.approx(1.04)
    convert = lambda t:(t-2)/1.04
    events = [event(1,convert(10),convert(10.7)),
              event(2,convert(10.7),convert(12))]
    a = qc.align(cases(),events,fit)
    assert a["a"]["status"] == "aligned"
    assert a["a"]["reference_ids"] == ["1","2"]
    assert a["a"]["coverage"] == pytest.approx(1)
    assert a["b"]["status"] == "unaligned"
    merged = qc.align(cases(),[event(1,10,12)],qc.calibration(None))
    assert merged["a"]["status"] == "aligned"
    cross = qc.align(cases(),[event(1,10,21)],qc.calibration(None))
    assert all(x["status"]=="ambiguous_alignment" for x in cross.values())
    with pytest.raises(ValueError):
        qc.calibration([{"reference_s":t,"source_s":2+2*t} for t in [0.,60.,120.]])


def test_sdh_stripping():
    events = qc.parse_srt("1\n00:00:01,000 --> 00:00:02,000\n[DOOR SLAMS]\nALICE: Hello (again).\n",sdh=True)
    assert events[0]["text"] == "Hello (again)."
    assert qc.strip_sdh("We read [the text] aloud.") == "We read [the text] aloud."


def track():
    return {"media_sha256":"a"*64,"language":"en","codec":"subrip","forced":False,
            "sdh":False,"commentary":False,"dubtitle":False,"kind":"embedded","index":3,
            "origin":"unknown"}


def test_track_authority_and_tiers():
    assert qc.track_admission(track(),"a"*64) == "diagnostic_only"
    with pytest.raises(ValueError,match="Wrong reference media"):
        qc.track_admission(track(),"b"*64)
    with pytest.raises(ValueError,match="provenance"):
        qc.track_admission({**track(),"origin":"professional_documented"},"a"*64)
    admitted = {**track(),"origin":"professional_documented",
                "provenance_basis":"Documented publisher release record", "provenance_evidence_sha256":"c"*64}
    assert qc.track_admission(admitted,"a"*64) == "primary_eligible_provenance_attested"
    assert qc.corpus_tier({"source_audio_verified":True,"professional_reference_admitted":True})=="audio_destination"


def test_prepare_requires_freeze_before_reference_open(monkeypatch):
    seal = qc.freeze(evaluation())
    calls = []
    def extraction(*a,**k):
        calls.append(True)
        return [event(1,10,12)],"diagnostic_only","e"*64
    monkeypatch.setattr(qc,"extract_reference",extraction)
    with pytest.raises(ValueError,match="Freeze digest"):
        qc.prepare(seal,"f"*64,"not opened",track(),ffprobe="ffprobe",ffmpeg="ffmpeg")
    with pytest.raises(ValueError,match="diagnostic"):
        qc.prepare(seal,digest(seal),"not opened",track(),ffprobe="ffprobe",ffmpeg="ffmpeg")
    assert not calls
    pre = deepcopy(seal)
    prepared = qc.prepare(seal,digest(seal),"synthetic",track(),ffprobe="ffprobe",ffmpeg="ffmpeg",allow_diagnostic=True)
    assert seal == pre and len(calls)==1
    assert set(prepared["questions"][0]) == {"case","first","second","reference"}
    key = prepared["questions"][0]["case"]
    labels = {"prepared_sha256":digest(prepared),"assessor_kind":"human","assessor_id":"fixture",
              "independent_of_comparator":True,"labels":{key:"first" if prepared["mapping"][key]["first_is"]=="proposal" else "second"}}
    result = qc.summarize(seal,digest(seal),prepared,labels)
    assert result["per_arm"]["A"]["disagrees_selected"] == 1
    assert result["per_arm"]["B"]["flip_agrees"] == 1
    assert result["per_arm"]["B"]["unaligned"] == 1
    assert seal == pre


def test_no_production_import_of_qc():
    root = Path(__file__).resolve().parents[1]/"src"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                assert "reference_qc" not in (node.module or "") and all(a.name!="reference_qc" for a in node.names)
            elif isinstance(node,ast.Import):
                assert all("reference_qc" not in a.name for a in node.names)


def test_actual_wrong_media_rejected_before_probe(tmp_path,monkeypatch):
    path=tmp_path/"media.mkv"
    path.write_bytes(b"not the expected media")
    def forbidden(*a,**kw):
        raise AssertionError("wrong media must not reach FFmpeg")
    monkeypatch.setattr(qc.subprocess,"run",forbidden)
    with pytest.raises(ValueError,match="Wrong reference media"):
        qc.extract_reference(path,track(),ffprobe="ffprobe",ffmpeg="ffmpeg")


def test_professional_provenance_requires_actual_evidence_file(monkeypatch):
    seal=qc.freeze(evaluation())
    admitted={**track(),"origin":"professional_documented",
        "provenance_basis":"Documented publisher release record","provenance_evidence_sha256":"c"*64}
    def forbidden(*a,**kw):
        raise AssertionError("unbound provenance must not reach FFmpeg")
    monkeypatch.setattr(qc,"extract_reference",forbidden)
    with pytest.raises(ValueError,match="provenance evidence file"):
        qc.prepare(seal,digest(seal),"unopened",admitted,ffprobe="ffprobe",ffmpeg="ffmpeg")
