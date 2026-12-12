"""The continuation does not loosen the original frozen bridge gate."""
from copy import deepcopy
from fractions import Fraction

import pytest
from scripts import issue84_retained_bridge as b, issue84_media as m


def row(id_, start, end):
    return dict(id=id_, source_text="source", primary="primary", speaker="S01", start=start, end=end)


def pcm(*samples):
    data=bytearray(b.COUNT*2)
    for i in samples:
        data[2*i:2*i+2]=b"\1\0"
    return bytes(data)


def rows():
    return [row("a",0,1),row("b",5.75,7),row("c",11.75,13)]


def probe():
    return {"streams":[{"index":1,"codec_name":"pcm_s16le","codec_type":"audio","sample_rate":"16000","channels":1,"time_base":"1/1000","start_pts":0}],
            "packets":[{"stream_index":1,"pts":6000*i,"duration":6000,"size":str(2*b.SEGMENT)} for i in range(3)]}


def test_exact_containment():
    r=[row("a",0,1),row("b",6,7),row("c",12,13)]
    groups,audit=b.assign(r,pcm(0,b.SEGMENT,2*b.SEGMENT))
    assert groups==[[r[0]],[r[1]],[r[2]]] and [x["section"] for x in audit]==[0,1,2]


def test_silent_crossing_preserves_whole_owner():
    r=rows(); before=deepcopy(r)
    groups,audit=b.assign(r,pcm(100,b.SEGMENT+100,2*b.SEGMENT+100))
    assert r==before and groups==[[r[0]],[r[1]],[r[2]]]
    assert audit[1]["counts"][0]=={"section":0,"samples":4000,"nonzero":0}
    assert m.window_rows(r,12,18)==[]


@pytest.mark.parametrize("extra",[b.SEGMENT-1,2*b.SEGMENT-1])
def test_nonzero_crossing_rejected(extra):
    with pytest.raises(ValueError,match="cross-section"):
        b.assign(rows(),pcm(100,b.SEGMENT+100,2*b.SEGMENT+100,extra))


def test_empty_owner_rejected():
    with pytest.raises(ValueError,match="zero or cross-section"):
        b.assign(rows(),pcm(100,b.SEGMENT+100))


@pytest.mark.parametrize("change",["overlap","duplicate","nonfinite","outside"])
def test_ambiguous_or_invalid_owner_rejected(change):
    r=rows()
    if change=="overlap": r[1]["start"]=0.5
    elif change=="duplicate": r[1]["id"]=r[0]["id"]
    elif change=="nonfinite": r[2]["start"]=float("nan")
    else: r[2]["end"]=19
    with pytest.raises(ValueError): b.assign(r,pcm(100,b.SEGMENT+100,2*b.SEGMENT+100))


def test_valid_packet_alignment():
    a=b.packet_alignment(probe(),pcm())
    assert a["sample_count"]==288000 and a["cut_pts"]=={"0":0,"96000":6000,"192000":12000}


@pytest.mark.parametrize("change",["gap","overlap","nonzero-start","wrong-codec","wrong-rate","count","no-cut","missing-packet-pts","negative-cut"])
def test_packet_alignment_rejects_unknown_or_conflicting_timeline(change):
    p=probe()
    if change=="gap": p["packets"][1]["pts"]+=10
    elif change=="overlap": p["packets"][1]["pts"]-=10
    elif change=="nonzero-start": p["streams"][0]["start_pts"]=1
    elif change=="wrong-codec": p["streams"][0]["codec_name"]="aac"
    elif change=="wrong-rate": p["streams"][0]["sample_rate"]="48000"
    elif change=="count": p["packets"][2]["size"]=str(2*b.SEGMENT-2)
    elif change=="no-cut":
        p["packets"][0]["size"]=str(4*b.SEGMENT);p["packets"][0]["duration"]=12000;p["packets"].pop(1)
    elif change=="missing-packet-pts": p["packets"][1]["pts"]=None
    else: p["packets"][1]["pts"]-=1
    with pytest.raises(ValueError): b.packet_alignment(p,pcm())


def test_partial_sample_overlap_is_conservative():
    r=rows();r[1]["start"]=5.99999
    with pytest.raises(ValueError,match="cross-section"):
        b.assign(r,pcm(100,b.SEGMENT-1,b.SEGMENT+100,2*b.SEGMENT+100))


def test_bad_archive_rejected_before_materialization(tmp_path):
    p=tmp_path/"fake.tar.gz";p.write_bytes(b"not the archive")
    with pytest.raises(ValueError,match="retained archive identity"):
        b.retained(p,tmp_path/"retained",create=True)
    assert not (tmp_path/"retained").exists()
