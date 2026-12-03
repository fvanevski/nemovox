"""Reference-only annotation and alignment regressions. No semantic oracle claims."""
import pytest

from scripts import reference_modality as r


def cue(i,s,e,text,style=""):
    return {"id":f"c{i:05d}","start":s,"end":e,"raw":text,"style":style}


def rules(styles=None, unmarked=True):
    return {"styles":styles or {},"unmarked_dialogue":unmarked,"basis":"Synthetic admitted convention"}


def row(text,start=10.,end=14.):
    return {"id":"u","source_text":text,"source_start":start,"source_end":end}


def test_srt_ass_parser_and_styles():
    assert r.parse("1\n00:00:01,000 --> 00:00:03,500\n♪ song ♪\n","subrip")[0]["end"]==3.5
    a="[Events]\nFormat: Layer, Start, End, Style, Text\nDialogue: 0,0:00:01.00,0:00:03.50,Lyrics,hello, world\n"
    c=r.parse(a,"ass")
    assert c[0]["raw"]=="hello, world"
    assert r.annotate(c,rules({"Lyrics":"song"},False))[0]["mode"]=="song"
    with pytest.raises(ValueError):
        r.parse("1\n00:00:02,000 --> 00:00:01,000\nbad\n","subrip")


def test_markers_and_unqualified_styles():
    c=r.annotate([cue(1,0,1,"♪歌です♪"),cue(2,1,2,"♪歌です♪\n話す"),
                  cue(3,2,3,"<i>offscreen</i>"),cue(4,3,4,"[music]"),
                  cue(5,4,5,"lyrics","Unreviewed")],rules(unmarked=False))
    assert [x["mode"] for x in c]==["song","unknown","unknown","unknown","unknown"]
    assert r.annotate([cue(1,0,1,"<i>speech</i>")],rules())[0]["mode"]=="dialogue"


def test_same_language_exact_song_not_editorial_omission():
    src=r.annotate([cue(1,9,15,"♪きみの未来を信じる♪")],rules())
    other=r.annotate([cue(1,30,32,"Hello there")],rules())
    u=row("君の未来を信じる")
    assert r.align(u,src,other,True,[])["label"]!="song_only_ineligible"
    u=row("きみの未来を信じる")
    d=r.align(u,src,other,True,[])
    assert d["modality"]=="song_linked" and d["editorial_status"]=="reference_omitted_song"
    assert d["label"]=="other_or_unassessed"
    assert r.align(u,src,other,True,[{"source_cue_ids":["c00001"]}])["label"]=="song_only_ineligible"
    assert r.align(u,src,other,False,[{"source_cue_ids":["c00001"]}])["label"]!="song_only_ineligible"


def test_competing_dialogue_and_destination_content_block_exclusion():
    src=r.annotate([cue(1,9,15,"♪きみの未来を信じる♪"),cue(2,11,12,"待ってください")],rules())
    other=r.annotate([cue(1,30,32,"Hello there")],rules())
    u=row("きみの未来を信じる")
    ed=[{"source_cue_ids":["c00001"]}]
    assert r.align(u,src,other,True,ed)["label"]=="mixed_or_uncertain"
    src=src[:1]
    other=r.annotate([cue(1,10,13,"A line of meaningful singing")],rules())
    assert r.align(u,src,other,True,ed)["label"]=="mixed_or_uncertain"


def test_adjacent_cues_exact_link_and_no_overlap_double_count():
    src=r.annotate([cue(1,10,12,"♪きみの未来♪"),cue(2,12,14,"♪を信じる♪")],rules())
    assert r.align(row("きみの未来を信じる"),src,[],True,[])["modality"]=="song_linked"
    assert r.coverage((10,14),[cue(1,10,12,"x"),cue(2,10,12,"x")])==.5
    assert r.align(row("未来"),src,[],True,[])["modality"]!="song_linked"


def test_timing_sensitivity_and_unknown_exclusion_accounted():
    src=r.annotate([cue(1,10,12.85,"♪きみの未来を信じる♪")],rules())
    ordinary=r.annotate([cue(1,30,31,"Dialogue")],rules())
    assessment=r.assess([row("きみの未来を信じる")],src,ordinary,True,[{"source_cue_ids":["c00001"]}])
    assert assessment[0]["primary"]["label"]=="song_only_ineligible"
    assert assessment[0]["label"]=="mixed_or_uncertain"
    summary=r.summarize([{"occurrence_id":"u","arms":{"local":True}}],assessment,["local"])
    assert summary["arms"]["local"]["exclusions_without_positive_editorial_evidence"]==["u"]


def test_reviewed_leading_convention_and_ambiguous_repeated_song():
    rs={**rules(unmarked=False),"lyric_marker_mode":"leading_each_line"}
    cues=r.annotate([cue(1,9,15,"♪きみの未来を信じる"),cue(2,9,15,"♪きみの未来を信じる")],rs)
    assert all(c["mode"]=="song" for c in cues)
    ordinary=r.annotate([cue(1,30,31,"dialogue")],rules())
    assert r.align(row("きみの未来を信じる"),cues,ordinary,True,
                   [{"source_cue_ids":["c00001","c00002"]}])["label"]!="song_only_ineligible"


def test_translated_reference_is_only_temporal_native_witness():
    cues=r.annotate([cue(1,9,15,"♪ I believe in your future ♪")],rules())
    v=r.align(row("きみの未来を信じる"),cues,[],False,[])
    assert v["modality"]=="song_temporal_only" and v["label"]=="other_or_unassessed"
    assert v["temporal_song_ids"]==["c00001"]
