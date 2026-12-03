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



def test_real_container_reference_isolation_and_native_scoring(tmp_path, monkeypatch):
    """Real FFmpeg and production native-contract path, synthetic acoustic labels only."""
    import subprocess
    from nvidia_transcribe.media import probe_media, extract_wav_segment
    from nvidia_transcribe.moss_recording import build_native_recording
    from nvidia_transcribe.speech_activity import _normalize
    from scripts import qualify_reference_modality as q

    # Unit fixture identity, not host exact-head qualification.
    identity={"head":"a"*40}
    monkeypatch.setattr(q,"identity",lambda expected: identity)
    src=tmp_path/"source.srt"
    dst=tmp_path/"ordinary.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:04,000\n♪きみの未来を信じる♪\n\n"
                   "2\n00:00:05,000 --> 00:00:07,000\n待ってください\n",encoding="utf-8")
    dst.write_text("1\n00:00:05,000 --> 00:00:07,000\nPlease wait.\n",encoding="utf-8")
    media=tmp_path/"fixture.mkv"
    subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                    "sine=frequency=440:sample_rate=16000:duration=10","-i",str(src),"-i",str(dst),
                    "-map","0:a","-map","1:s","-map","2:s","-c:a","pcm_s16le","-c:s","srt",
                    "-metadata:s:a:0","language=jpn","-metadata:s:s:0","language=jpn",
                    "-metadata:s:s:1","language=eng","-metadata","title=fixture-private-title",str(media)],
                    check=True,capture_output=True)
    inspection=tmp_path/"inspection"
    q.inspect(media,0,[1,2],inspection)
    spec=tmp_path/"admission.json"
    def track(index,language):
        return {"index":index,"language":language,"provenance":"synthetic fixture",
                "role_basis":"synthetic full-track role","coverage_scope":"full_dialogue","rules":rules()}
    q.write(spec,{"case_id":"fixture","exposure":"independent","selection_basis":"synthetic predeclared",
                  "source_language":"ja","language_evidence":"fixture, not acoustic truth",
                  "recording_independence":"synthetic distinct media",
                  "modality_track":track(1,"ja"),"ordinary_track":track(2,"en"),
                  "editorial_regions":[{"source_cue_ids":["c00001"],"observer":"fixture",
                      "qualification":"synthetic structural fixture","context_basis":"fixture",
                      "rationale":"synthetic positive editorial annotation"}]})
    survey=tmp_path/"survey.json"
    q.survey(inspection,spec,survey)
    assert q.read(survey)["regions"][0]["source_cue_ids"]==["c00001"]
    case=tmp_path/"case"
    q.prepare(inspection,spec,case,identity["head"])
    cohort=tmp_path/"cohort.json"
    q.seal_cohort([case],cohort,identity["head"])
    cand=case/"candidate"
    wav=cand/"input.wav"
    assert "title" not in (q.probe(wav)["format"].get("tags") or {})
    assert [p.name for p in sorted(cand.iterdir())]==["candidate.json","input.wav"]
    native=tmp_path/"native"
    native.mkdir()
    transient=tmp_path/"decoded.wav"
    info=probe_media(wav)
    duration=extract_wav_segment(wav,start_s=0,duration_s=info.duration_s,out_wav=transient)
    audio_sha=q.sha(transient)
    source={**info.to_dict(),"content_sha256":q.sha(wav)}
    resource={"fixture":"native"}
    generation={"text":"[1.5][S0]きみの未来を信じる[3.5] [5.25][S1]待ってください[6.75]",
                "generated_tokens":40,"max_new_tokens":4096,"prompt_len":20,"max_input_tokens":1000}
    recording=build_native_recording(source,"ja",resource,generation,duration,audio_sha)
    q.write(native/"recording.contract.json",recording)
    q.write(native/"native-dialogue.raw.json",generation)
    q.write(native/"manifest.json",{"key":{"media_sha256":source["content_sha256"],"stream":0,"resource":resource},
                "recording_sha256":q.sha(native/"recording.contract.json"),
                "generation_file_sha256":q.sha(native/"native-dialogue.raw.json"),
                "decoded_duration_s":duration,"audio_sha256":audio_sha})
    transient.unlink()
    activity=tmp_path/"activity.json"
    detector={"fixture":"activity"}
    raw={"duration_s":duration,"device":"cpu","event_intervals":{
        "speech":[[5,7]],"singing":[[1,4]],"music":[[0,4]]}}
    q.write(activity,{"key":{"media_sha256":source["content_sha256"],"stream":0,
        "audio_sha256":audio_sha,"decoded_duration_s":duration,"resource":detector},"raw":raw,
        "activity":_normalize(raw,duration=duration,audio_sha=audio_sha,identity=detector)})
    capture=tmp_path/"capture"
    q.capture(cand,native,activity,capture,identity["head"])
    score=tmp_path/"score"
    q.score(cohort,q.sha(cohort),"fixture",capture,q.sha(capture/"capture.json"),score,identity["head"])
    result=q.read(score/"score.json")
    assert result["native_summary"]["arms"]["region"]["supported_editorial_projection"]==["event-00000"]
    assert result["native_summary"]["arms"]["region"]["dialogue_excluded"]==[]
    assert result["native_summary"]["labels"]=={"song_only_ineligible":1,"dialogue":1}
    with (case/"reference/modality-annotated.json").open("a",encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ValueError,match="Reference evidence changed"):
        q.score(cohort,q.sha(cohort),"fixture",capture,q.sha(capture/"capture.json"),tmp_path/"bad",identity["head"])
