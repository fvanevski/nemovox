from pathlib import Path
from copy import deepcopy
import pytest
from scripts.capability_eval import digest
from scripts.capability_c10 import (contract, windows, select_candidates, parse_srt, project_windows,
    classify, extract, recording_alias, roster_summary, track_from, sidecars)

def policy():return contract()["policy"]

def candidate(series,episode,lang="ja",tier="dual_text",record=None):
    return {"series":"name:"+series,"series_name":series,"record":record or series+str(episode),
        "season":1,"episode":episode,"language":lang,"tier":tier,
        "identity_basis":"filename_provisional","path":"/fake/"+series+str(episode),
        "stat":[1,episode+100*ord(series[0]),100,1,1]}

def test_prospective_selection_balanced_and_deduplicated():
    p=policy();rows=[candidate(chr(97+i),i+1) for i in range(8)]
    dup=deepcopy(rows[0]);dup.update(record="different-plex-guid",path="/fake/duplicate",stat=[2,4,100,1,1])
    chosen=select_candidates(rows+[dup],p)
    assert chosen==select_candidates(list(reversed(rows+[dup])),p)
    assert len(chosen)==6
    assert len({recording_alias(r) for _,r in chosen})==6
    a={r["series_name"] for s,r in chosen if s=="validation"}
    b={r["series_name"] for s,r in chosen if s=="holdout"}
    assert not a&b

def test_windows_metadata_only_nonoverlap():
    w=windows(1200000,policy())
    assert len(w)==10 and all(x["end_ms"]-x["start_ms"]==40000 for x in w)
    assert all(a["end_ms"]+16000<=b["start_ms"] for a,b in zip(w,w[1:]))
    with pytest.raises(ValueError):windows(60000,policy())

def test_track_exclusions_and_language_uncertainty():
    p=policy()
    def stream(i,typ,lang,codec,title=""):
        return {"index":i,"codec_type":typ,"codec_name":codec,"tags":{"language":lang,"title":title},"disposition":{}}
    row={"original_language":None,"hint":"ja"}
    streams=[stream(0,"audio","jpn","aac"),stream(1,"subtitle","eng","subrip","Signs & Songs"),
             stream(2,"subtitle","eng","subrip"),stream(3,"subtitle","jpn","ass")]
    result,err=classify(row,streams,1200000,p,[])
    assert err is None and result["english_track"]["index"]==2 and result["tier"]=="dual_text"
    assert result["english_track"]["provenance"]=="UNKNOWN"
    result,err=classify(row,streams+[stream(4,"audio","fra","aac")],1200000,p,[])
    assert result is None and err=="original_language_unresolved"
    result,err=classify(row,streams[:2],1200000,p,[])
    assert result is None and err=="no_eligible_english_text"

def test_sidecar_exact_basename_and_forced(tmp_path):
    p=tmp_path/"Episode.mkv";p.touch()
    for n in ("Episode.en.srt","Episode.ja.ass","Episode.en.forced.srt","Episode2.en.srt","Episode.srt"):
        (tmp_path/n).touch()
    tracks=sidecars(p,policy())
    assert len(tracks)==3 and sum(t["excluded"] for t in tracks)==1

def test_srt_overlap_preserves_many_to_many():
    cues=parse_srt(b"1\n00:00:01,000 --> 00:00:03,000\nA\n\n2\n00:00:02,000 --> 00:00:05,000\nB\n")
    w=[{"start_ms":2500,"end_ms":3500,"context_ms":8000}]
    assert project_windows(cues,w)[0]["core"]==[0,1]
    with pytest.raises(ValueError):parse_srt(b"not a subtitle")

def test_holdout_extraction_is_rejected_before_io():
    with pytest.raises(ValueError,match="holdout_extraction_forbidden"):
        extract({"split":"holdout"},None,[],"missing")

def test_parent_commitment_is_not_specimen_or_qualification():
    r={"parents":[],"selection_failures":{},"exposure_coverage":"unknown"}
    s=roster_summary(r,policy())
    assert s["qualification"] is False and s["specimen_commitment"]=="NOT_ESTABLISHED"
    assert s["hosted_processing"]=="NOT_AUTHORIZED"


def test_timing_overlap_not_one_to_one():
    from scripts.capability_c10 import temporal_overlap_counts
    a=[{"start_ms":100,"end_ms":900},{"start_ms":200,"end_ms":300},{"start_ms":1000,"end_ms":1200}]
    b=[{"start_ms":250,"end_ms":400},{"start_ms":800,"end_ms":950}]
    assert temporal_overlap_counts(a,b)=={"source_cues_with_temporal_overlap":2,"english_cues_with_temporal_overlap":2}

def test_provenance_observation_requires_exact_track_and_basis():
    from scripts.capability_c10 import provenance_template,provenance_summary
    r={"parents":[{"language":"fr","split":"validation","source_track":None,"english_track":{"index":3}}]}
    d=provenance_template(r)
    assert provenance_summary(r,d)["groups"]["fr"]["validation"]["english_track"]["unknown"]==1
    bad=deepcopy(d);bad["rows"][0]["origin"]="professional_claim_documented"
    with pytest.raises(ValueError):provenance_summary(r,bad)
    bad["rows"][0]["basis"]="test fixture only: publisher documentation"
    assert provenance_summary(r,bad)["qualification"] is False
    bad["rows"][0]["track_sha256"]="0"*64
    with pytest.raises(ValueError):provenance_summary(r,bad)


def test_input_discovery_disabled_on_both_paths():
    from scripts.capability_c10 import probe_argv,extract_argv,SUBTITLE_DECODERS
    probe=probe_argv("/bin/ffprobe","/private/movie.mkv")
    assert probe.count("-nofind_stream_info")==1
    assert not {"-find_stream_info","-show_frames","-show_packets","-count_frames","-analyze_frames"}&set(probe)
    assert probe[-1]=="/private/movie.mkv"
    args=extract_argv("/bin/ffmpeg","/private/movie.mkv","0:2")
    assert args.count("-nofind_stream_info")==1
    assert all(args.index(opt)<args.index("-i") for opt in ("-nofind_stream_info","-vn","-an","-dn","-codec_whitelist"))
    assert args[args.index("-codec_whitelist")+1]==SUBTITLE_DECODERS
    assert "srt" in SUBTITLE_DECODERS.split(",")
    assert not {"h264","hevc","aac","pcm_s16le"}&set(SUBTITLE_DECODERS.split(","))
    assert args[args.index("-map")+1]=="0:2"
    with pytest.raises(ValueError):extract_argv("/bin/ffmpeg","/private/movie.mkv","0")

def test_header_duration_fallback_no_analysis():
    from scripts.capability_c10 import media_duration
    assert media_duration({"format":{"duration":"100.5"},"streams":[]})==(100500,"container_duration")
    assert media_duration({"format":{},"streams":[{"codec_type":"video","duration":"120"},
        {"codec_type":"audio","duration":"119.5"},{"codec_type":"subtitle","duration":"999"}]})==(120000,"av_stream_duration")
    with pytest.raises(ValueError,match="duration_unavailable_without_stream_discovery"):
        media_duration({"format":{"duration":"N/A"},"streams":[{"codec_type":"audio","duration":"nan"}]})


def test_preserved_input_binding_before_path_resolution(tmp_path):
    import hashlib
    import json
    from scripts.capability_c10 import committed_input
    from scripts.capability_eval import canonical
    tmp_path.chmod(0o700)
    p=tmp_path/"inputs.json"
    data={"roots":[],"fixture":"public synthetic input"}
    raw=canonical(data)
    p.write_bytes(raw);p.chmod(0o600)
    h=hashlib.sha256(raw).hexdigest()
    c={"continuation":{"input_projection":{"bytes":len(raw),"raw_sha256":h,"canonical_sha256":digest(data)}}}
    assert committed_input(p,c)==data
    p.write_bytes(raw+b"\n")
    with pytest.raises(ValueError,match="preserved_input_raw_identity"):
        committed_input(p,c)
    p.write_bytes(raw)
    c["continuation"]["input_projection"]["canonical_sha256"]="0"*64
    with pytest.raises(ValueError,match="preserved_input_canonical_identity"):
        committed_input(p,c)
