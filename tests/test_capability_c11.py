from copy import deepcopy
import pytest
from scripts.capability_c11 import (chunk_cues,join_cues,reason_plan,paired,window_output,contract)
from scripts.capability_c8_runtime import messages

def test_chunk_complete_cues_and_no_silent_truncation():
    cues=[{"text":"<i>abc</i>"},{"text":"def"},{"text":"ghij"}]
    chunks=chunk_cues(cues,[0,1,2],7,3)
    assert chunks==[[0,1],[2]]
    assert join_cues(cues,chunks[0])=="abc\ndef"
    assert chunk_cues(cues,[0,1,2],7,1) is None
    assert chunk_cues(cues,[2],3,3) is None

def test_reason_counterbalance_and_context_no_reference():
    w={"id":"w","parent":"p","language":"ja","source":"source","source_context":{"before":"before","after":"after"},
       "unit_ids":["u"],"reference":"MUST NEVER REACH CANDIDATE"}
    source={"windows":[w],"code_sha":"0"*40,"release_sha256":"0"*64}
    mt={m:{"u":{"state":"succeeded","receipt":{"result":{"text":m}}}} for m in ("riva","plamo")}
    plan=reason_plan(source,mt,contract())
    rows=plan["requests"][4:]
    assert len(rows)==4
    assert rows[0]["mapping"]==rows[2]["mapping"]
    assert rows[0]["mapping"]["A"]==rows[1]["mapping"]["B"]
    assert "source_context" not in rows[0]["request"]
    assert rows[2]["request"]["source_context"]==w["source_context"]
    assert "MUST NEVER REACH CANDIDATE" not in str(plan)
    assert "Translate only" in messages(rows[2]["request"])[0]["content"]
    assert "Translate only" not in messages(rows[0]["request"])[0]["content"]
    mt["plamo"]["u"]["receipt"]["result"]["text"]="riva"
    assert len(reason_plan(source,mt,contract())["requests"])==4

def test_missing_chunk_not_scored_as_complete():
    assert window_output({"unit_ids":["a","b"]},{"a":{"state":"succeeded","receipt":{"result":{"text":"a"}}}}) is None

def test_paired_reference_metrics_preserve_denominator():
    a=[{"token_multiset_f1":.1,"character_ngram_multiset_f1":None}]
    b=[{"token_multiset_f1":.2,"character_ngram_multiset_f1":.5}]
    assert paired(a,b)["token_multiset_f1"]["challenger_higher"]==1
    assert paired(a,b)["character_ngram_multiset_f1"]["n"]==0


def test_cgroup_memory_survives_missing_io(monkeypatch,tmp_path):
    from scripts import capability_c9_qwen4 as q
    (tmp_path/"memory.current").write_text("123\n")
    (tmp_path/"memory.peak").write_text("456\n")
    (tmp_path/"cgroup.procs").write_text("1234\n")
    monkeypatch.setattr(q,"cg_path",lambda _:tmp_path)
    assert q.cgroup_stats("/synthetic.service")=={"memory_current_bytes":123,"memory_peak_bytes":456,
            "io_read_bytes":None,"members":1}


def test_source_preparation_never_reads_reference(tmp_path):
    from scripts.capability_c11 import source_plan
    from scripts.capability_c10 import project_windows
    from scripts.capability_eval import digest,write_private
    tmp_path.chmod(0o700)
    parent={"split":"validation","recording_identity_sha256":"a"*64,"language":"ja","duration_ms":100000,
            "windows":[{"start_ms":10000,"end_ms":50000,"context_ms":8000}]}
    cues=[{"start_ms":5000,"end_ms":7000,"text":"前"},{"start_ms":11000,"end_ms":14000,"text":"こんにちは"},
          {"start_ms":51000,"end_ms":53000,"text":"後"}]
    src={"cues":cues,"windows":project_windows(cues,parent["windows"])}
    d=tmp_path/"validation-private";d.mkdir(mode=0o700)
    folder=d/digest(parent)[:24];folder.mkdir(mode=0o700)
    write_private(folder/"source-private.json",src)
    # No English file at all. Source preparation is independent of its bytes.
    c=deepcopy(contract());c["policy"]["windows"]=1
    plan=source_plan(tmp_path,[(parent,{"private_source_sha256":digest(src)})],c,"0"*40,"0"*64)
    assert plan["requests"][0]["request"]["owners"][0]["source"]=="こんにちは"
    assert plan["windows"][0]["source_context"]=={"before":"前","after":"後"}
    assert not (folder/"reference-private.json").exists()

def test_temporal_overlap_union_is_clipped_and_not_double_counted():
    from scripts.capability_c11 import temporal_coverage
    a=[{"start_ms":0,"end_ms":30},{"start_ms":20,"end_ms":50}]
    b=[{"start_ms":40,"end_ms":70},{"start_ms":60,"end_ms":100}]
    assert temporal_coverage(a,b,{"start_ms":10,"end_ms":80})=={"source_ms":40,"reference_ms":40,"overlap_ms":10}
    assert temporal_coverage(a,b,{"start_ms":0,"end_ms":40})["overlap_ms"]==0


def test_parent_range_missing_values():
    from scripts.capability_c11 import parent_range
    assert parent_range([{"token_multiset_f1":.1,"character_ngram_multiset_f1":None},
                         {"token_multiset_f1":.3,"character_ngram_multiset_f1":None}])=={
        "token_multiset_f1":{"min":.1,"max":.3},"character_ngram_multiset_f1":{"min":None,"max":None}}
