"""#53 C: frozen connected interpretation experiment, no acquisition or new MT.

Both arms call the real current native reviewer and exact #52 comparator.
Baseline omits only the review-only candidate nomination and consequent
conditional guidance. No legacy production mode, source rewriting or new
model pass. All real dialogue remains in the private handback.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile
from unittest.mock import patch

import httpx

from nvidia_transcribe import connected_units as cu
from nvidia_transcribe import source_recovery_runtime as rt
from nvidia_transcribe.moss_recording import validate_moss_contract, build_native_recording
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client, ResourceLifecycleError
from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
from scripts.evaluate_comparator_ownership import authenticate_source, dump, read, sha

ARCHIVE_SHA = "38fc0c46fbbbef0a549129f4f3dffbf5ae2b61a7192146189734d4707a1c7604"
MEMBERS = {
    "dotsr": ("dotsr-intake.json","1bff6e0be8ee3921f6b18cc015c00e881c0be176c33d88cbfe68da54da280514"),
    "botg": ("botg-intake.json","3922e5d66bb9b57e5b207b1f9da03b7a645f78d6c159038ad478d85679cd833e"),
}
SCHEMA = "nemovox-issue53-passage-freeze/v1"


def verify(path, expected):
    if sha(path)!=expected:
        raise ValueError("Frozen file digest mismatch: "+str(Path(path).name))


def load_archive(path):
    verify(path, ARCHIVE_SHA)
    result={}
    with tarfile.open(path,"r:gz") as archive:
        for key,(name,expected) in MEMBERS.items():
            entries=[m for m in archive.getmembers() if m.name==name]
            if len(entries)!=1 or not entries[0].isfile():
                raise ValueError("Missing or duplicate admitted intake")
            raw=archive.extractfile(entries[0]).read()
            if hashlib.sha256(raw).hexdigest()!=expected:
                raise ValueError("Intake digest mismatch")
            item=json.loads(raw)
            if item["schema"]!="nemovox-issue53-acoustic-intake/v1" or item["production_admission"] is not False:
                raise ValueError("Unexpected historical intake")
            source=deepcopy(item["candidate_contract"])
            # The exact A+B handback is historical evidence, not an admitted
            # production candidate. Restore accepted source evidence view.
            del source["source_interpretation"]["acquisition"]["retained_acoustic_advisory"]
            del source["source_quality"]["source_recovery"]["retained_acoustic_advisory"]
            rt.validate_interpretation(source)
            rows=deepcopy(item["primary_rows"])
            if (source["source"]["content_sha256"]!=item["recording_sha256"]
                    or rt.row_projection(rows)!=rt.row_projection(source["utterances"])
                    or any(r["translated_text"]!=r["machine_translated_text"] for r in rows)
                    or source["source_interpretation"]["decisions"]!=item["admitted_source_decisions"]):
                raise ValueError("Historical selected source/primary binding mismatch")
            cu.groups(rows)
            result[key]={"source_contract":source,"primary_rows":rows,
                "historical_review":item["historical_review"],
                "recording_sha256":item["recording_sha256"],"exposure":"development_exposed",
                "intake_sha256":expected}
    return result


def synthetic_control(report):
    # Original, deliberately constructed text fixture: not audio, not Riva
    # evidence, not an independent recording. The primary strings are fixed
    # challenge alternatives. Actual proposal/comparator responses are live.
    generation={"text":"[1][S0]Il ne faut pas.[2][2.1][S0]Que tu lui donnes le dossier.[4]"
                "[8][S0]Le pharmacien a appelé le médecin.[10]"
                "[10.1][S0]Le médecin a rappelé la patiente.[12]"
                "[16][S1]Vous avez remis le dossier à Léa ?[18]"
                "[18.1][S2]Non, elle me l'a rendu.[20]",
                "generated_tokens":120,"max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072}
    source=build_native_recording({"path":"synthetic-control.wav","content_sha256":digest(generation),
            "selected_audio_stream":0},"fr",{"model":"synthetic fixture"},generation,25.,"synthetic")
    validate_moss_contract(source)
    english=["You must not.","That you give him the file.",
             "The pharmacist called the doctor.","The doctor called the patient back.",
             "Did you give the file to Léa?","No, she gave it back to me."]
    rows=[]
    for row,text in zip(source["utterances"],english,strict=True):
        r={**row,"translated_text":text,"machine_translated_text":text}
        r["translation_unit"]=cu.selected_unit([r],jointly_adjudicated=False)
        rows.append(r)
    return {"source_contract":source,"primary_rows":rows,"historical_review":deepcopy(report),
            "recording_sha256":None,"exposure":"novel_synthetic_control",
            "fixture_identity":digest({"source":generation,"primary":english})}


def inventory(item):
    rows=item["primary_rows"]
    candidate=cu.bind_review_passages(rows)
    if rt.row_projection(candidate)!=rt.row_projection(rows):
        raise ValueError("Nomination changed source")
    for a,b in zip(rows,candidate,strict=True):
        if {k:v for k,v in a.items() if k!="translation_unit_candidate"}!={
                k:v for k,v in b.items() if k!="translation_unit_candidate"}:
            raise ValueError("Nomination changed noncandidate data")
    pairs=[]
    admitted={tuple(cu.uid(candidate[i]) for i in g) for g in cu.groups(candidate)
              if len(g)>1 and cu.is_review_passage(candidate[g[0]].get("translation_unit_candidate"))}
    for a,b in zip(rows,rows[1:]):
        ids=[cu.uid(a),cu.uid(b)]
        reasons=cu.boundary_reasons([a],b,rows)
        pairs.append({"target_ids":ids,"exclusions":reasons,
                      "review_passage_nominated":tuple(ids) in admitted,
                      "disposition":("nominated" if tuple(ids) in admitted else
                          "displaced_by_disjoint_partition" if reasons==["terminal_punctuation"] else "not_eligible")})
    def packed_batches(rows):
        ranges=[]
        batch=item["historical_review"]["batch_size"]
        for block in cu.groups(rows):
            lo,hi=block[0],block[-1]+1
            if ranges and ranges[-1][1]==lo and hi-ranges[-1][0]<=batch:
                ranges[-1]=(ranges[-1][0],hi)
            else:
                ranges.append((lo,hi))
        return [list(x) for x in ranges]
    return candidate,{"boundary_count":len(pairs),"exclusion_counts":dict(Counter(x for p in pairs for x in p["exclusions"])),
        "baseline_full_batch_ranges":packed_batches(rows),"candidate_full_batch_ranges":packed_batches(candidate),
        "punctuation_only":sum(p["exclusions"]==["terminal_punctuation"] for p in pairs),
        "nominated":len(admitted),"boundaries":pairs}


def freeze(args):
    items=load_archive(args.archive)
    items["synthetic"]=synthetic_control(items["dotsr"]["historical_review"])
    matrices={}
    for key,item in items.items():
        item["candidate_rows"],matrices[key]=inventory(item)
    if (matrices["dotsr"]["punctuation_only"]!=42 or matrices["botg"]["punctuation_only"]!=14
            or matrices["dotsr"]["nominated"]!=29 or matrices["botg"]["nominated"]!=11):
        raise ValueError("Candidate eligibility inventory differs from Central predeclared replay")
    plan=read(args.plan)
    if plan.get("schema")!="nemovox-issue53-passage-plan/v1" or not 1<=len(plan["cases"])<=8:
        raise ValueError("Invalid frozen cohort plan")
    seen=set()
    for spec in plan["cases"]:
        key=spec["recording"]
        item=items[key]
        ids=spec["target_ids"]
        if (not isinstance(ids,list) or not ids or len(ids)!=len(set(ids))
                or any((key,x) in seen for x in ids)):
            raise ValueError("Missing, repeated or invalid target")
        seen.update((key,x) for x in ids)
        positions=[i for i,r in enumerate(item["primary_rows"]) if cu.uid(r) in ids]
        if ([cu.uid(item["primary_rows"][i]) for i in positions]!=ids
                or positions!=list(range(positions[0],positions[-1]+1))
                or len(ids)>item["historical_review"]["batch_size"]):
            raise ValueError("Expected exact contiguous cohort in one review batch")
        for arm in ("primary_rows","candidate_rows"):
            for group in cu.groups(item[arm]):
                members={cu.uid(item[arm][i]) for i in group}
                if members & set(ids) and not members<=set(ids):
                    raise ValueError("Incomplete atomic cohort")
        selected=[r for r in item["candidate_rows"] if cu.uid(r) in ids]
        has_passage=any(cu.is_review_passage(r.get("translation_unit_candidate")) for r in selected)
        if has_passage!=(spec["role"]!="distinct_turn_control"):
            raise ValueError("Unexpected selected passage nomination")
        if spec["role"] not in ("dependency","complete_clause_control","distinct_turn_control","ambiguous","synthetic_mixed"):
            raise ValueError("Unknown cohort role")
    if not any(s["recording"]=="synthetic" for s in plan["cases"]):
        raise ValueError("Novel constructed control required")
    frozen={"schema":SCHEMA,"source_commit":args.expected_commit,"archive_sha256":ARCHIVE_SHA,
            "plan_sha256":sha(args.plan),"plan":plan,"items":items,"eligibility":matrices}
    dump(args.output,frozen)
    print(json.dumps({"freeze_sha256":sha(args.output),"matrices":{k:{x:v for x,v in m.items() if x!="boundaries"}
                      for k,m in matrices.items()},"case_count":len(plan["cases"])}))


def settings(item, resource, glossary):
    report=item["historical_review"]
    policy=report["review_policy"]
    if resource.fingerprint()!=report["resource_fingerprint"] or glossary.digest()!=report["glossary_digest"]:
        raise ValueError("Review resource or glossary differs from authenticated retained history")
    return TranslationReviewConfig(profile=report["profile"],style=report["style"],
        target_language=policy["target_language"],context_utterances_before=policy["context_before"],
        context_utterances_after=policy["context_after"],batch_size=report["batch_size"],
        base_url=resource.endpoint,model=resource.model,resource_fingerprint=resource.fingerprint(),
        api_key=resource.credential(),timeout_s=600.,max_tokens=policy["max_tokens"],
        temperature=policy["temperature"],reasoning_effort=policy["reasoning_effort"],
        wire_protocol=policy["wire_protocol"],thinking_budget=policy["thinking_budget"],
        context_mode=report["recording_context_receipts"][0]["representation"],
        context_max_bytes=160000,max_evidence_requests_per_batch=0)


def arm(client, item, ids, config, glossary, out, candidate, *, seed_checkpoint=None):
    out.mkdir(mode=0o700,exist_ok=False)
    source=deepcopy(item["source_contract"])
    rows=deepcopy(item["candidate_rows"] if candidate else item["primary_rows"])
    if seed_checkpoint is not None:
        (out/"translation-review.checkpoint.json").write_bytes(seed_checkpoint)
    wire=[]
    original=httpx.Client.send
    def observe(self, request, *args, **kwargs):
        if not request.url.path.endswith("/messages"):
            return original(self,request,*args,**kwargs)
        body=request.content
        entry={"request_hex":body.hex(),"request_sha256":hashlib.sha256(body).hexdigest()}
        wire.append(entry)
        response=original(self,request,*args,**kwargs)
        raw=response.read()
        entry.update(status=response.status_code,response_hex=raw.hex(),
                     response_sha256=hashlib.sha256(raw).hexdigest())
        return response
    kwargs={"source_language":source["source_language"],"config":config,"glossary":glossary,
        "text_client":client,"target_utterance_ids":ids,
        "checkpoint_path":out/"translation-review.checkpoint.json"}
    try:
        with patch.object(httpx.Client,"send",observe):
            result, report=review_translated_utterances(rows,**kwargs)
        dump(out/"report.json",report)
        if rt.row_projection(result)!=rt.row_projection(rows) or [r["machine_translated_text"] for r in result]!=[r["machine_translated_text"] for r in rows]:
            raise ValueError("Source or primary MT mutated")
        if any(r!=old for old,r in zip(rows,result) if cu.uid(old) not in ids):
            raise ValueError("Read-only occurrence mutated")
        contract={**source,"utterances":result,"translation_review":report}
        rt.validate_interpretation(contract)
        dump(out/"translated.contract.json",contract)
        if report.get("resource_blocked_reason"):
            raise ResourceLifecycleError(report["resource_blocked_reason"],"Review resource unavailable")
        if report["status"]!="completed":
            return False
        checkpoint_sha=sha(kwargs["checkpoint_path"])
        class NoCalls:
            def complete(self,**kw):
                raise AssertionError("Completed continuation attempted inference")
        again,resume=review_translated_utterances(rows,**{**kwargs,"text_client":NoCalls()})
        if again!=result or resume["api_calls"] or sha(kwargs["checkpoint_path"])!=checkpoint_sha:
            raise ValueError("Current review continuation changed")
        dump(out/"resume.json",resume)
        render=render_subtitles(contract,output_dir=out,episode_stem="qualification",
            config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
        if render["no_renderable_dialogue"]:
            raise ValueError("No physical output")
        files={fmt:sha(path) for fmt,path in render["outputs"].items()}
        repeated=render_subtitles(contract,output_dir=out,episode_stem="qualification",
            config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
        if (files!={fmt:sha(path) for fmt,path in repeated["outputs"].items()}
                or any(render[k]!=repeated[k] for k in ("cue_lineage","srt_cue_lineage"))):
            raise ValueError("Frozen selected output did not reproduce")
        dump(out/"render.json",{"file_sha256":files,"render":render,"scope":"selected cohort plus unchanged primary context"})
        for key in ("cue_lineage","srt_cue_lineage"):
            lineage=render[key]
            for uid in ids:
                if not any(r.get("disposition")=="displayed" and
                           (uid==r.get("occurrence_id") or uid in (r.get("display_occurrence_ids") or []))
                           for r in lineage):
                    raise ValueError("Selected target not physically delivered")
        # A review-only pair can share semantic adjudication, but never the
        # renderer's existing jointly-adjudicated display privileges.
        review_only={cu.uid(r) for r in result if cu.is_review_passage(r.get("translation_unit_candidate"))}
        for r in render["cue_lineage"]:
            if r.get("occurrence_id") in review_only and (
                    len(r.get("display_occurrence_ids") or [r["occurrence_id"]])>1
                    or r.get("display_text_segments")):
                raise ValueError("Review-only passage acquired display ownership")
        return bool(wire) and all(w.get("status")==200 for w in wire)
    finally:
        dump(out/"wire.json",wire)


def first_proposal(path):
    checkpoint = read(path)
    for wrapped in checkpoint["records"].values():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"]:
            raise ValueError("Invalid matched checkpoint record")
        for key, request in record["requests"].items():
            if digest(request) != key:
                raise ValueError("Invalid matched request digest")
            if request["stage"] == "proposal":
                return key, request
    raise ValueError("Missing actual initial proposal request")


def verify_initial_pair(baseline_dir,candidate_dir,item,ids):
    bkey,baseline=first_proposal(baseline_dir/"translation-review.checkpoint.json")
    ckey,candidate=first_proposal(candidate_dir/"translation-review.checkpoint.json")
    expected=deepcopy(baseline["messages"])
    payload=json.loads(expected[-1]["content"])
    if [r["utterance_id"] for r in payload["target_utterances"]]!=ids:
        raise ValueError("Unexpected actual cohort")
    records={cu.uid(r):r.get("translation_unit_candidate") for r in item["candidate_rows"]}
    changed=[]
    for key in ("context_before","target_utterances","context_after"):
        for r in payload[key]:
            cand=records[r["utterance_id"]]
            if cu.is_review_passage(cand):
                if r.get("connected_hypothesis") is not None:
                    raise ValueError("Review-only nomination overwrote existing candidate")
                r["connected_hypothesis"]=cand
                changed.append({"section":key,"id":r["utterance_id"],"candidate_id":cand["candidate_id"]})
    if any(x["section"]=="target_utterances" for x in changed):
        if expected[0]["content"].count(cu.PASSAGE_PROPOSAL_BASE)!=1:
            raise ValueError("Unexpected accepted baseline prompt")
        expected[0]["content"]=expected[0]["content"].replace(cu.PASSAGE_PROPOSAL_BASE,cu.PASSAGE_PROPOSAL)
    expected[-1]["content"]=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    if expected!=candidate["messages"] or baseline["schema"]!=candidate["schema"]:
        raise ValueError("Actual proposal changes exceed declared intervention")
    return {"baseline_request_sha256":bkey,"candidate_request_sha256":ckey,
            "changed_candidate_records":changed,"exact_declared_delta":True,
            "scope":"initial proposal; subsequent exact allocation depends on actual proposals"}


def run(args):
    verify(args.frozen,args.freeze_sha256)
    frozen=read(args.frozen)
    if frozen["schema"]!=SCHEMA or frozen["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong sealed experiment identity")
    cases=frozen["plan"]["cases"]
    items=frozen["items"]
    for item in items.values():
        actual,matrix=inventory(item)
        if actual!=item["candidate_rows"]:
            raise ValueError("Frozen candidate no longer reproduces nomination")
    resource=load_model_resources(args.model_resources).resolve("translation_review",resource_name=args.review_resource)
    glossary=load_glossary(args.glossary)
    configs=[settings(items[spec["recording"]],resource,glossary) for spec in cases]
    if len({c.reasoning_effort for c in configs})!=1:
        raise ValueError("Mixed review settings")
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    results=[]
    with managed_text_client(ModelLifecycle(),resource,timeout_s=600.,
        reasoning_effort=configs[0].reasoning_effort,wire_protocol="ninfer_messages") as client:
        for i,(spec,cfg) in enumerate(zip(cases,configs,strict=True)):
            item=items[spec["recording"]]
            for label in (("baseline","candidate") if i%2==0 else ("candidate","baseline")):
                path=out/f"{i:02d}-{label}"
                try:
                    ok=arm(client,item,set(spec["target_ids"]),cfg,glossary,path,label=="candidate")
                except ResourceLifecycleError as exc:
                    results.append({"case":i,"arm":label,"structural_pass":False,"resource_blocked":True})
                    dump(out/"outcomes.json",{"outcomes":results,"production_admission":False})
                    raise
                except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,httpx.HTTPError) as exc:
                    dump(path/"error.json",{"type":type(exc).__name__,"message":str(exc)[:500]})
                    ok=False
                results.append({"case":i,"arm":label,"structural_pass":ok})
            try:
                proof=verify_initial_pair(out/f"{i:02d}-baseline",out/f"{i:02d}-candidate",item,spec["target_ids"])
                dump(out/f"{i:02d}-initial-pair.json",proof)
                ok=True
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                dump(out/f"{i:02d}-initial-pair-error.json",{"type":type(exc).__name__,"message":str(exc)[:500]})
                ok=False
            results.append({"case":i,"arm":"initial_pair","structural_pass":ok})
    verify(args.frozen,args.freeze_sha256)
    authenticate_source(args.expected_commit)
    dump(out/"outcomes.json",{"outcomes":results,"production_admission":False})
    if not all(x["structural_pass"] for x in results):
        raise SystemExit(1)


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    for name,fields in (("freeze",("archive","plan","output")),("run",("frozen","freeze-sha256","model-resources","output"))):
        cmd=sub.add_parser(name)
        cmd.add_argument("--expected-commit",required=True)
        for field in fields:
            cmd.add_argument("--"+field,required=True)
        if name=="run":
            cmd.add_argument("--review-resource")
            cmd.add_argument("--glossary")
    args=p.parse_args()
    authenticate_source(args.expected_commit)
    {"freeze":freeze,"run":run}[args.mode](args)


if __name__=="__main__":
    main()
