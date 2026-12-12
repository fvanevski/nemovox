"""Final #80 frozen controlled, native and physical qualification (not self-grading)."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from nvidia_transcribe import connected_units, pressure_conditioning
from nvidia_transcribe.caption_context import CAPTION_QUESTION
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (primary_rows, immutable, observe_runtime,
    lifecycle_projection)
from scripts.reference_qc import read, require, sha_file, write_new
from scripts.semantic_evidence import admit_source

from dataclasses import asdict, replace
from scripts.issue80_final_cases import CASES, PRESSURE, LINES, controlled, pressure, row
from scripts.issue80_final_media import RECIPES, SEGMENT_S, build_media, prepare_media

MODES=("off","compact","compact_source_first")
LIMITS={"reserved":120,"work_tokens":1000000,"native_wall_s":1500,"elapsed_s":3600}
ARM_LIMITS={"reserved":18,"work_tokens":160000,"native_wall_s":300}
RETAINED_SHA="618ff0b4f8b417a5a7e273c2916501c5e4a45544d0f69932de137d4a551ad067"
MEDIA_SHA="b5433a5649dca74c06a8427c6b880662a6bc9b60c955054a901bc0fc98880c43"
PRESENTATION_SHA="182eef0ef95bcf761081108d4d9029b970ce72abcb7a2e8d5e23560a3f5a19a6"

def bind_runtime(native,expected,path):
    receipt=native.execution_receipt
    write_new(path,{"identity":native.execution_fingerprint,"receipt":receipt,"expected":expected})
    require(native.execution_fingerprint==expected["identity"]
            and receipt["identity"]==expected["identity"]
            and receipt["binding"]==expected["binding"]
            and receipt["files"]==expected["files"],"Frozen campaign runtime drift")
class FixtureProvider:
    def __init__(self, observations):
        self.observations=observations
        self.identity=next(iter(observations.values()))["provider"]
        self.calls=0

    def collect(self, uid, request):
        require(uid in self.observations and request==self.observations[uid]["request"],
                "Unexpected fixture nomination")
        self.calls+=1
        return deepcopy(self.observations[uid])

    def restore(self, receipt):
        require(receipt==self.observations[receipt["target_id"]],"Fixture receipt changed")


class RetainedProvider(ReviewEvidenceProvider):
    def __init__(self, receipt, **kw):
        super().__init__(**kw)
        require(self.identity==receipt["provider"],"Incompatible retained provider identity")
        self.frozen=receipt
        self.restore(receipt)

    def collect(self, uid, request):
        require(uid==self.frozen["target_id"] and request==self.frozen["request"],
                "No acquisition authorized beyond exact retained receipt")
        old=self.telemetry["in_memory_reuses"]
        result=super().collect(uid,request)
        require(result==self.frozen and self.telemetry["in_memory_reuses"]==old+1,
                "Existing provider did not reuse exact admitted acquisition")
        return result

    def _visual(self,*args,**kwargs):
        raise AssertionError("New vision acquisition forbidden")

    def _acoustic(self,*args,**kwargs):
        raise AssertionError("New acoustic acquisition forbidden")


def private_dir(path):
    path.mkdir(mode=0o700,exist_ok=False)
    return path


def response(body):
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body,ensure_ascii=False)}}]}


class MatchedClient:
    def __init__(self, client, directory, initial, observations, total, started, matched):
        self.client=client; self.directory=directory; self.initial=initial
        self.observations=observations; self.total=total; self.started=started
        self.matched=matched; self.calls=0; self.cost={"reserved":0,"work_tokens":0,"native_wall_s":0.0}
        self.receipts=[]; self.terminal=True; self.fixture_seen=set()

    def __getattr__(self,key):
        return getattr(self.client,key)

    def complete(self, **kwargs):
        require(self.terminal,"Unresolved native attempt; no additional calls")
        self.calls+=1
        prefix=self.directory/f"call-{self.calls:03d}"
        body_content=kwargs["messages"][-1]["content"]
        payload=json.loads(body_content) if isinstance(body_content,str) else {}
        write_new(prefix.with_suffix(".request.json"),kwargs)
        request_sha=digest(kwargs)
        if self.initial is not None and "target_utterances" in payload and "supplementary_observations" not in payload:
            uids=[t["utterance_id"] for t in payload["target_utterances"]]
            require(not set(uids)&self.fixture_seen and set(uids)<=self.initial.keys(),
                    "Unexpected/repeated initial fixture request")
            self.fixture_seen.update(uids)
            key=tuple(uids)
            require(self.matched.setdefault(key,request_sha)==request_sha,"Initial wire request changed between arms")
            body={"reviews":[{"utterance_id":uid,"corrected_text":self.initial[uid],
                   "reason":"Frozen initial draft for matched conditional qualification.",
                   "discourse_terms":[],"evidence_request":{**self.observations[uid]["request"],
                                                          "reason":"Frozen caption nomination."}} for uid in uids]}
            result=response(body)
            write_new(prefix.with_suffix(".fixture.json"),{"kind":"controlled_initial_response",
                        "request_sha256":request_sha,"response":result})
            return result
        require("target_utterances" in payload or "ordered_passage" in payload or isinstance(body_content,list),
                "Unexpected inference stage")
        n=1+int(kwargs.get("retry_max_tokens") is not None)
        require(kwargs["max_tokens"]<=8192 and kwargs.get("retry_max_tokens",8192)<=8192,
                "Output reservation exceeds frozen bound")
        require(self.cost["reserved"]+n<=ARM_LIMITS["reserved"]
                and self.total["reserved"]+n<=LIMITS["reserved"],"Physical-attempt ceiling")
        require(time.monotonic()-self.started<LIMITS["elapsed_s"],"Campaign wall ceiling")
        for key in ("work_tokens","native_wall_s"):
            require(self.cost[key]<ARM_LIMITS[key] and self.total[key]<LIMITS[key],"Cost ceiling")
        self.cost["reserved"]+=n; self.total["reserved"]+=n
        self.terminal=False
        write_new(prefix.with_suffix(".intent.json"),{"reservation":n,"request_sha256":request_sha})
        result=self.client.complete(**kwargs)
        write_new(prefix.with_suffix(".response.json"),result)
        attempts=[cost_receipt(x) for x in result["_client_request_diagnostics"]["completion_attempts"]]
        require(0<len(attempts)<=n,"Missing/extra native terminal receipts")
        guard=self.client._guard
        guard()
        log=Path(guard.root)/"requests-private.jsonl"
        require(log.is_file() and not log.is_symlink() and log.stat().st_size<=64*1024*1024,
                "Native log not available within bounded owned session")
        raw={hashlib.sha256(line).hexdigest():line for line in log.read_bytes().splitlines(keepends=True)}
        for idx,a in enumerate(attempts):
            require(all(type(a[k]) in (int,float) and math.isfinite(a[k]) and a[k]>=0
                        for k in ("uncached_prompt_tokens","output_tokens","wall_s")),"Invalid measured cost")
            for name,key in (("start","native_start_sha256"),("done","native_log_sha256")):
                require(a[key] in raw,"Missing hash-bound native log row")
                with prefix.with_suffix(f".{idx}.{name}.jsonl").open("xb") as f: f.write(raw[a[key]])
            for key,delta in (("work_tokens",a["uncached_prompt_tokens"]+a["output_tokens"]),
                              ("native_wall_s",a["wall_s"])):
                self.cost[key]+=delta; self.total[key]+=delta
        guard()
        self.receipts.extend(attempts)
        write_new(prefix.with_suffix(".terminal.json"),{"attempts":attempts})
        self.terminal=True
        return result


def run_arm(root, mode, contract, observations, initial, resource, visual, acoustic,
            runtime, total, started, matched, retained=None, budgets=None, render_cfg=None):
    directory=private_dir(root/mode)
    ckpt=directory/"checkpoint.json"
    rows=primary_rows(contract); targets=set(initial) if initial is not None else {connected_units.uid(r) for r in rows}
    cfg=TranslationReviewConfig(profile="balanced",max_tokens=8192,max_evidence_requests_per_batch=5,
        semantic_processing=SemanticProcessingConfig(evidence_projection=mode if mode in MODES else "off",
             primary_pressure_conditioning=mode=="pressure_on",staged_selection=True,
             comparison_context="practical",proposal=StageInference("xhigh",2048,8192),
             comparison=StageInference("xhigh",1024,8192)))
    lifecycle=ModelLifecycle()
    client=None
    begin=time.monotonic()
    def provider(native):
        if retained is None: return FixtureProvider(observations) if observations else None
        return RetainedProvider(next(iter(observations.values())),media_path=retained[0],contract=contract,
             lifecycle=lifecycle,review_resource=resource,visual_resource=visual,acoustic_resource=acoustic,
             review_client=native,presentation_observations=retained[1])
    def review(native,evidence,resume):
        return review_translated_utterances(deepcopy(rows),source_language=contract["source_language"],
            config=cfg,text_client=native,checkpoint_path=ckpt,resume=resume,
            target_utterance_ids=targets,recording_media_sha256=contract["source"]["content_sha256"],
            evidence_provider=evidence,
            **({"physical_display_budgets":budgets} if mode=="pressure_on" else {}))
    try:
        with managed_text_client(lifecycle,resource,timeout_s=180,reasoning_effort="xhigh") as native:
            bind_runtime(native,runtime,directory/"runtime.json")
            identity=native.execution_fingerprint; receipt=native.execution_receipt
            client=MatchedClient(native,directory,initial,observations,total,started,matched)
            evidence=provider(native)
            out,report=review(client,evidence,False)
            write_new(directory/"report.json",report)
            write_new(directory/"provider.json",{"identity":evidence.identity if evidence is not None else None,
                "telemetry":getattr(evidence,"telemetry",None),"fixture_calls":getattr(evidence,"calls",None)})
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(lifecycle.selected_stages))
        if client is not None:
            write_new(directory/"cost.json",{"cost":client.cost,"attempts":client.receipts,
                       "terminal":client.terminal,"elapsed_s":time.monotonic()-begin})
    require(client is not None and client.terminal,"Unresolved attempt")
    require(len(lifecycle.selected_stages)==int(bool(client.receipts)) and all(s.get("gpu_restored") is True for s in lifecycle.selected_stages),
            "Owned stage release unproved")
    if report["status"]!="completed" or report["errors"]:
        write_new(directory/"incomplete-selected.json",{"utterances":out,"translation_review":report})
        return {"state":"INCOMPLETE_REVIEW","cost":client.cost,"physical_attempts":len(client.receipts),
                "elapsed_s":time.monotonic()-begin,"report_sha256":sha_file(directory/"report.json")}
    require(len(out)==len(rows) and all(immutable(a)==immutable(b) for a,b in zip(rows,out)),
            "Protected source/MT changed")
    require(all(a==b for a,b in zip(rows,out) if connected_units.uid(a) not in targets),"Unowned selection changed")
    connected_units.validate_selected_units(out,require_complete=True)
    require([cost_receipt(x) for x in report["native_attempts"]]==client.receipts,"Physical review receipts differ")
    require(len({(x["session_id"],x["native_request_id"]) for x in client.receipts})==len(client.receipts),
            "Duplicate physical receipt")
    require(all(s.get("gpu_restored") is True and s.get("stage_completed") is True for s in lifecycle.selected_stages),"Owned stage release unproved")
    result={**contract,"utterances":out,"translation_review":report}
    write_new(directory/"selected.json",result)
    replay=replay_comparisons(result,read(ckpt))
    write_new(directory/"replay.json",replay)
    before=sha_file(ckpt)
    class NoInference:
        execution_fingerprint=identity
        execution_receipt=receipt
        def complete(self,**kw): raise AssertionError("Continuation attempted inference")
    no=NoInference()
    again,again_report=review(no,provider(no),True)
    require(again==out and again_report["api_calls"]==0 and sha_file(ckpt)==before,
            "Zero-call continuation mismatch")
    render=render_subtitles(result,output_dir=directory,episode_stem="qualification",
                            config=render_cfg or SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True))
    require(not render["no_renderable_dialogue"],"No physical delivery")
    files={k:Path(v).read_bytes() for k,v in render["outputs"].items()}
    inventory=render_inventory(result,{**render,"files":render["outputs"],"subtitles":render["stats"]},files)
    write_new(directory/"delivery.json",{"inventory":inventory,"render":render})
    require(all(client.cost[k]<=v for k,v in ARM_LIMITS.items())
            and all(total[k]<=LIMITS[k] for k in total)
            and time.monotonic()-started<=LIMITS["elapsed_s"],"Measured cost ceiling exceeded")
    return {"state":"COMPLETE_FOR_CENTRAL_REVIEW","cost":client.cost,
            "physical_attempts":len(client.receipts),"zero_call_continuation":True,
            "elapsed_s":time.monotonic()-begin,
            "checkpoint_sha256":before,"selected_sha256":sha_file(directory/"selected.json"),
            "outputs":{k:hashlib.sha256(v).hexdigest() for k,v in files.items()}}


def render_pair(root,contract,cfg,presentation=None):
    result={}
    for name,enabled in (("off",False),("on",True)):
        directory=private_dir(root/name)
        render=render_subtitles(contract,output_dir=directory,episode_stem="qualification",
                                config=replace(cfg,constituent_srt_lines=enabled),presentation_observations=presentation)
        files={k:Path(v).read_bytes() for k,v in render["outputs"].items()}
        inv=render_inventory(contract,{**render,"files":render["outputs"],"subtitles":render["stats"]},files)
        write_new(directory/"delivery.json",{"inventory":inv,"render":render})
        result[name]=(render,files)
    a,b=result["off"],result["on"]
    require(a[1]["ass"]==b[1]["ass"],"Constituent wrapping altered ASS")
    def srt_semantics(raw):
        return [(lines[0],lines[1]," ".join(" ".join(lines[2:]).split())) for lines in
                (block.splitlines() for block in raw.decode("utf-8-sig").strip().split("\n\n")) if lines]
    require(srt_semantics(a[1]["srt"])==srt_semantics(b[1]["srt"]),"SRT content/geometry changed")
    return {"changed":a[1]["srt"]!=b[1]["srt"],"ass_identical":True}

def retained_render(root,owner,exact):
    paths=[exact] if exact is not None else sorted((owner/"outputs/studio/jobs").glob("*/output/translated.contract.json"))
    require(len(paths)<=256,"Retained inventory exceeds frozen bound")
    found=[p for p in paths if p.is_file() and not p.is_symlink() and sha_file(p)==RETAINED_SHA]
    require(len(found)==1,"Exact retained original unavailable or ambiguous")
    c=read(found[0]); media=Path(c["source"]["path"])
    require(media.is_absolute() and sha_file(media)==MEDIA_SHA and c["source"]["content_sha256"]==MEDIA_SHA,
            "Retained media identity mismatch")
    p=found[0].parent/"presentation.observations.json"
    require(sha_file(p)==PRESENTATION_SHA,"Retained presentation identity mismatch")
    write_new(root/"input.json",{"contract":c,"presentation":read(p)})
    return render_pair(root,c,SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True),read(p))

def nominate(contract,recipe):
    def owner(slot):
        start=slot*SEGMENT_S; end=start+SEGMENT_S
        rows=[r for r in contract["utterances"] if start<=(r["source_start"]+r["source_end"])/2<end]
        require(len(rows)==1,"No unique observed owner for fixed constructed slot")
        return rows[0]["id"]
    target=owner(recipe["target"]); ref=owner(recipe["reference"])
    focus=recipe["focus"]
    return target,{"kind":"visual","reference_id":ref,"focus":focus,
        "question":CAPTION_QUESTION if focus=="caption" else "Read the visible sign and describe its context."}

def acquire(root,contract,media,target,request,resource,visual,acoustic,runtime,total,started):
    manager=ModelLifecycle(); client=None
    try:
        with managed_text_client(manager,resource,timeout_s=180,reasoning_effort="xhigh") as native:
            bind_runtime(native,runtime,root/"runtime.json")
            native.bind_native_attempt_journal(root/"acquisition.checkpoint.json")
            client=MatchedClient(native,root,None,{},total,started,{})
            p=ReviewEvidenceProvider(media_path=media,contract=contract,lifecycle=manager,
                review_resource=resource,visual_resource=visual,acoustic_resource=acoustic,review_client=client)
            observed=p.collect(target,request)
            write_new(root/"observation.json",observed)
            write_new(root/"provider.json",{"identity":p.identity,"telemetry":p.telemetry})
    finally:
        write_new(root/"lifecycle.json",lifecycle_projection(manager.selected_stages))
        if client is not None:
            write_new(root/"cost.json",{"cost":client.cost,"attempts":client.receipts,"terminal":client.terminal})
    require(client is not None and client.terminal,"Unresolved acquisition")
    require(all(s.get("gpu_restored") is True and s.get("stage_completed") is True for s in manager.selected_stages),
            "Acquisition release unproved")
    require(all(total[k]<=LIMITS[k] for k in total),"Acquisition cost ceiling")
    return observed

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","owner-root","registry","output-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--retained-contract",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    root=private_dir(args.output_dir)
    started=time.monotonic()
    source=admit_source(args.root,args.commit)
    registry_sha=sha_file(args.registry)
    registry=load_model_resources(args.registry)
    resource=registry.resolve("translation_review",require_local_paths=True)
    visual=registry.resolve("visual_inspection")
    acoustic=registry.resolve("asr")
    runtime=observe_runtime(resource,root/"runtime-observation.json")
    controls=[controlled(i) for i in range(len(CASES))]
    pressures=[pressure(i) for i in range(len(PRESSURE))]
    write_new(root/"references.json",{"controlled":{c["name"]:c["rubric"] for c in controls},
        "pressure":{p["name"]:p["rubric"] for p in pressures},
        "native_recipes":RECIPES,"native_truth":"constructed intent, not independently verified speech"})
    write_new(root/"controlled-input.json",[{k:v for k,v in c.items() if k!="rubric"} for c in controls])
    write_new(root/"pressure-input.json",[{**{k:v for k,v in p.items() if k not in ("rubric","config")},
        "config":asdict(p["config"])} for p in pressures])
    write_new(root/"plan.json",{"source":source,"runtime":runtime,"registry_sha256":registry_sha,
        "limits":LIMITS,"arm_limits":ARM_LIMITS,"controlled_sha256":sha_file(root/"controlled-input.json"),
        "pressure_sha256":sha_file(root/"pressure-input.json"),"rubrics_sha256":sha_file(root/"references.json"),
        "native":{"recipes":list(RECIPES),"modes":["off","compact"],"max_asr":6,"max_mt_batches":6,
                  "nomination":"fixed slot unique midpoint owner, no source rewrite"},
        "line_cases":LINES,"assessment":"Central independent, not model self-grading"})
    total={"reserved":0,"work_tokens":0,"native_wall_s":0.0}; results={}; failed=False
    def admission():
        require(sha_file(args.registry)==registry_sha,"Registry drift")
        require(time.monotonic()-started<LIMITS["elapsed_s"],"Campaign elapsed ceiling")
    def arm(cohort,mode,c,o,first,matched,**kw):
        admission()
        result=run_arm(cohort,mode,c,o,first,resource,visual,acoustic,runtime,total,started,matched,**kw)
        results[cohort.name+"/"+mode]=result
    try:
        for i,(text,width) in enumerate(LINES):
            directory=private_dir(root/f"line{i+1:02d}")
            c={"source_language":"en","target_language":"en","source":{"duration_s":6.0},
               "utterances":[row("event-00000",text,text,0,6)]}
            write_new(directory/"input.json",c)
            results[directory.name]=render_pair(directory,c,SubtitleConfig(ass_layout="standard",max_chars=width,schedule_aware_dwell=True))
        retained=private_dir(root/"retained")
        try:
            results["retained"]=retained_render(retained,args.owner_root,args.retained_contract)
        except (OSError,ValueError,KeyError) as exc:
            results["retained"]={"state":"BLOCKED","reason":str(exc)}
        # Construction and preparation are prospective, no result-dependent re-generation.
        admission(); build_media(root/"media")
        admission(); prepared=prepare_media(root/"media",root/"prepared",args.registry,source)
        native_plan=[]
        for item in prepared:
            if item["status"]!="PREPARED":
                native_plan.append(item); continue
            name=item["name"]; path=root/"prepared"/name/"translated.json"
            require(sha_file(path)==item["contract_sha256"],"Prepared contract changed")
            c=read(path)
            try:
                uid,request=nominate(c,RECIPES[name])
                native_plan.append({**item,"target":uid,"request":request})
            except ValueError as exc:
                native_plan.append({**item,"status":"BLOCKED_NOMINATION","reason":str(exc)})
        write_new(root/"native-plan.json",native_plan)
        for c in controls:
            cohort=private_dir(root/c["name"]); matched={}
            for mode in c["modes"]:
                arm(cohort,mode,c["contract"],c["observations"],c["initial"],matched)
        for p in pressures:
            cohort=private_dir(root/p["name"]); c=p["contract"]; cfg=p["config"]
            budgets=pressure_conditioning.preview(c,primary_rows(c),cfg)
            write_new(cohort/"budgets.json",budgets)
            for mode in ("pressure_off","pressure_on"):
                arm(cohort,mode,c,{},None,{},budgets=budgets,render_cfg=cfg)
        for item in native_plan:
            name=item["name"]
            if item["status"]!="PREPARED":
                results[name]=item; continue
            admission(); cohort=private_dir(root/name); directory=private_dir(cohort/"acquisition")
            c=read(root/"prepared"/name/"translated.json"); media=root/"media"/name/"media.mkv"
            require(sha_file(media)==item["media_sha256"],"Native media changed")
            obs=acquire(directory,c,media,item["target"],item["request"],resource,visual,acoustic,runtime,total,started)
            if obs["status"]!="observed":
                results[name]={"state":"BLOCKED_ACQUISITION","status":obs["status"]}; continue
            uid=item["target"]; first=next(r["machine_translated_text"] for r in c["utterances"] if r["id"]==uid)
            matched={}
            for mode in ("off","compact"):
                arm(cohort,mode,c,{uid:obs},{uid:first},matched,retained=(media,None))
    except BaseException as exc:
        failed=True
        write_new(root/"failure.json",{"type":type(exc).__name__,"reason":str(exc)})
        raise
    finally:
        write_new(root/"summary.json",{"state":"INCOMPLETE" if failed else "EXECUTION_FINISHED_FOR_CENTRAL_REVIEW",
                    "results":results,"cost":total,"elapsed_s":time.monotonic()-started,
                    "plan_sha256":sha_file(root/"plan.json")})

if __name__=="__main__":
    main()
