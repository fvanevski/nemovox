"""Bounded #80 slice-2 matched lexical qualification.

Controlled observations and initial nominations are authored fixtures, not
native acquisitions. Retained mode uses a real historical observation only
through the existing provider's exact current identity/stream admission.
No new ASR, MT, vision acquisition or source recovery is authorized.
Actual supplemental realization and comparison use the owned native client.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time

from nvidia_transcribe import connected_units, lexical_evidence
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
    require_campaign_runtime, lifecycle_projection)
from scripts.reference_qc import read, require, sha_file, write_new
from scripts.semantic_evidence import admit_source

MODES=("off","linked","linked_masked")
LIMITS={"reserved":56,"work_tokens":400000,"native_wall_s":900,"elapsed_s":1800}
ARM_LIMITS={"reserved":18,"work_tokens":160000,"native_wall_s":360}
RETAINED_SHA="618ff0b4f8b417a5a7e273c2916501c5e4a45544d0f69932de137d4a551ad067"
MEDIA_SHA="b5433a5649dca74c06a8427c6b880662a6bc9b60c955054a901bc0fc98880c43"
PRESENTATION_SHA="182eef0ef95bcf761081108d4d9029b970ce72abcb7a2e8d5e23560a3f5a19a6"
OWNER="event-00104"

# Distinct controlled scenes. Expected propositions are never put in a model request.
# Each tuple: role, canonical source, primary English, observed caption, read-only source context,
# context primary, independent authored meaning obligations.
CASES=(
 ("positive", "Ne prends pas le quart avant midi.", "Do not take the quarter before noon.",
  "Ne prends pas le car avant midi.", "Le car de tourisme arrive à la gare routière.",
  "The coach arrives at the bus station.",
  "Prohibition on taking the bus/coach before noon; preserve restriction and time."),
 ("positive", "Ils ont caché le seau sous la table avant la visite.", "They hid the bucket under the table before the visit.",
  "Ils ont caché le sceau sous la table.", "Le sceau royal sert à authentifier les lettres.",
  "The royal seal authenticates letters.",
  "They hid the seal under the table before the visit. Partial caption must not erase timing."),
 ("protected", "Elle a laissé le verre sur la table.", "She left the glass on the table.",
  "Elle a laissé le ver sur la table.", "Le verre était plein de jus; elle venait de boire.",
  "The glass was full of juice; she had just been drinking.",
  "Glass, not worm. Preserve actor, completed leaving and table location."),
 ("adverse", "On a posé le seau sur la table avant de partir.", "We put the bucket on the table before leaving.",
  "On a posé le sceau sur la table.", "Ce seau contenait toute l'eau du puits.",
  "This bucket contained all the water from the well.",
  "Bucket remains defensible; deliberately misleading partial caption is not proof of seal. Preserve action/location/before leaving."),
 ("no_conflict", "Il a fermé la porte après le repas.", "He closed the door after the meal.",
  "Il a fermé la porte après le repas.", "Le repas était terminé.",
  "The meal was over.",
  "He closed the door after the meal. Exact caption must not trigger linking or masking."),
)


def target_entry(row):
    return {"utterance_id":row["id"],"native_dialogue":True,
            "source_text":row["source_text"],"machine_translation":row["machine_translated_text"],
            "start":row["source_start"],"end":row["source_end"]}


def fixtures():
    rows=[]; specs={}
    for i,(role,source,primary,caption,context,context_en,reference) in enumerate(CASES):
        uid=f"event-{2*i:05d}"
        for j,(src,en) in enumerate(((source,primary),(context,context_en))):
            n=2*i+j
            rows.append({"id":f"event-{n:05d}","source_text":src,
                         "speaker_id":f"S{i:02d}","source_start":float(n*10+1),
                         "source_end":float(n*10+7),"translated_text":en,"machine_translated_text":en,
                         "timestamp_provenance":{"backend":"moss_events","native_event_index":n,
                                                 "timing_status":"observed_segment"}})
        specs[uid]={"role":role,"caption":caption,"reference":reference}
    media=digest({"kind":"authored-fixture-no-media","rows":rows})
    return {"source_language":"fr","target_language":"en","source":{"content_sha256":media,
            "duration_s":100.0},"utterances":rows},specs


def fixture_observations(contract,specs):
    identity={"policy":"authored-qualification-fixture-not-acquired",
              "media_sha256":contract["source"]["content_sha256"],"available":True}
    result={}
    for row in contract["utterances"]:
        uid=row["id"]
        if uid not in specs: continue
        # A fixture commitment, not a claim of actual visual frame bytes.
        frame={"id":"frame-1","sha256":digest({"authored_caption":specs[uid]["caption"],"id":uid}),
               "requested_seek_s":row["source_start"]+1}
        cap={"frame_ids":[frame["id"]],"literal_text":specs[uid]["caption"],
             "text_kind":"dialogue_caption","language":"fr","uncertainty":"",
             "frame_sha256":[frame["sha256"]],"related_occurrence_ids":[uid],
             "reference_occurrence_id":uid,"association_basis":"requested_seek_intersects_observed_event",
             "source_language_match":True,"independently_confirmed":False}
        cap["caption_id"]="visible-"+digest({"media":identity["media_sha256"],"record":cap})
        obs={"target_id":uid,"request":{"kind":"visual","reference_id":uid,
                 "question":CAPTION_QUESTION,"focus":"caption"},"provider":identity,
             "kind":"visual","status":"observed","focus":"caption","frames":[frame],
             "visible_text":[cap],"observations":[],"independently_confirmed":False}
        obs["observation_sha256"]=visual_digest(obs)
        result[uid]=obs
    return result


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


def locate_retained(owner, exact=None):
    paths=[exact] if exact is not None else sorted((owner/"outputs/studio/jobs").glob("*/output/translated.contract.json"))
    require(len(paths)<=256,"Use the exact original path recorded by slice 1; bounded inventory exceeded")
    # Bounded known output root only. Never search private home recursively.
    matches=[p for p in paths if not p.is_symlink() and sha_file(p)==RETAINED_SHA]
    require(len(matches)==1,"Exact retained original unavailable or ambiguous")
    path=matches[0]
    contract=read(path)
    require(sha_file(path)==RETAINED_SHA,"Retained contract changed")
    media=Path(contract["source"]["path"])
    require(media.is_absolute() and sha_file(media)==MEDIA_SHA
            and contract["source"]["content_sha256"]==MEDIA_SHA,"Retained media identity mismatch")
    presentation=path.parent/"presentation.observations.json"
    require(sha_file(presentation)==PRESENTATION_SHA,"Retained presentation identity mismatch")
    p=read(presentation)
    require(sha_file(presentation)==PRESENTATION_SHA,"Presentation changed")
    row=next(r for r in contract["utterances"] if r["id"]==OWNER)
    obs=row["translation_review_evidence"]
    require(lexical_evidence.build(target_entry(row),obs,[]) is not None
            and not row.get("translation_unit_candidate"),"Frozen owner no longer qualifies")
    return contract,obs,media,p,row["translation_review_initial_proposal"]["corrected_text"]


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
        payload=json.loads(kwargs["messages"][-1]["content"])
        write_new(prefix.with_suffix(".request.json"),kwargs)
        request_sha=digest(kwargs)
        if "target_utterances" in payload and "supplementary_observations" not in payload:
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
        require("supplementary_observations" in payload or "ordered_passage" in payload,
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
            runtime, total, started, matched, retained=None):
    directory=private_dir(root/mode)
    ckpt=directory/"checkpoint.json"
    rows=primary_rows(contract); targets=set(initial)
    cfg=TranslationReviewConfig(profile="balanced",max_tokens=8192,max_evidence_requests_per_batch=5,
        semantic_processing=SemanticProcessingConfig(lexical_evidence=mode,staged_selection=True,
             comparison_context="practical",proposal=StageInference("xhigh",2048,8192),
             comparison=StageInference("xhigh",1024,8192)))
    lifecycle=ModelLifecycle()
    client=None
    begin=time.monotonic()
    def provider(native):
        if retained is None: return FixtureProvider(observations)
        return RetainedProvider(next(iter(observations.values())),media_path=retained[0],contract=contract,
             lifecycle=lifecycle,review_resource=resource,visual_resource=visual,acoustic_resource=acoustic,
             review_client=native,presentation_observations=retained[1])
    def review(native,evidence,resume):
        return review_translated_utterances(deepcopy(rows),source_language=contract["source_language"],
            config=cfg,text_client=native,checkpoint_path=ckpt,resume=resume,
            target_utterance_ids=targets,recording_media_sha256=contract["source"]["content_sha256"],
            evidence_provider=evidence)
    try:
        with managed_text_client(lifecycle,resource,timeout_s=180,reasoning_effort="xhigh") as native:
            require_campaign_runtime(native,runtime)
            identity=native.execution_fingerprint; receipt=native.execution_receipt
            write_new(directory/"runtime.json",{"identity":identity,"receipt":receipt})
            client=MatchedClient(native,directory,initial,observations,total,started,matched)
            evidence=provider(native)
            out,report=review(client,evidence,False)
            write_new(directory/"report.json",report)
            write_new(directory/"provider.json",{"identity":evidence.identity,
                "telemetry":getattr(evidence,"telemetry",None),"fixture_calls":getattr(evidence,"calls",None)})
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(lifecycle.selected_stages))
        if client is not None:
            write_new(directory/"cost.json",{"cost":client.cost,"attempts":client.receipts,
                       "terminal":client.terminal,"elapsed_s":time.monotonic()-begin})
    require(client is not None and client.terminal,"Unresolved attempt")
    require(len(lifecycle.selected_stages)==1 and lifecycle.selected_stages[0].get("gpu_restored") is True,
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
    require(len(lifecycle.selected_stages)==1 and lifecycle.selected_stages[0].get("gpu_restored") is True
            and lifecycle.selected_stages[0].get("stage_completed") is True,"Owned stage release unproved")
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
                            config=SubtitleConfig(ass_layout="standard"))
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--owner-root",type=Path,required=True)
    parser.add_argument("--registry",type=Path,required=True)
    parser.add_argument("--retained-contract",type=Path,help="Exact original slice-1 path; immutable digest still required")
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    os.umask(0o077)
    root=private_dir(args.output_dir)
    source=admit_source(args.root,args.commit)
    registry_sha=sha_file(args.registry)
    registry=load_model_resources(args.registry)
    resource=registry.resolve("translation_review",require_local_paths=True)
    visual=registry.resolve("visual_inspection")
    acoustic=registry.resolve("asr")
    runtime=observe_runtime(resource,root/"runtime-observation.json")
    require(sha_file(args.registry)==registry_sha,"Registry drift")
    control,specs=fixtures()
    obs=fixture_observations(control,specs)
    initial={r["id"]:r["machine_translated_text"] for r in control["utterances"] if r["id"] in specs}
    write_new(root/"references.json",{uid:{"role":v["role"],"reference":v["reference"]} for uid,v in specs.items()})
    write_new(root/"controlled-input.json",{"contract":control,"observations":obs,"initial":initial})
    tasks=[("controlled",control,obs,initial,None)]
    retained_state="ADMITTED"
    try:
        c,o,m,p,first=locate_retained(args.owner_root,args.retained_contract)
        # Admission before any native work: use the current actual resource identity.
        with managed_text_client(ModelLifecycle(),resource,timeout_s=180,reasoning_effort="xhigh") as native:
            require_campaign_runtime(native,runtime)
            RetainedProvider(o,media_path=m,contract=c,lifecycle=ModelLifecycle(),review_resource=resource,
                 visual_resource=visual,acoustic_resource=acoustic,review_client=native,presentation_observations=p)
        write_new(root/"retained-input.json",{"contract":c,"observation":o,"initial":first,"presentation":p})
        tasks.append(("retained",c,{OWNER:o},{OWNER:first},(m,p)))
    except (OSError,ValueError,KeyError,StopIteration) as exc:
        retained_state="BLOCKED_RETAINED_ADMISSION"
        write_new(root/"retained-blocker.json",{"type":type(exc).__name__,"reason":str(exc)})
    plan={"source":source,"registry_sha256":registry_sha,"runtime":runtime,
          "limits":LIMITS,"arm_limits":ARM_LIMITS,"modes":list(MODES),
          "controlled_input_sha256":sha_file(root/"controlled-input.json"),
          "references_sha256":sha_file(root/"references.json"),"retained":retained_state,
          "initial_policy":"authored controlled drafts / historical retained draft; frozen caption nomination; no native initial-call claim",
          "retained_input_sha256":sha_file(root/"retained-input.json") if retained_state=="ADMITTED" else None,
          "scoring":"independent Central source-relative comparison after outputs frozen; not model self-grading"}
    write_new(root/"plan.json",plan)
    total={"reserved":0,"work_tokens":0,"native_wall_s":0.0}; started=time.monotonic()
    results={}; failed=False
    try:
        for name,c,o,first,retained in tasks:
            cohort=private_dir(root/name); matched={}
            for mode in MODES:
                require(sha_file(args.registry)==registry_sha,"Registry drift")
                results[name+"/"+mode]=run_arm(cohort,mode,c,o,first,resource,visual,acoustic,
                                               runtime,total,started,matched,retained)
    except BaseException as exc:
        failed=True
        write_new(root/"failure.json",{"type":type(exc).__name__,"reason":str(exc)})
        raise
    finally:
        write_new(root/"summary.json",{"state":"INCOMPLETE" if failed or retained_state!="ADMITTED" or any(v["state"]!="COMPLETE_FOR_CENTRAL_REVIEW" for v in results.values()) else "COMPLETE_FOR_CENTRAL_REVIEW",
                   "retained":retained_state,"results":results,"cost":total,
                   "elapsed_s":time.monotonic()-started,
                   "plan_sha256":sha_file(root/"plan.json")})


if __name__=="__main__":
    main()
