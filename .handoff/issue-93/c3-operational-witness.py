"""One novel authored ordinary CLI operational witness; no alternate arms.

Execute from the accepted C3 source worktree. This evidence launcher is not
production code. It delegates all generation, selection, resource ownership,
recovery, validation and rendering to the unchanged application.
"""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from unittest.mock import patch

from nvidia_transcribe import cli, connected_units, adaptive_semantics, subtitle_pipeline
from nvidia_transcribe import pressure_conditioning, pressure_delivery
from nvidia_transcribe.moss_recording import build_native_recording, validate_moss_contract
from nvidia_transcribe.ninfer_messages_client import NInferMessagesTextClient, VerifiedNativeError
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError, ModelLifecycle
from nvidia_transcribe.render_receipt import rendered_artifact_paths
from nvidia_transcribe.studio_review import selected_snapshot, validate_physical_delivery, review_page, verify_offline_delivery
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import primary_rows, lifecycle_projection

HEAD="3f59f68284043338058dbc6dac1136b724389596"
TREE="624fe826a64be6648c849d68828338fabc673204"
REGISTRY_SHA="16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30"
RUNTIME="79b1abd6ec4c35db401434b2c56b0dc35867e42445eb705211fd4a53760c96d9"
LIMITS={"physical_reservations":16,"known_work_tokens":180000,"native_wall_s":420,"elapsed_s":900}
DIALOGUE=(
    "[0.8][S01]Il faut remettre les deux clés à Nadia avant midi.[2.4]"
    "[2.6][S02]Ne les donne surtout pas à son frère.[4.2]"
    "[6.0][S01]D'accord, j'ai compris.[8.0]"
    "[10.0][S01]Le train part à huit heures, pas à neuf.[12.4]"
    "[10.4][S02]Attends ![11.5]"
    "[15.0][S02]Nadia a déjà payé le billet.[17.1]"
)
RENDER=["--source-language","fr","--target-language","en","--formats","srt,ass",
        "--ass-layout","standard","--max-chars","42","--max-lines","2",
        "--min-display","1.2","--max-display","6.5","--target-cps","18",
        "--episode-stem","c3-witness"]

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write(path, value):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()

def identity():
    root=Path.cwd().resolve()
    require(git("rev-parse","HEAD")==HEAD and git("rev-parse","HEAD^{tree}")==TREE
            and not git("status","--porcelain"),"Candidate source identity")
    for module in (cli,subtitle_pipeline,adaptive_semantics,pressure_delivery):
        require(Path(module.__file__).resolve().is_relative_to(root/"src"),"Candidate import identity")
    return {"commit":HEAD,"tree":TREE,"clean":True}

def prepare(root):
    c=build_native_recording({"path":"c3-authored-no-audio.wav","duration_s":19.0},
        "fr",{"model":"authored-operational-fixture-not-recognition"},
        {"text":DIALOGUE,"generated_tokens":180,"max_new_tokens":4096,
         "prompt_len":200,"max_input_tokens":131072},19.0,"authored-fixture-no-audio")
    validate_moss_contract(c)
    require(len(c["utterances"])==6,"Frozen authored owner count")
    fixture=root/"recording.contract.json"
    write(fixture,c)
    return fixture

def native(root,registry,fixture):
    require(sha(registry)==REGISTRY_SHA,"Registry differs from accepted CSU runtime binding")
    evidence=root/"evidence"
    start=time.monotonic()
    ledger={"limits":LIMITS,"reservations":0,"known_work_tokens":0,"native_wall_s":0.,
            "unknown_work_attempts":0,"verified_errors":0,"denied":0,"stopped":False}
    original=NInferMessagesTextClient._attempt
    identities=set()

    def bounded(self,http,body):
        # The actual canonical _attempt owns reservation, authentication,
        # transport, settlement and recovery. No simulated response or wire edits.
        if (ledger["stopped"] or self.owner_guard.runtime_identity!=RUNTIME
                or ledger["reservations"]>=LIMITS["physical_reservations"]
                or ledger["known_work_tokens"]>=LIMITS["known_work_tokens"]
                or ledger["native_wall_s"]>=LIMITS["native_wall_s"]
                or time.monotonic()-start>=LIMITS["elapsed_s"]):
            ledger["stopped"]=True
            ledger["denied"]+=1
            write(evidence/("denial-%02d.json"%ledger["denied"]),
                  {"status":"pre_dispatch_refused","runtime_match":self.owner_guard.runtime_identity==RUNTIME,
                   "ledger":ledger})
            raise ResourceLifecycleError("c3_witness_admission_refused")
        ledger["reservations"]+=1
        stem="call-%02d"%ledger["reservations"]
        write(evidence/(stem+".reservation.json"),{"runtime_identity":RUNTIME,
              "request_body_sha256":digest(body),"max_tokens":body["max_tokens"]})
        try:
            result=original(self,http,body)
        except VerifiedNativeError as exc:
            # The existing lifecycle may use its one canonical verified-error
            # recovery. Count failed physical work separately, never as zero.
            receipt=exc.receipt
            safe={k:receipt[k] for k in ("session_id","client_request_id","native_request_id",
                  "engine_request_id","request_sha256","response_sha256","native_log_sha256",
                  "runtime_identity","wall_s","error_code") if k in receipt}
            ledger["verified_errors"]+=1
            ledger["native_wall_s"]+=safe.get("wall_s",0.)
            if ledger["verified_errors"]>1:
                ledger["stopped"]=True
            write(evidence/(stem+".verified-error.json"),{"receipt":safe,"work_tokens":None})
            raise
        except BaseException as exc:
            ledger["stopped"]=True
            ledger["unknown_work_attempts"]+=1
            write(evidence/(stem+".unverified.json"),{"error_type":type(exc).__name__,"no_replay":True})
            raise
        try:
            r=cost_receipt(result[2])
            key=(r["session_id"],r["native_request_id"])
            require(key not in identities,"Duplicate native terminal")
            identities.add(key)
            ledger["known_work_tokens"]+=r["uncached_prompt_tokens"]+r["output_tokens"]
            ledger["native_wall_s"]+=r["wall_s"]
            write(evidence/(stem+".terminal.json"),r)
        except BaseException as exc:
            ledger["stopped"]=True
            ledger["unknown_work_attempts"]+=1
            write(evidence/(stem+".accounting-error.json"),{"error_type":type(exc).__name__,"no_replay":True})
            raise
        return result

    argv=["generate-subtitles","--recording-contract",str(fixture),
          "--output-dir",str(root/"job"/"output"),"--model-resources",str(registry),
          "--translator","specialist","--translation-review","balanced","--style","natural",
          "--source-quality","off","--review-evidence","off","--review-evidence-per-batch","0",
          *RENDER]
    # Neither adaptive-semantics nor any experimental semantic configuration is
    # supplied. Use the actual default ordinary application-managed route.
    write(evidence/"native-admission.json",{"source":identity(),"fixture_sha256":sha(fixture),
          "registry_sha256":REGISTRY_SHA,"required_runtime_identity":RUNTIME,
          "limits":LIMITS,"mode":"one_ordinary_cli_job"})
    rc=None
    try:
        with patch.object(NInferMessagesTextClient,"_attempt",bounded):
            rc=cli.main(argv)
        return rc
    finally:
        ledger.update(cli_exit=rc,elapsed_s=time.monotonic()-start,settled=len(identities))
        write(evidence/"native-ledger.json",ledger)

def physical(root,contract,meta):
    paths=rendered_artifact_paths(root,meta)
    require({"ass","srt"}<=set(paths),"Both current formats")
    files={fmt:paths[fmt].read_bytes() for fmt in ("ass","srt")}
    return pressure_delivery.physical_snapshot(contract,meta,files), paths

def audit(root,fixture):
    evidence=root/"evidence"
    job=root/"job"
    output=job/"output"
    raw,c=selected_snapshot(job)
    validate_physical_delivery(job,raw,c)
    original=read(fixture)
    require([connected_units.observation(r) for r in c["utterances"]]==
            [connected_units.observation(r) for r in original["utterances"]],
            "Source/owner/timing identity changed")
    require(c.get("source_interpretation") is None,"Unexpected source reconstruction")
    report=c["translation_review"]
    cp=output/"translation-review.checkpoint.json"
    checkpoint=read(cp)
    NInferAttemptJournal(cp).check_clear()
    page=review_page(c,checkpoint,offset=0,limit=50)
    require(page["state"]=="available" or (page.get("items") and page.get("state")!="incompatible"),
            "Review inspector not available")
    metadata=read(output/"subtitles.metadata.json")
    require(metadata["translation_review"]==report,"Final review summary mismatch")
    auto=report["adaptive_semantics"]
    require(auto["mode"]=="auto" and auto["policy"]==adaptive_semantics.POLICY,
            "Ordinary automatic policy not observed")
    selected,paths=physical(output,c,metadata)
    cfg=SubtitleConfig(**metadata["render_config"])
    budgets=adaptive_semantics.pressure_budgets(c,c["utterances"],cfg,None)
    require(budgets==report.get("physical_display_budgets",{}),"Actual primary pressure admission mismatch")
    primary=deepcopy(c)
    primary["utterances"]=primary_rows(c)
    primary.pop("translation_review",None)
    pd=root/"primary"
    pd.mkdir()
    rr=render_subtitles(primary,output_dir=pd,episode_stem="primary",config=cfg,formats=("srt","ass"))
    pm={"files":rr["outputs"],"subtitles":rr["stats"],"cue_lineage":rr["cue_lineage"],
        "srt_cue_lineage":rr["srt_cue_lineage"],"presentation":rr["presentation"],
        "adaptive_admission":rr["adaptive_admission"]}
    pfiles={fmt:Path(rr["outputs"][fmt]).read_bytes() for fmt in ("ass","srt")}
    primary_physical=pressure_delivery.physical_snapshot(primary,pm,pfiles)
    rows=c["utterances"]
    write(evidence/"allocations.json",[{**connected_units.observation(r),
        "primary":r["machine_translated_text"],"proposal":r.get("translation_reviewed_text"),
        "selected":r["translated_text"],"status":r.get("translation_review_status")} for r in rows])
    write(evidence/"review-page.json",page)
    write(evidence/"primary-physical.json",primary_physical)
    write(evidence/"selected-physical.json",selected)
    for fmt in ("ass","srt"):
        (evidence/("primary."+fmt)).write_bytes(pfiles[fmt])
        shutil.copyfile(paths[fmt],evidence/("selected."+fmt))
    wire=[]
    for batch,wrapped in checkpoint["records"].items():
        record=wrapped["record"]
        require(digest(record)==wrapped["sha256"] and record["base_sha256"]==batch,
                "Checkpoint record digest")
        for ref,req in record["requests"].items():
            require(digest(req)==ref,"Request digest")
            payload=json.loads(req["messages"][-1]["content"])
            wire.append({"batch":batch,"request_sha256":ref,"stage":req["stage"],
                "schema_sha256":digest(req["schema"]),
                "body_sha256":digest(req["messages"]),
                "pressure_budgets":payload.get("physical_display_budget"),
                "target_ids":[r["utterance_id"] for r in payload.get("target_utterances",[])],
                "interpretation_owner_ids":sorted((payload.get("source_interpretation_advisory") or {}).keys()),
                "practical_context":payload.get("practical_context"),
                "context_guard":adaptive_semantics.CONTEXT_GUARD in req["messages"][0]["content"]})
    write(evidence/"request-projections.json",wire)
    observed=report.get("observed_review_runtime") or {}
    require(observed.get("identity")==RUNTIME,"Final observed runtime identity")
    stages=lifecycle_projection(report.get("owned_selected_stages",[]))
    require(stages and all(r["stage_completed"] and r["gpu_restored"] for r in stages),
            "Owned review lifecycle not restored")
    write(evidence/"review-summary.json",{"status":report["status"],"adaptive_semantics":auto,
          "physical_display_budgets":budgets,"interpretation_receipts":report.get("interpretation_receipts",[]),
          "semantic_processing":report["semantic_processing"],"native_attempts_count":len(report.get("native_attempts",[])),
          "runtime_identity":observed["identity"],"lifecycle":stages,
          "selected_contract_sha256":sha(output/"translated.contract.json"),"checkpoint_sha256":sha(cp),
          "physical_inventory_sha256":digest(selected),"fixture_sha256":sha(fixture)})
    # Freeze the parent. Exercise actual offline CLI on a disposable child,
    # with inference entrypoints replaced by refusal only, never fake success.
    before={str(p.relative_to(output)):sha(p) for p in output.iterdir() if p.is_file() and not p.is_symlink()}
    child=root/"offline"
    child_out=child/"output"
    child_out.mkdir(parents=True)
    for name in ("translated.contract.json","refined.contract.json","presentation.observations.json"):
        if (output/name).is_file():
            shutil.copyfile(output/name,child_out/name)
    forbidden=[]
    def refuse(*args,**kwargs):
        forbidden.append("inference_or_acquisition_requested")
        raise RuntimeError("Offline witness forbids inference/acquisition")
    with ExitStack() as stack:
        for name in ("translate_utterances","review_translated_utterances","managed_text_client",
                     "process_moss_media","assess_recording_activity"):
            stack.enter_context(patch.object(subtitle_pipeline,name,refuse))
        stack.enter_context(patch.object(NInferMessagesTextClient,"_attempt",refuse))
        stack.enter_context(patch.object(ModelLifecycle,"endpoint",refuse))
        offline_rc=cli.main(["generate-subtitles","--re-render","--output-dir",str(child_out),*RENDER])
    obs=output/"presentation.observations.json"
    binding={"contract_sha256":before["translated.contract.json"],
             "observations_sha256":sha(obs) if obs.is_file() else None}
    require(offline_rc==0 and not forbidden,"Offline CLI was not inference-free")
    receipt=verify_offline_delivery(child,binding,("ass","srt"))
    child_meta=read(child_out/"subtitles.metadata.json")
    child_files=rendered_artifact_paths(child_out,child_meta)
    equal={fmt:sha(child_files[fmt])==sha(paths[fmt]) for fmt in ("ass","srt")}
    after={str(p.relative_to(output)):sha(p) for p in output.iterdir() if p.is_file() and not p.is_symlink()}
    require(before==after and all(equal.values()),"Offline parent or physical bytes changed")
    write(evidence/"offline-receipt.json",{"exit":offline_rc,"forbidden_calls":len(forbidden),
          "receipt":receipt,"parent_preserved":before==after,"physical_bytes_equal":equal,
          "parent_commitments":before})
    write(evidence/"audit.json",{"source":identity(),"selected_contract_sha256":binding["contract_sha256"],
          "review_status":report["status"],"observed_pressure_owners":sorted(budgets),
          "interpretation_exercised":bool(report.get("interpretation_receipts")),
          "source_and_owner_preserved":True,"physical_reconciled":True,"offline_reconciled":True,
          "semantic_acceptance":"CENTRAL_INDEPENDENT_ASSESSMENT_REQUIRED"})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--registry",required=True,type=Path)
    args=ap.parse_args()
    root=args.root.resolve(strict=True)
    os.umask(0o077)
    require(root.is_dir() and root.stat().st_mode & 0o077==0,"Private fresh scratch root required")
    identity()
    require(not (root/"evidence").exists() and not (root/"job").exists(),"Witness already reserved; no replay")
    (root/"evidence").mkdir(mode=0o700)
    fixture=prepare(root)
    shutil.copyfile(fixture,root/"evidence"/"authored-recording.json")
    try:
        rc=native(root,args.registry.resolve(strict=True),fixture)
        if rc!=0:
            write(root/"evidence"/"audit-status.json",{"state":"native_not_completed","exit":rc})
            return 1
        audit(root,fixture)
        ledger=read(root/"evidence"/"native-ledger.json")
        passed=(not ledger["stopped"] and ledger["unknown_work_attempts"]==0
                and ledger["verified_errors"]==0 and ledger["settled"]==ledger["reservations"]>0
                and ledger["known_work_tokens"]<=LIMITS["known_work_tokens"]
                and ledger["native_wall_s"]<=LIMITS["native_wall_s"]
                and ledger["elapsed_s"]<=LIMITS["elapsed_s"])
        write(root/"evidence"/"audit-status.json",{"state":"awaiting_central_assessment" if passed else "cost_or_settlement_not_accepted"})
        return 0 if passed else 1
    except BaseException as exc:
        write(root/"evidence"/"audit-status.json",{"state":"incomplete_preserve_no_replay","error_type":type(exc).__name__})
        raise

if __name__=="__main__":
    raise SystemExit(main())
