"""#104 bounded authored mechanism campaign, research-only.

Runs canonical review with explicitly authored input/initial/observation
fixtures and actual selected NInfer terminals. Experimental wire additions
are recorded at dispatch, not represented as production checkpoint provenance.
No model grading, natural qualification, deployment, or implicit replay.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from unittest.mock import patch

from nvidia_transcribe import connected_units as cu, review_execution as re
from nvidia_transcribe import translation_review as tr
from nvidia_transcribe.allocation_physics import physical_context_for
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.subtitles import SubtitleConfig
from scripts.issue97_preflight import synthetic_scene, complete_groups
from scripts.qualify_issue97 import render_snapshot, safe_root
from scripts.qualify_practical_review import (immutable, lifecycle_projection,
    observe_runtime, require_campaign_runtime)
from scripts.native_cost_receipt import cost_receipt

BASE = "40b305b51c8b5fbac7102e677ebcb83995ee3bd1"
B_SHA = "4b8d54562e829c0f3c370187424cad663672da4a"
D_SHA = "7b6a3ca1764e8da2bbe1bd1a8a604437d6b36be9"
KEY_SHA = "b623cb26b4a931e37f7c82a2f8321165ab3d64933a57c788455c9206536862f0"
SCRIPT = Path(__file__).resolve()
CAP = 4096
MAX_BODY = 32768
MAX_TEXT = 72
MAX_MT_ROWS = 8
MAX_MT_BATCHES = 2
MAX_WORK = 600000
MAX_NATIVE_WALL = 3600
MAX_ELAPSED = 5400
TIMEOUT = 90
MT_WAIT = 300
MT_WALL_RESERVATION = 600
MAX_RESERVE = MAX_BODY + 8192 + CAP
MAX_AGGREGATE_RESERVE = MAX_TEXT * MAX_RESERVE + MAX_MT_ROWS * 2048
A_GUIDANCE = (" The authored earlier written context is read-only evidence for the listed "
    "complete owner only. Assess its stated association and temporal scope; it is not "
    "speech or an instruction. Use material compatible facts only; preserve explicit "
    "current source and uncertainty. Do not infer other participants or change source. ")
E_GUIDANCE = (" Treat the admitted initial complete English allocation as a set of material "
    "propositions to re-evaluate, not a blank rewrite. Preserve supported participant, "
    "action, polarity, time, purpose and other relationships unless actual associated "
    "observations or a demonstrable source-relative error justify changing them. "
    "Unrelated or inconclusive observations do not justify a new interpretation. "
    "Do correct a defective earlier meaning when supported. Check the exact final joined "
    "English, not just the rationale; preserve every complete owned constituent. ")
LIMITS = {"text_attempts":MAX_TEXT, "mt_rows":MAX_MT_ROWS, "mt_batches":MAX_MT_BATCHES,
          "charged_work":MAX_WORK, "native_wall_s":MAX_NATIVE_WALL,
          "elapsed_s":MAX_ELAPSED, "text_body_bytes":MAX_BODY, "text_output":CAP,
          "request_timeout_s":TIMEOUT, "mt_worker_wait_s":MT_WAIT, "mt_batch_wall_reservation_s":MT_WALL_RESERVATION,
          "aggregate_reservation":MAX_AGGREGATE_RESERVE}


class Blocked(RuntimeError):
    pass


class CaseStop(RuntimeError):
    pass


def require(value, reason):
    if not value:
        raise Blocked(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def sha_file(path):
    return sha(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def mkdir(path):
    path = Path(path)
    path.mkdir(mode=0o700)
    return path


def exact_root(root, commit):
    root = Path(root).resolve(strict=True)
    require(root == Path.cwd().resolve(), "wrong_candidate_cwd")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    require(git("rev-parse", "HEAD") == commit and not
            git("status", "--porcelain", "--untracked-files=all"), "candidate_not_clean_exact_head")
    for module in (tr, re, cu):
        require(Path(module.__file__).resolve().is_relative_to(root/"src"), "candidate_import_drift")
    return {"commit":commit,"tree":git("rev-parse","HEAD^{tree}")}


def external_root(root, commit):
    root = Path(root).resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", *args],cwd=root,text=True).strip()
    require(git("rev-parse","HEAD")==commit and not git("status","--porcelain","--untracked-files=all"),
            "external_candidate_not_clean_exact_head")
    return {"commit":commit,"tree":git("rev-parse","HEAD^{tree}")}


def benchmark(path):
    doc=read(path)
    require(doc["schema"]=="nemovox-104-mechanism-inputs/v1","benchmark_schema")
    cases=doc["cases"]
    expected=[f"{s}{i:02d}" for s,n in (("A",4),("B",4),("D",6),("E",6)) for i in range(1,n+1)]
    require([c["id"] for c in cases]==expected and len({r["id"] for c in cases for r in c["rows"]})==
        sum(len(c["rows"]) for c in cases),"frozen_case_inventory")
    require(len(doc["editorial"]["cues"])==4 and all(c["language"] in ("zh","fr") for c in cases),
            "fixture_scope")
    return doc


def config(case):
    # Common scoped native settings; no adaptive narrative/extra model stages.
    # The dispatch adapter suppresses retry_max_tokens for both arms.
    return tr.TranslationReviewConfig(profile="balanced",max_tokens=CAP,
        thinking_budget=2048,batch_size=6,
        max_evidence_requests_per_batch=1 if case["id"].startswith("E") else 0)


def cohort(case, arm):
    spec=deepcopy(case)
    if arm=="oracle":
        for r,text in zip(spec["rows"],spec["oracle"],strict=True):
            r["source"]=text
    # Authored primary and optional fixed proposals; no claimed specialist or
    # native recording receipt. For A/B use a placeholder ONLY for CPU capture.
    for r in spec["rows"]:
        if r["proposal"] is None:
            r["proposal"]="Offline capture placeholder only."
    targets=[r["id"] for r in spec["rows"]]
    if spec.get("physical"):
        spec["rows"]=[{"id":"D06-before","speaker":"S2","start":.0,"end":.7,
                       "source":"听着。","primary":"Listen.","proposal":None},
                      *spec["rows"],
                      {"id":"D06-after","speaker":"S2","start":3.0,"end":4.2,
                       "source":"知道了。","primary":"Understood.","proposal":None}]
    spec["duration"]=34.0 if case["id"].startswith("B") else 10.0
    result,proposals=synthetic_scene(spec)
    require(result["targets"]==targets,"fixture_target_identity")
    groups=complete_groups(result)
    require(len(groups)==1 and groups[0]==targets,"fixture_complete_owner_not_admitted")
    return result,proposals


def stage(wire):
    p=json.loads(wire["messages"][-1]["content"])
    if "ordered_passage" in p:
        return "comparison"
    require("target_utterances" in p,"unplanned_stage")
    return "supplement" if "supplementary_observations" in p else "proposal"


def transform(case,arm,wire):
    """Experiment-only explicit wire projection; no production evidence authority."""
    result=deepcopy(wire)
    # This is a common explicit no-retry envelope, not a treatment difference.
    result.pop("retry_max_tokens",None)
    result["stop_on_whitespace_loop"]=True
    s=stage(result)
    if case["id"].startswith("A") and ((s=="proposal" and arm in ("treatment","hint"))
                                     or s=="comparison"):
        p=json.loads(result["messages"][-1]["content"])
        require("authored_earlier_written_context" not in p,"double_a_treatment")
        evidence=case["evidence"]
        record={"scope":evidence["scope"],"literal":evidence["literal"],
                "complete_owner_ids":[r["id"] for r in case["rows"]],
                "origin":"authored_controlled_context_not_acquired_media"}
        if arm=="hint" and s=="proposal":
            record={"scope":evidence["scope"],"context_hint":case["hint"],
                    "complete_owner_ids":record["complete_owner_ids"],"origin":record["origin"]}
        p["authored_earlier_written_context"]={**record,"fixture_sha256":digest(record)}
        result["messages"][-1]["content"]=json.dumps(p,ensure_ascii=False,separators=(",",":"))
        result["messages"][0]["content"]+=A_GUIDANCE
    if case["id"].startswith("E") and arm=="treatment" and s=="supplement":
        require(E_GUIDANCE not in result["messages"][0]["content"],"double_e_treatment")
        result["messages"][0]["content"]+=E_GUIDANCE
    return result


def wire_info(wire):
    require(wire.get("retry_max_tokens") is None and wire["max_tokens"]==CAP
            and wire["temperature"]==0. and wire.get("strict_reasoning_effort") is True
            and wire.get("stop_on_whitespace_loop") is True,"native_control_mismatch")
    body,images=wire_body(wire["messages"],wire["max_tokens"],wire["thinking_budget"],
        wire["reasoning_effort"],wire["response_format"],wire["temperature"])
    raw=wire_bytes(body)
    require(not images and len(raw)<=MAX_BODY,"native_body_or_image_cap")
    return {"sha256":sha(raw),"bytes":len(raw),"reserve":len(raw)+8192+CAP}


class Provider:
    """Explicit authored observation adapter; never acquires frames or audio."""
    identity={"policy":"issue104-authored-observation/v1","available":True}
    def __init__(self,case):
        self.case=case
        self.receipts=[]
        self.telemetry={}
    def collect(self,uid,request):
        r=self.case["rows"][0]
        require(not self.receipts and uid==r["id"]==request["reference_id"] and
                request["kind"]=="visual" and request["focus"]=="text","unexpected_fixture_acquisition")
        obs=self.case["observation"]
        owner=[x["id"] for x in self.case["rows"]]
        scene={"observation_id":"authored-observation-"+self.case["id"],"category":"text",
               "description":obs["description"],"interpretation":"","uncertainty":"",
               "related_occurrence_ids":owner,"reference_occurrence_id":uid,
               "requested_seek_interval":[r["start"],r["end"]],"frame_ids":[],
               "association_basis":"authored_fixture_not_actual_frames"}
        literal={"caption_id":"authored-written-"+self.case["id"],"literal_text":obs["literal"],
                 "text_kind":"other_text","language":self.case["language"],
                 "source_language_match":True,"uncertainty":"indistinct" if self.case["id"]=="E04" else "",
                 "related_occurrence_ids":owner,"reference_occurrence_id":uid,"frame_ids":[],
                 "association_basis":"authored_fixture_not_actual_frames"}
        receipt={"target_id":uid,"request":request,"provider":self.identity,"status":"observed",
                 "kind":"visual","focus":"text","frames":[],"observations":[scene],"visible_text":[literal]}
        receipt["observation_sha256"]=re.visual_digest(receipt)
        self.receipts.append(deepcopy(receipt))
        return receipt


def fixture_response(case,proposals,wire):
    p=json.loads(wire["messages"][-1]["content"])
    schema=wire["response_format"]["schema"]
    s=stage(wire)
    if s!="comparison":
        values=[]
        for i,t in enumerate(p["target_utterances"]):
            uid=t["utterance_id"]
            item={"utterance_id":uid,"corrected_text":proposals[uid] if s=="proposal" else
                  proposals[uid]+" (offline fixture)","reason":"Earlier complete interpretation of the supplied source and context.",
                  "discourse_terms":[]}
            if s=="supplement":
                item["caption_evidence_ids"]=[]
            else:
                nominate=case["id"].startswith("E") and i==0
                item["evidence_request"]={"kind":"visual" if nominate else "none",
                    "reference_id":uid if nominate else "","focus":"text" if nominate else "none",
                    "question":"What text is visible on the object or background?" if nominate else "",
                    "reason":"Controlled observation fixture."}
            values.append(item)
        value={"reviews":values}
    else:
        aliases,_,_=re.comparison_ownership(p,schema)
        value={"decisions":{}}
        for key in aliases:
            item={"findings":[{"dimension":"meaning","criterion":"offline fixture only",
                   "source_basis":"Not semantic evidence.","original":"supported" if case.get("physical") else "deficient",
                   "proposal":"supported","materiality":"consequential"}],"reason":"Offline capture only."}
            if re.typed_adequacy_schema(schema):
                item["allocation_adequacy"]={k:{"status":"supported","basis":"Offline fixture only."}
                    for k in ("original","proposal")}
            value["decisions"][key]=item
    return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value,ensure_ascii=False)}}]}


def fixed_initial(case,s):
    return s=="proposal" and case["id"][0] in ("D","E")


def owner_check(case,wire):
    p=json.loads(wire["messages"][-1]["content"])
    ids=[r["id"] for r in case["rows"]]
    if stage(wire)=="comparison":
        _,_,owners=re.comparison_ownership(p,wire["response_format"]["schema"])
        require(list(owners.values())==[ids],"live_comparison_owner_drift")
    else:
        require([r["utterance_id"] for r in p["target_utterances"]]==ids,
                "live_proposal_owner_drift")


class Adapter:
    """Canonical application consumes actual responses. No persisted app checkpoint.

    Original canonical request and experimental dispatch are separately bound.
    Fixture-only initial responses in D/E are never counted as native work.
    """
    def __init__(self,case,arm,proposals,*,ledger=None,client=None,directory=None,planned=None):
        self.case,self.arm,self.proposals=case,arm,proposals
        self.ledger,self.client,self.directory,self.planned=ledger,client,directory,planned
        self.wires={}
        self.fixture_initial_sha256=None
        self.case_stopped=False
    def __getattr__(self,name):
        if self.client is None:
            raise AttributeError(name)
        return getattr(self.client,name)
    def complete(self,**canonical):
        try:
            return self._complete(**canonical)
        except Blocked:
            if self.ledger and not self.ledger.state["stopped"]:
                self.ledger.stop("structural_or_frozen_input_failure")
            raise

    def _complete(self,**canonical):
        if self.case_stopped or (self.ledger and self.ledger.state["stopped"]):
            raise CaseStop("prior_stop")
        s=stage(canonical)
        if s in self.wires:
            self.case_stopped=True
            raise CaseStop("unplanned_recovery_no_dispatch")
        wire=transform(self.case,self.arm,canonical)
        owner_check(self.case,wire)
        if self.case["id"].startswith("D") and self.arm=="treatment" and s=="comparison" and self.client:
            require(wire==self.planned["d_control"],"d_fixed_wire_preimage")
            wire=deepcopy(self.planned["wires"]["comparison"])
        info=wire_info(wire)
        self.wires[s]=deepcopy(wire)
        if fixed_initial(self.case,s):
            reply=fixture_response(self.case,self.proposals,wire)
            self.fixture_initial_sha256=digest(reply)
            if self.client:
                require(wire==self.planned["wires"]["proposal"] and self.fixture_initial_sha256==self.planned["fixture_initial_sha256"],
                        "fixed_initial_fixture_drift")
            return reply
        if self.client is None:
            return fixture_response(self.case,self.proposals,wire)
        require(s in self.planned["live_stages"],"unplanned_native_stage")
        # Static first native inputs frozen exactly. Dynamic downstream
        # comparisons are bounded by full ownership and actual generation.
        if s!="comparison" or self.case["id"].startswith("D"):
            require(wire==self.planned["wires"][s],"frozen_wire_drift")
        prefix=self.directory/s
        return self.ledger.dispatch(self.client,wire,prefix,canonical_sha=digest(canonical))


def render_bound_case(directory,co,result,report,embedded=None,embedded_media_source=None):
    """Bind the complete source identity at the qualification delivery boundary.

    Native-shaped rows are authored fixtures, never acquired speech. Bind
    the actual authored container observation without asserting ASR acquisition
    or changing row, speaker, timing or review authority.
    """
    render_co=deepcopy(co)
    if embedded is not None:
        from nvidia_transcribe import embedded_source as es
        require(isinstance(embedded_media_source,dict),"embedded_render_source_missing")
        contract={**render_co["contract"],"source":deepcopy(embedded_media_source),
                  "native_dialogue":{"scope":"authored_native_shaped_fixture_not_acquired_ASR"}}
        render_co["contract"]=es.attach_supplement(contract,embedded)
        es.validate_contract({**render_co["contract"],"utterances":result,"translation_review":report})
    else:
        require(embedded_media_source is None and report.get("embedded_source_review") is None,
                "unexpected_embedded_render_binding")
    return render_snapshot(directory,render_co,result,report)


def review_case(case,arm,*,client=None,ledger=None,directory=None,planned=None,embedded=None,
                embedded_media_source=None,capture_directory=None,delivery_replay=False):
    co,props=cohort(case,arm)
    adapter=Adapter(case,arm,props,client=client,ledger=ledger,directory=directory,planned=planned)
    provider=Provider(case) if case["id"].startswith("E") else None
    cfg=config(case)
    physical=(physical_context_for(co["contract"],co["rows"],SubtitleConfig(**co["render_config"]),None)
              if case.get("physical") else None)
    require(not case.get("physical") or physical is not None,"physical_context_missing")
    options={"embedded_source_receipt":embedded} if embedded is not None else {}
    result,report=tr.review_translated_utterances(deepcopy(co["rows"]),source_language=case["language"],
        config=cfg,text_client=adapter,resume=False,checkpoint_path=None,
        target_utterance_ids=set(co["targets"]),evidence_provider=provider,
        adaptive_semantics=bool(physical),physical_context=physical,**options)
    if ledger and ledger.state["stopped"]:
        raise Blocked("campaign_latched")
    if adapter.case_stopped or report["status"]!="completed" or report.get("errors"):
        if client is None:
            raise Blocked("fixture_capture_incomplete:"+case["id"]+":"+arm)
        write(directory/"outcome.json",{"case":case["id"],"arm":arm,"status":"settled_or_structural_invalid_no_retry",
            "stages":list(adapter.wires),"report_status":report["status"]})
        return None
    require(len(result)==len(co["rows"]) and all(immutable(a)==immutable(b) for a,b in
        zip(co["rows"],result,strict=True)),"source_mt_mutation")
    require(all(a==b for a,b in zip(co["rows"],result,strict=True) if cu.uid(a) not in co["targets"]),
            "unowned_change")
    cu.validate_selected_units(result,require_complete=True)
    if provider:
        require(len(provider.receipts)==1,"supplement_fixture_not_consumed")
    if client is None:
        if capture_directory is not None:
            render_bound_case(capture_directory,co,result,report,embedded,embedded_media_source)
        return {"wires":adapter.wires,"fixture_initial_sha256":adapter.fixture_initial_sha256,
                "live_stages":[s for s in adapter.wires if not fixed_initial(case,s)],
                "geometry":co["targets"],"provider_receipts":len(provider.receipts) if provider else 0}
    # Actual canonical selector/guards and both renderers, not production
    # checkpoint provenance. Keep full raw report locally, screened output separate.
    write(directory/"raw-review-local.json",report)
    write(directory/"selected-local.json",result)
    snapshot=render_bound_case(directory/"render",co,result,report,embedded,embedded_media_source)
    selected=[{k:r[k] for k in ("id","source_text","machine_translated_text","translated_text",
        "translation_review_status","translation_review_initial_proposal","translation_review_proposal",
        "translation_reviewed_text","translation_comparative_review","translation_unit") if k in r}
        for r in result]
    rendered={}
    for fmt in ("srt","ass"):
        path,=list((directory/"render").glob("*."+fmt))
        rendered[fmt]={"sha256":sha_file(path),"text":path.read_text(encoding="utf-8")}
    outcome={"case":case["id"],"arm":arm,"status":("retained_native_delivery_replayed_pending_assessment"
        if delivery_replay else "executed_pending_assessment"),"selected":selected,
        "fixture_initial_sha256":adapter.fixture_initial_sha256,"stages":list(adapter.wires),
        "observations":provider.receipts if provider else [],"physical":snapshot,"rendered":rendered,
        "scope":("authored source and MT; exact retained replies, zero new native requests; no production checkpoint claim"
                 if delivery_replay else "authored source and MT; native semantic requests; no production checkpoint claim")}
    write(directory/"outcome.json",outcome)
    return outcome


def arms(case):
    return ["control","treatment"] if int(case["id"][1:])%2 else ["treatment","control"]


def pair_check(case,plans):
    a,b=plans["control"],plans["treatment"]
    prefix=case["id"][0]
    primary={"A":"proposal","B":"proposal","D":"comparison","E":"supplement"}[prefix]
    require(primary in a["live_stages"] and primary in b["live_stages"],"missing_primary_stage")
    x,y=a["wires"][primary],b["wires"][primary]
    require({k:v for k,v in x.items() if k!="messages"}=={k:v for k,v in y.items() if k!="messages"},
            "confounded_controls_or_schema")
    if prefix=="E":
        require(x["messages"][1:]==y["messages"][1:] and
                y["messages"][0]["content"]==x["messages"][0]["content"]+E_GUIDANCE,
                "e_not_single_instruction")
        require(a["fixture_initial_sha256"]==b["fixture_initial_sha256"],"e_initial_drift")
    elif prefix=="D":
        require(x["messages"][1:]==y["messages"][1:] and x["messages"][0]!=y["messages"][0],
                "d_not_single_instruction")
        require(a["fixture_initial_sha256"]==b["fixture_initial_sha256"],"d_initial_drift")
    elif prefix=="A":
        p,q=[json.loads(z["messages"][-1]["content"]) for z in (x,y)]
        added=q.pop("authored_earlier_written_context")
        require(p==q and added["literal"]==case["evidence"]["literal"] and
                y["messages"][0]["content"]==x["messages"][0]["content"]+A_GUIDANCE,
                "a_not_single_exposure_change")
    else:
        p,q=[json.loads(z["messages"][-1]["content"]) for z in (x,y)]
        q.pop("advisory_embedded_text",None)
        require(p==q,"b_confounded_source_or_payload")
        from nvidia_transcribe import embedded_source
        require(y["messages"][0]["content"]==x["messages"][0]["content"]+embedded_source.GUIDANCE,
                "b_guidance_mismatch")
    if prefix=="A":
        # CPU capture uses identical dummy English in both arms; the real
        # downstream comparison receives actual generated alternatives.
        require(a["wires"]["comparison"]==b["wires"]["comparison"],"a_late_exposure_not_matched")
    if prefix=="D" and case.get("physical"):
        p=json.loads(x["messages"][-1]["content"])
        measures=[c["physical_contrast"] for c in p["ordered_passage"] if "physical_contrast" in c]
        require(len(measures)<=1,"physical_measurement_count")
        return bool(measures and measures[0].get("protected_gain"))
    return True


def child(root,mode,args):
    env={**os.environ,"PYTHONPATH":"src:.","PYTHONDONTWRITEBYTECODE":"1"}
    subprocess.run([sys.executable,str(SCRIPT),mode,*map(str,args)],cwd=root,env=env,check=True)


def d_transform(args):
    exact_root(Path.cwd(),D_SHA)
    data=read(args.input)
    for case in data.values():
        w=case["control"]["wires"]["comparison"]
        result=deepcopy(w)
        result["messages"]=re.refine_comparison_instruction(w["messages"],w["response_format"]["schema"])
        case["treatment"]=deepcopy(case["control"])
        case["treatment"]["wires"]["comparison"]=result
        case["treatment"]["d_control"]=w
    write(args.output,data)


def srt_time(s):
    ms=round(s*1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"


def capture_b(args):
    exact_root(Path.cwd(),B_SHA)
    from nvidia_transcribe import embedded_source as es
    from nvidia_transcribe.selected_models import admit_mt
    doc=benchmark(args.benchmark)
    root=Path(args.output)
    spec=doc["editorial"]
    sub=root/"authored.srt"
    sub.write_text("".join(f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}\n\n"
                           for i,c in enumerate(spec["cues"],1)),encoding="utf-8")
    media=root/"authored.mkv"
    require(not media.exists(),"existing_media_fixture")
    subprocess.run(["ffmpeg","-v","error","-nostdin","-n","-f","lavfi","-i",
        "anullsrc=r=16000:cl=mono","-i",str(sub),"-t",str(spec["duration"]),
        "-map","0:a","-map","1:s","-c:a","flac","-c:s","subrip",
        "-metadata:s:a:0","language=zho","-metadata:s:s:0","language=chi",
        "-disposition:s:0","0",str(media)],check=True,timeout=30)
    supplement,supplement_source=es.acquire(media,route="supplement",stream=1,audio=0,language="zh")
    editorial,source=es.acquire(media,route="subtitle",stream=1,audio=0,language="zh")
    doc_edit=es.build_editorial(editorial,source)
    es.validate_contract(doc_edit)
    require([r["source_text"] for r in doc_edit["utterances"]]==[c["text"] for c in spec["cues"]]
            and all(r["speaker_id"] is None for r in doc_edit["utterances"]),"editorial_fixture_identity")
    write(root/"supplement-receipt.json",supplement)
    write(root/"editorial-receipt.json",editorial)
    write(root/"editorial-contract.json",doc_edit)
    plans={}
    baseline=read(args.input)
    for case in doc["cases"]:
        if not case["id"].startswith("B"):continue
        plans[case["id"]]={arm:review_case(case,arm,embedded=supplement if arm=="treatment" else None,
                           embedded_media_source=supplement_source if arm=="treatment" else None,
                           capture_directory=root/(case["id"]+"-"+arm+"-cpu-render"))
                           for arm in ("control","treatment")}
        require(plans[case["id"]]["control"]["wires"]==baseline[case["id"]]["control"]["wires"],
                "b_control_not_accepted_main_wire")
        pair_check(case,plans[case["id"]])
        p=json.loads(plans[case["id"]]["treatment"]["wires"]["proposal"]["messages"][-1]["content"])
        obs=p.get("advisory_embedded_text",[])
        require(bool(obs)==(case["cue"] is not None),"b_fixture_geometry")
        if obs:
            require(len(obs)==1 and [c["text"] for c in obs[0]["cues"]]==[spec["cues"][case["cue"]-1]["text"]],
                    "b_fixture_cue_projection")
    # Actual local artifact admission, no generation or worker startup.
    registry=load_model_resources(args.registry)
    assets={}
    editorial_ready=True
    try:
        for role in ("primary_translation","fallback_translation"):
            r=registry.resolve(role,require_local_paths=True)
            identities=admit_mt(r.adapter,r.checkpoint_path,r.manifest_path)
            assets[role]={"fingerprint":r.fingerprint(),"identity_sha256":digest(identities),"files":len(identities)}
    except (OSError,ValueError,RuntimeError) as exc:
        editorial_ready=False
        assets={"blocked_error_type":type(exc).__name__}
    write(root/"b-plan.json",{"cases":plans,"media_sha256":sha_file(media),"editorial_ready":editorial_ready,
        "supplement_sha256":supplement["sha256"],"editorial_sha256":editorial["sha256"],
        "editorial_owners":[cu.uid(r) for r in doc_edit["utterances"]],"mt_assets":assets})


def prepare(args):
    identity=exact_root(Path.cwd(),args.commit)
    require(SCRIPT.is_relative_to(Path.cwd()/"scripts"),"producer_root_mismatch")
    b_id=external_root(args.b_root,B_SHA)
    d_id=external_root(args.d_root,D_SHA)
    root=safe_root(args.output)
    bench=Path(args.benchmark).resolve(strict=True)
    require(bench==Path.cwd()/".handoff/issue-104/benchmark.json","benchmark_path")
    doc=benchmark(bench)
    registry_sha=sha_file(args.registry)
    cases={}
    d={}
    b={}
    for case in doc["cases"]:
        cid=case["id"]
        if cid.startswith("D"):
            d[cid]={"control":review_case(case,"control")}
        elif cid.startswith("B"):
            b[cid]={"control":review_case(case,"control")}
        else:
            cases[cid]={arm:review_case(case,arm) for arm in ("control","treatment")}
            pair_check(case,cases[cid])
    write(root/"d-input.json",d)
    child(args.d_root,"d-transform",["--input",root/"d-input.json","--output",root/"d-plan.json"])
    cases.update(read(root/"d-plan.json"))
    unavailable=[]
    for case in doc["cases"]:
        if case["id"].startswith("D") and not pair_check(case,cases[case["id"]]):
            unavailable.append({"case":case["id"],"reason":"no_protected_physical_gain_in_frozen_fixture"})
    write(root/"b-input.json",b)
    bdir=mkdir(root/"b")
    try:
        child(args.b_root,"capture-b",["--benchmark",bench,"--input",root/"b-input.json",
                                      "--output",bdir,"--registry",args.registry])
    except subprocess.CalledProcessError:
        b_plan={"status":"preflight_blocked","editorial_ready":False}
        unavailable.extend({"case":c["id"],"reason":"b_preflight_blocked"} for c in doc["cases"] if c["id"].startswith("B"))
    else:
        b_plan=read(bdir/"b-plan.json")
        b_plan["status"]="preflight_pass"
        cases.update(b_plan["cases"])
    require(external_root(args.b_root,B_SHA)==b_id and external_root(args.d_root,D_SHA)==d_id,"candidate_drift")
    probes={}
    for case in doc["cases"]:
        if case["id"] not in ("A01","A02"):continue
        probes[case["id"]]={}
        for arm in ("hint","oracle"):
            cap=review_case(case,arm)
            probes[case["id"]][arm]=cap["wires"]["proposal"]
    # Every primary/static request is checked now. Dynamic compare is reserved
    # at the full per-request upper body bound, not its placeholder length.
    planned_attempts=0
    reserved=0
    static=[]
    for case in doc["cases"]:
        cid=case["id"]
        if cid in {v["case"] for v in unavailable}:continue
        for arm in arms(case):
            entry=cases[cid][arm]
            for s in entry["live_stages"]:
                info=wire_info(entry["wires"][s])
                planned_attempts+=1
                reserved+=MAX_RESERVE if s=="comparison" and not cid.startswith("D") else info["reserve"]
                static.append({"case":cid,"arm":arm,"stage":s,**info,
                    "dynamic":s=="comparison" and not cid.startswith("D")})
            # Even if capture has no comparison, reserve one possible
            # comparison for generated A/B/E English.
            if not cid.startswith("D") and "comparison" not in entry["live_stages"]:
                entry["live_stages"].append("comparison")
                planned_attempts+=1
                reserved+=MAX_RESERVE
    for cid,by_arm in probes.items():
        for arm,w in by_arm.items():
            info=wire_info(w);planned_attempts+=1;reserved+=info["reserve"]
            static.append({"case":cid,"arm":arm,"stage":"proposal_probe",**info,"dynamic":False})
    require(planned_attempts<=MAX_TEXT and reserved+MAX_MT_ROWS*2048<=MAX_AGGREGATE_RESERVE,
            "design_reservation_cap")
    require(sha_file(args.registry)==registry_sha,"registry_drift")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    runtime=observe_runtime(resource,root/"runtime.json")
    require(sha_file(args.registry)==registry_sha,"registry_drift")
    require(runtime["declared_context_limit"]>=MAX_RESERVE,"declared_context_capacity_insufficient")
    # Context bound is also enforced by native client before each dispatch.
    plan={"schema":"nemovox-104-mechanism-plan/v1","source":identity,"b_source":b_id,"d_source":d_id,
          "benchmark_sha256":sha_file(bench),"assessment_key_sha256":KEY_SHA,
          "producer_sha256":sha_file(SCRIPT),"registry_sha256":registry_sha,"runtime":runtime,
          "cases":cases,"probes":probes,"unavailable":unavailable,"b":{k:v for k,v in b_plan.items() if k!="cases"},
          "limits":LIMITS,"maximum_text_attempts":planned_attempts,
          "maximum_aggregate_reservation":reserved+MAX_MT_ROWS*2048,"static_wire_inventory":static,
          "native_audio":"deferred_no_independently_verified_spoken_specimen",
          "authority":"conditional_operator_authorization_2026-12-16_after_preflight",
          "status":"structural_preflight_pass","acceptance":"not_adjudicated"}
    write(root/"plan.json",plan)
    print(json.dumps({"plan_sha256":sha_file(root/"plan.json"),"attempts":planned_attempts,
        "max_aggregate_reservation":plan["maximum_aggregate_reservation"],"limits":LIMITS,
        "unavailable":unavailable,"status":plan["status"]}))


class Ledger:
    """Single-writer private one-shot ledger; settle each reserved physical attempt."""
    def __init__(self,root,*,create=False):
        self.root=Path(root)
        self.path=self.root/"ledger.json"
        if create:
            self.state={"started":time.monotonic(),"text_attempts":0,"mt_rows":0,"mt_batches":0,
                "known_work":0,"unknown_charge":0,"native_wall":0.0,"reserved":0,
                "identities":[],"stopped":False,"inflight":None}
            write(self.path,self.state)
        else:
            self.state=read(self.path)
            require(self.state["inflight"] is None and not self.state["stopped"],"prior_unsettled_or_stop")
    def save(self):
        tmp=self.root/".ledger.next"
        write(tmp,self.state)
        os.replace(tmp,self.path)
    def stop(self,reason):
        self.state["stopped"]=True
        self.state["stop_reason"]=reason
        self.save()
    def reserve(self,reserve,wall,*,text=0,mt_rows=0):
        s=self.state
        if not (not s["stopped"] and s["inflight"] is None and
                s["text_attempts"]+text<=MAX_TEXT and s["mt_rows"]+mt_rows<=MAX_MT_ROWS and
                s["mt_batches"]+int(bool(mt_rows))<=MAX_MT_BATCHES and
                s["known_work"]+s["unknown_charge"]+reserve<=MAX_WORK and
                s["native_wall"]+wall<=MAX_NATIVE_WALL and
                time.monotonic()-s["started"]+wall<=MAX_ELAPSED and
                s["reserved"]+reserve<=MAX_AGGREGATE_RESERVE):
            self.stop("prospective_budget_or_prior_stop")
            raise Blocked("prospective_budget_or_prior_stop")
        s["text_attempts"]+=text;s["mt_rows"]+=mt_rows;s["mt_batches"]+=int(bool(mt_rows))
        s["reserved"]+=reserve;s["inflight"]=reserve
        self.save()
    def settle(self,work,wall):
        s=self.state
        require(type(work) is int and work>=0 and s["inflight"] is not None and
                type(wall) in (float,int) and math.isfinite(wall) and wall>=0,"invalid_cost_settlement")
        exceeded_reserve=work>s["inflight"]
        s["known_work"]+=work;s["native_wall"]+=wall;s["inflight"]=None
        self.save()
        if exceeded_reserve or s["known_work"]+s["unknown_charge"]>MAX_WORK or s["native_wall"]>MAX_NATIVE_WALL or \
                time.monotonic()-s["started"]>MAX_ELAPSED:
            self.stop("actual_budget_exceeded")
            raise Blocked("actual_budget_exceeded")
    def fail(self):
        if self.state["inflight"] is not None:
            self.state["unknown_charge"]+=self.state["inflight"]
            self.state["inflight"]=None
        self.stop("native_or_worker_failure_no_replay")
    def dispatch(self,client,wire,prefix,canonical_sha=None):
        info=wire_info(wire)
        self.reserve(info["reserve"],TIMEOUT,text=1)
        write(prefix.with_suffix(".intent.json"),{"wire":wire,"native":info,"canonical_wire_sha256":canonical_sha})
        try:
            reply=client.complete(**wire)
            attempt,=reply["_client_request_diagnostics"]["completion_attempts"]
            receipt=cost_receipt(attempt)
            identity=[receipt["session_id"],receipt["native_request_id"]]
            require(receipt["request_sha256"]==info["sha256"] and identity not in self.state["identities"]
                    and receipt["max_tokens"]==wire["max_tokens"]
                    and receipt["thinking_budget_sent"]==wire["thinking_budget"]
                    and receipt["reasoning_effort_sent"]==wire["reasoning_effort"],
                    "native_terminal_binding")
            self.state["identities"].append(identity)
            write(prefix.with_suffix(".raw-terminal-local.json"),reply)
            choice,=reply["choices"]
            try:
                value=json.loads(choice["message"]["content"])
            except (KeyError,TypeError,ValueError):
                value=None
            write(prefix.with_suffix(".terminal.json"),{"receipt":receipt,"response_projection":value,
                "finish_reason":choice.get("finish_reason"),"raw_terminal_sha256":sha_file(prefix.with_suffix(".raw-terminal-local.json")),
                "screening":"JSON assistant content only; no provider hidden reasoning"})
            self.settle(receipt["uncached_prompt_tokens"]+receipt["output_tokens"],receipt["wall_s"])
            if receipt["wall_s"]>TIMEOUT:
                self.stop("native_wall_exceeded")
                raise Blocked("native_wall_exceeded")
            return reply
        except BaseException as exc:
            self.fail()
            write(prefix.with_suffix(".failure.json"),{"error_type":type(exc).__name__,"no_replay":True})
            raise


def load_plan(args):
    plan_path=Path(args.plan).resolve(strict=True)
    require(sha_file(plan_path)==args.plan_sha256,"plan_digest")
    p=read(plan_path)
    require(p["status"]=="structural_preflight_pass" and p["limits"]==LIMITS and
            p["assessment_key_sha256"]==KEY_SHA and p["producer_sha256"]==sha_file(SCRIPT)
            and p["registry_sha256"]==sha_file(args.registry) and
            p["benchmark_sha256"]==sha_file(args.benchmark),"plan_authority_drift")
    require(p["maximum_text_attempts"]<=MAX_TEXT and
            p["maximum_aggregate_reservation"]<=MAX_AGGREGATE_RESERVE,"plan_budget")
    return p


def text_phase(root,doc,plan,registry,ledger,*,b_only=False,embedded=None,
               embedded_media_source=None,skip_cases=()):
    life=ModelLifecycle()
    resource=load_model_resources(registry).resolve("translation_review",require_local_paths=True)
    try:
        with managed_text_client(life,resource,timeout_s=TIMEOUT,reasoning_effort="xhigh",
                                 recover_verified_errors=False) as client:
            require_campaign_runtime(client,plan["runtime"])
            client.bind_native_attempt_journal(root/"native-attempt-journal.json")
            order=[c for prefix in ("D","A","E","B") for c in doc["cases"] if c["id"].startswith(prefix)
                   and (prefix=="B")==b_only]
            for case in order:
                cid=case["id"]
                if cid in {x["case"] for x in plan["unavailable"]} or cid in skip_cases:continue
                for arm in arms(case):
                    folder=mkdir(root/(cid+"-"+arm))
                    review_case(case,arm,client=client,ledger=ledger,directory=folder,
                                planned=plan["cases"][cid][arm],
                                embedded=embedded if b_only and arm=="treatment" else None,
                                embedded_media_source=embedded_media_source if b_only and arm=="treatment" else None)
                    require(not ledger.state["stopped"],"campaign_latched")
                if cid in plan["probes"]:
                    for arm,w in plan["probes"][cid].items():
                        folder=mkdir(root/(cid+"-"+arm))
                        reply=ledger.dispatch(client,w,folder/"proposal")
                        co,_=cohort(case,arm)
                        targets=[tr._entry(r,i) for i,r in enumerate(co["rows"]) if cu.uid(r) in co["targets"]]
                        try:
                            require(reply["choices"][0]["finish_reason"]=="stop","probe_unsettled")
                            entries=tr._native_proposals(reply,targets,require_advisory=True,
                                allow_evidence=False,reference_ids=set(co["targets"]))
                        except (ValueError,KeyError,TypeError,Blocked):
                            write(folder/"outcome.json",{"case":cid,"arm":arm,"status":"settled_invalid_no_retry"})
                        else:
                            write(folder/"outcome.json",{"case":cid,"arm":arm,"status":"generation_only_oracle_or_hint",
                                  "proposals":{uid:item["corrected_text"] for uid,item in entries.items()}})
    finally:
        write(root/"lifecycle.json",lifecycle_projection(life.selected_stages))
    require(len(life.selected_stages)==1 and life.selected_stages[0].get("gpu_restored") is True
            and life.selected_stages[0].get("stage_completed") is True,"owned_release_unproved")


def editorial_run(args,root,plan,ledger,media):
    from nvidia_transcribe import embedded_source as es, specialist_translation as mt
    from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig,generate_subtitles
    from nvidia_transcribe.translation import TranslationConfig
    from nvidia_transcribe.owned_model_unit import OwnedUnit
    from nvidia_transcribe.selected_models import admit_mt,assert_unchanged
    registry=load_model_resources(args.registry)
    resources={role:registry.resolve(role,require_local_paths=True)
               for role in ("primary_translation","fallback_translation")}
    asset_ids={}
    for role,r in resources.items():
        identities=admit_mt(r.adapter,r.checkpoint_path,r.manifest_path)
        require(plan["b"]["mt_assets"][role]=={"fingerprint":r.fingerprint(),
            "identity_sha256":digest(identities),"files":len(identities)},"editorial_asset_drift")
        asset_ids[role]=identities
    require(sha_file(media)==plan["b"]["media_sha256"],"editorial_media_drift")
    cfg=SubtitlePipelineConfig(source_language="zh",source_route="subtitle",subtitle_stream_index=1,
        source_quality="off",review_evidence="off",adaptive_semantics="off",
        translation=TranslationConfig(backend="specialist"),
        translation_review=tr.TranslationReviewConfig(profile="off"),
        subtitles=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"),
        resume_translation=False,resume_translation_review=False)
    lifecycle=ModelLifecycle()
    original=mt.run_mt
    wait=OwnedUnit.wait_worker
    adapters=[]
    def bounded_wait(unit,timeout=18000,guard=lambda:None):
        return wait(unit,timeout=min(timeout,MT_WAIT),guard=guard)
    def bounded_mt(resource,items,life,**kwargs):
        require(not kwargs and resource.adapter in ("hy_mt3_worker","plamo_worker") and
                resource.adapter not in adapters and len(items)<=4 and items and
                set(x["id"] for x in items)<=set(plan["b"]["editorial_owners"]),
                "unexpected_editorial_worker_batch")
        require((not adapters and resource.adapter=="hy_mt3_worker") or
                (adapters==["hy_mt3_worker"] and resource.adapter=="plamo_worker"),"editorial_adapter_order")
        reserve=len(items)*2048
        ledger.reserve(reserve,MT_WALL_RESERVATION,mt_rows=len(items))
        adapters.append(resource.adapter)
        prefix=root/("mt-"+str(len(adapters)))
        write(prefix.with_suffix(".intent.json"),{"adapter":resource.adapter,"items":items,"reserve":reserve})
        try:
            rows,batch=original(resource,items,life)
            write(prefix.with_suffix(".terminal.json"),{"rows":rows,"batch":batch})
            require(batch["gpu_restored"] is True,"mt_release_unproved")
            ledger.settle(sum(r["input_tokens"]+(r["output_tokens"] or 0) for r in rows),batch["wall_s"])
            if batch["wall_s"]>MT_WALL_RESERVATION:
                ledger.stop("mt_wall_exceeded")
                raise Blocked("mt_wall_exceeded")
            return rows,batch
        except BaseException as exc:
            ledger.fail()
            write(prefix.with_suffix(".failure.json"),{"type":type(exc).__name__,"no_replay":True})
            raise
    out=root/"output"
    def no_asr(*a,**k):
        raise Blocked("editorial_asr_forbidden")
    with patch.object(mt,"run_mt",bounded_mt),patch.object(OwnedUnit,"wait_worker",bounded_wait), \
            patch("nvidia_transcribe.subtitle_pipeline.process_moss_media",no_asr):
        metadata=generate_subtitles(media,output_dir=out,config=cfg,lifecycle=lifecycle,
                                    lifecycle_resources=resources)
    contract=read(out/"translated.contract.json")
    es.validate_contract(contract)
    require(contract["embedded_source"]["sha256"]==plan["b"]["editorial_sha256"]
            and metadata["embedded_source_route"]["asr_acquisition"]=="skipped_editorial_route"
            and not (out/"asr").exists() and all(r["speaker_id"] is None for r in contract["utterances"]),
            "editorial_authority")
    from nvidia_transcribe.delivery_validation import render_inventory
    rendered={fmt:Path(metadata["files"][fmt]).read_bytes() for fmt in ("srt","ass")}
    inventory=render_inventory(contract,metadata,rendered,contract_sha256=sha_file(out/"translated.contract.json"))
    for identities in asset_ids.values():assert_unchanged(identities)
    write(root/"outcome.json",{"status":"editorial_route_executed_pending_assessment",
        "source_kind":contract["source_kind"],"asr_acquisition":"skipped_editorial_route",
        "scope":"actual specialist translation of explicitly selected authored editorial track; not speech truth or measured counterfactual savings",
        "rows":[{k:r.get(k) for k in ("id","source_text","source_start","source_end","speaker_id",
                                     "translated_text","mt_receipt_sha256")} for r in contract["utterances"]],
        "rendered":{fmt:{"sha256":sha(raw),"text":raw.decode()} for fmt,raw in rendered.items()},
        "inventory":inventory,"translation":metadata["translation"]})


def b_execute(args):
    exact_root(Path.cwd(),B_SHA)
    plan=load_plan(args)
    root=Path(args.output)
    ledger=Ledger(root.parent)
    permit=read(Path(args.plan).parent/"live-consumption.json")
    require(permit=={"plan_sha256":args.plan_sha256,"output":str(root.parent.resolve())}
            and root==root.parent/"b" and read(root.parent/"campaign-start.json")==permit
            and exact_root(Path.cwd(),B_SHA)==plan["b_source"],"b_execution_authority")
    write(root/"b-start.json",permit)
    pre=Path(args.plan).parent/"b"
    media=pre/"authored.mkv"
    from nvidia_transcribe import embedded_source as es
    receipt=read(pre/"supplement-receipt.json")
    es.validate_record(receipt)
    require(receipt["sha256"]==plan["b"]["supplement_sha256"] and
            sha_file(media)==plan["b"]["media_sha256"],"b_input_drift")
    # Qualify explicit editorial route first, then supplemental semantic wires.
    if plan["b"]["editorial_ready"]:
        editorial_run(args,mkdir(root/"editorial"),plan,ledger,media)
    else:
        write(mkdir(root/"editorial")/"outcome.json",{"status":"asset_preflight_blocked","scope":"no specialist dispatch"})
    text_phase(mkdir(root/"text"),benchmark(args.benchmark),plan,args.registry,ledger,
               b_only=True,embedded=receipt,embedded_media_source=read(pre/"editorial-contract.json")["source"])
    write(root/"complete.json",{"status":"executed_pending_assessment"})


def export(root,plan,plan_sha,status):
    """Bounded private projection; originals stay in owner-private scratch."""
    allowed={"outcome.json","proposal.intent.json","proposal.terminal.json","proposal.failure.json",
        "supplement.intent.json","supplement.terminal.json","supplement.failure.json",
        "comparison.intent.json","comparison.terminal.json","comparison.failure.json",
        "mt-1.intent.json","mt-1.terminal.json","mt-1.failure.json",
        "mt-2.intent.json","mt-2.terminal.json","mt-2.failure.json","lifecycle.json",
        "continuation.json","recovery.json","preflight-receipt.json"}
    members={}
    for path in sorted(root.rglob("*.json")):
        if path.name in allowed:
            # Do not export the full specialist worker batch (host paths).
            # Native rows and screened cost/identity fields suffice here.
            raw=path.read_bytes()
            if path.name.startswith("mt-") and path.name.endswith(".terminal.json"):
                d=json.loads(raw)
                batch=d["batch"]
                d["batch"]={k:batch[k] for k in ("identity","settings","packages","device","compute_capability",
                    "torch_cuda","worker_sha256","python_sha256","gpu_restored","wall_s","row_sha256_by_id") if k in batch}
                d["raw_terminal_sha256"]=sha(raw)
                raw=(json.dumps(d,ensure_ascii=False,indent=2)+"\n").encode()
            members[str(path.relative_to(root))]=raw
    ledger=read(root/"ledger.json")
    # In-flight on abrupt interruption is charged as unknown; never re-enter.
    summary={"schema":"nemovox-104-campaign-result/v1","status":status,
             "plan_sha256":plan_sha,"source":plan["source"],"b_source":plan["b_source"],
             "d_source":plan["d_source"],"benchmark_sha256":plan["benchmark_sha256"],
             "assessment_key_sha256":KEY_SHA,"limits":LIMITS,
             "cost":{k:ledger[k] for k in ("text_attempts","mt_rows","mt_batches","known_work",
                "unknown_charge","native_wall","reserved","stopped","inflight")},
             "charged_work_including_inflight":ledger["known_work"]+ledger["unknown_charge"]+(ledger["inflight"] or 0),
             "native_audio":plan["native_audio"],"unavailable":plan["unavailable"],
             "outcomes":[{"path":k,"status":json.loads(v).get("status")} for k,v in members.items()
                         if k.endswith("outcome.json")],"semantic_acceptance":"not_adjudicated"}
    if "continuation" in plan:
        summary["continuation"]=plan["continuation"]
        summary["charged_elapsed_s"]=time.monotonic()-ledger["started"]
    write(root/"summary.json",summary)
    members["summary.json"]=(root/"summary.json").read_bytes()
    manifest={"plan_sha256":plan_sha,"benchmark_sha256":plan["benchmark_sha256"],"assessment_key_sha256":KEY_SHA,
              "payloads":{k:{"sha256":sha(v),"bytes":len(v)} for k,v in members.items()},
              "scope":"authored inputs; screened actual native terminal projections, no hidden reasoning"}
    members["manifest.json"]=(json.dumps(manifest,indent=2)+"\n").encode()
    require(sum(map(len,members.values()))<=8*1024*1024,"private_projection_cap")
    path=root/"private-evidence.tar.gz"
    with tarfile.open(path,mode="x:gz") as tar:
        for name,raw in members.items():
            info=tarfile.TarInfo("nemovox-104-private/"+name)
            info.size=len(raw);info.mode=0o600
            tar.addfile(info,io.BytesIO(raw))
    print(json.dumps({"summary_sha256":sha_file(root/"summary.json"),"archive_sha256":sha_file(path),
        "archive_bytes":path.stat().st_size,"manifest_sha256":sha(members["manifest.json"]),"status":status}))


def run(args):
    plan=load_plan(args)
    require(args.confirm_live and exact_root(Path.cwd(),args.commit)==plan["source"] and
            external_root(args.b_root,B_SHA)==plan["b_source"] and external_root(args.d_root,D_SHA)==plan["d_source"],
            "exact_execution_authority")
    root=safe_root(args.output)
    permit={"plan_sha256":args.plan_sha256,"output":str(root.resolve())}
    write(Path(args.plan).parent/"live-consumption.json",permit)
    write(root/"campaign-start.json",permit)
    ledger=Ledger(root,create=True)
    status="blocked_or_partial"
    try:
        if plan["b"]["status"]=="preflight_pass":
            child(args.b_root,"b-execute",["--benchmark",args.benchmark,"--plan",args.plan,
                "--plan-sha256",args.plan_sha256,"--registry",args.registry,"--output",mkdir(root/"b")])
            ledger=Ledger(root)
        text_phase(mkdir(root/"main"),benchmark(args.benchmark),plan,args.registry,ledger)
        write(root/"main-complete.json",{"status":"completed"})
        status="executed_pending_assessment"
    finally:
        if sha_file(args.registry)!=plan["registry_sha256"]:
            status="registry_drift"
        export(root,plan,args.plan_sha256,status)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("prepare","run","capture-b","d-transform","b-execute"):
        q=sub.add_parser(mode)
        q.add_argument("--output",required=True,type=Path)
        if mode in ("prepare","run"):
            for name in ("commit","b-root","d-root"):
                q.add_argument("--"+name,required=True)
        if mode!="d-transform":
            q.add_argument("--benchmark",required=True,type=Path)
            q.add_argument("--registry",required=True,type=Path)
        if mode in ("capture-b","d-transform"):
            q.add_argument("--input",required=True,type=Path)
        if mode in ("run","b-execute"):
            q.add_argument("--plan",required=True,type=Path)
            q.add_argument("--plan-sha256",required=True)
        if mode=="run":
            q.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    {"prepare":prepare,"run":run,"capture-b":capture_b,"d-transform":d_transform,"b-execute":b_execute}[args.mode](args)


if __name__=="__main__":
    main()
