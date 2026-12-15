"""Issue #97 bounded native qualification: frozen matched contrast, realization,
and actual dual-format delivery. No acquisition, ASR, MT, or deployment.

Prepare does not infer. Run is explicit, exact-source, one-shot and private.
Retained F01/F02/F06 are exposed regression subsets, never novel cases.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import tarfile
import time
from unittest.mock import patch

from nvidia_transcribe import allocation_contrast as ac, connected_units, adaptive_semantics as adaptive
from nvidia_transcribe import pressure_conditioning as pc
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes, QUALITY_RETRY_TOKENS
from nvidia_transcribe.pressure_delivery import physical_snapshot
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_execution import comparison_ownership, keyed_schema, keyed_decisions
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.issue97_physical import allocation_gain
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (private_dir, stable_read, observe_runtime,
    require_campaign_runtime, lifecycle_projection, primary_rows, immutable)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source, mt_inventory

SCHEMA = "nemovox-97-qualification/v2"
AUDIT_SHA = "8b08bc88473a15655ef8630d283c541c940cf84fafc6cc7b7f9bc3d1d059ba56"
AUDIT_MANIFEST = "fd4aa5ba4dd24a12b78a03ecf3ffafc7ed758efaae231b49bd96bb34accf19f6"
CONTRAST_SHA = "809ab075832684250b3cb267cd6d856fffb395f3b77283271c65438b8c7566e0"
LIMITS = {"matched": 24, "realization": 12, "known_work": 600000,
          "wall_s": 5400, "timeout_s": 180, "owners_per_comparison": 4}
ARMS = ("control", "proposal_only", "integrated")
SUFFIX_ANCHOR = "Avoid repeated whitespace and long reasoning in the final answer."


def source(root, commit):
    result = admit_source(root, commit)
    root = Path(root).resolve()
    for module in (ac, pc, adaptive):
        require(Path(module.__file__).resolve().is_relative_to(root/"src"), "Candidate import drift")
    require(Path(__file__).resolve().is_relative_to(root/"scripts"), "Qualification import drift")
    return result


def safe_root(path):
    p = Path(path).absolute()
    require(not p.exists() and p.parent.is_dir(), "Fresh private output required")
    parent = p.parent.resolve(strict=True)
    require(not any((q/".git").exists() for q in (parent, *parent.parents)),
            "Private evidence must be outside Git")
    return private_dir(parent/p.name)


def retained_excerpts(path):
    require(sha_file(path) == AUDIT_SHA, "Wrong accepted Slice 1 archive")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        require(len(names) == len(set(names)) == 27 and
                all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                    and ".." not in PurePosixPath(m.name).parts
                    and str(PurePosixPath(m.name)) == m.name for m in members),
                "Unsafe/incorrect private archive inventory")
        manifest_bytes = archive.extractfile("manifest.json").read()
        require(hashlib.sha256(manifest_bytes).hexdigest() == AUDIT_MANIFEST,
                "Wrong accepted Slice 1 manifest")
        items = json.loads(manifest_bytes)["items"]
        require(set(items) == set(names)-{"manifest.json"}, "Incomplete archive commitments")
        for name, item in items.items():
            data = archive.extractfile(name).read()
            require(len(data) == item["size"] and hashlib.sha256(data).hexdigest() == item["sha256"],
                    "Slice 1 archive member mismatch")
        excerpts = json.load(archive.extractfile("f01-f02-f06-checkpoint-excerpts.json"))
    require(sha_file(path) == AUDIT_SHA and set(excerpts) == {"F01","F02","F06_a","F06_b"},
            "Slice 1 input drift")
    return excerpts


def matched_pair(label, wire, *, candidate_present):
    """Exactly one system-instruction change; schema, payload and controls equal."""
    original = deepcopy(wire)
    candidate = deepcopy(wire)
    payload = json.loads(wire["messages"][-1]["content"])
    aliases, _, owners = comparison_ownership(payload, wire["response_format"]["schema"])
    require(len(aliases) <= LIMITS["owners_per_comparison"], "Owner bound")
    guidance = ac.comparison_guidance(payload, accessibility=True)
    if candidate_present:
        value = original["messages"][0]["content"]
        require(value.count(guidance) == 1, "Candidate guidance not uniquely bound")
        original["messages"][0]["content"] = value.replace(guidance, "", 1)
    else:
        value = candidate["messages"][0]["content"]
        require(value.count(SUFFIX_ANCHOR) == 1 and guidance not in value,
                "Historical comparison insertion boundary not identified")
        candidate["messages"][0]["content"] = value.replace(SUFFIX_ANCHOR, guidance+SUFFIX_ANCHOR, 1)
    require(original["messages"][0]["content"] != candidate["messages"][0]["content"],
            "No actual intervention")
    require(original["messages"][1:] == candidate["messages"][1:] and
            {k:v for k,v in original.items() if k!="messages"} ==
            {k:v for k,v in candidate.items() if k!="messages"}, "Confounded comparator pair")
    return {"label": label, "control": original, "candidate": candidate, "owners": owners,
            "scope": "fixed actual alternatives; comparator instruction only"}


def retained_pair(label, item):
    """Project one exact retained owned allocation; all other rows stay context.
    Both fresh arms use this same subset; the historical result is not imputed.
    """
    req = item["checkpoint_request"]
    require(digest(req) == item["request_sha256"] and digest(req["response"]) == item["response_sha256"],
            "Retained comparator digest mismatch")
    messages = deepcopy(req["messages"])
    payload = json.loads(messages[-1]["content"])
    aliases, rows, owners = comparison_ownership(payload, req["schema"])
    owner = item["owner"]
    require(owner in owners, "Retained owner missing")
    alias, = [k for k,v in aliases.items() if v == owner]
    new_aliases, schema = keyed_schema([owner])
    key, = new_aliases
    blocks = []
    for block in payload["ordered_passage"]:
        if block.get("context_only") is True:
            blocks.append(block)
        elif block["key"] == alias:
            blocks.append({**block, "key": key})
        else:
            blocks.extend({"context_only": True, "row": row} for row in block["constituents"])
    payload["ordered_passage"] = blocks
    _, actual_rows, actual_owners = comparison_ownership(payload, schema)
    require(actual_rows == rows and actual_owners == {owner: owners[owner]},
            "Subset changed source or alternatives")
    messages[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",",":"))
    attempts = req["diagnostics"]["completion_attempts"]
    require(len(attempts)==1 and req["diagnostics"]["input_image_count"]==0, "Retained text-only controls")
    a = attempts[0]
    wire = {"messages": messages, "response_format": {"type":"json_schema","schema":schema},
            "max_tokens": a["max_tokens"], "temperature": 0.0,
            "thinking_budget": a["thinking_budget_sent"], "reasoning_effort": a["reasoning_effort_sent"],
            "strict_reasoning_effort": True, "stop_on_whitespace_loop": True}
    pair = matched_pair(label, wire, candidate_present=False)
    pair.update(historical_request_sha256=item["request_sha256"],
                historical_response_sha256=item["response_sha256"],
                historical_choice=item["replayed_choice"], exposed=True,
                subset_not_historical_request=True)
    return pair


def authored_rows(cases):
    """Construct labelled synthetic diagnostic scenes, not claimed native audio.
    No assessor key is read. A08/A14 question is read-only context.
    A16 sign/lyric is intentionally not routed to the native dialogue model.
    """
    rows, proposals, targets = [], {}, []
    def add(uid, text, primary, proposal, speaker, start, end, owned):
        rows.append({"id":uid,"source_text":text,"speaker_id":speaker,
                     "source_start":start,"source_end":end,"translated_text":primary,
                     "machine_translated_text":primary,"timestamp_provenance":{
                     "backend":"moss_events","native_event_index":len(rows),
                     "timing_status":"observed_segment"}})
        if owned:
            targets.append(uid)
            proposals[uid] = proposal
    for i, case in enumerate(cases):
        cid=case["id"]
        require(cid != "A16", "Non-dialogue no-op not a native inference fixture")
        start=1.+10*i
        text=case["source"]
        if cid in ("A08","A14"):
            q,text=text.split("乙：",1)
            q=q.removeprefix("甲：")
            if cid=="A14":
                text=text.removesuffix("没有别的身份线索。")
            add(cid+"-context", q, ("Have you found Amin?" if cid=="A08" else
                "Is everyone here?"), None, cid+"-question", start,start+1.,False)
            start+=1.5
        texts=[s.strip() for s in text.split("|")]
        require(len(texts)==len(case["primary"])==len(case["proposal"]), "Authored allocation mismatch")
        geometry=(case.get("geometry") or {}).get("members")
        for j,(s,primary,proposal) in enumerate(zip(texts,case["primary"],case["proposal"],strict=True)):
            g=geometry[j] if geometry else {"start_s":0.,"end_s":4.,"speaker":"S1"}
            add(f"{cid}-{j+1}", s,primary,proposal,cid+"-"+g["speaker"],
                start+g["start_s"],start+g["end_s"],True)
    for group in connected_units.nominate(rows):
        require(all(connected_units.uid(r).startswith("A15-") for r in group),
                "Unexpected synthetic connected candidate")
        record={**connected_units.request_record(group, []),
                "joint_mt":" ".join(r["machine_translated_text"] for r in group),
                "joint_input_tokens":1}  # authored structural fixture, not native MT evidence
        for row in group:
            row["translation_unit_candidate"]=deepcopy(record)
    if any(c["id"]=="A15" for c in cases):
        require(any(len(g)==2 for g in connected_units.groups(rows)), "Missing atomic authored control")
    connected_units.bind_selected_units(rows,connected_units.groups(rows),set(r["id"] for r in rows))
    return rows, proposals, targets


def config():
    # Current canonical native stage controls; explicit bounded comparison and
    # generation cap, no hidden second physical attempt. Not a deployed default change.
    return TranslationReviewConfig(profile="balanced",max_tokens=QUALITY_RETRY_TOKENS,
        max_evidence_requests_per_batch=0,batch_size=6)


class Capture:
    """No native client. Capture the exact canonical wire for fixed alternatives."""
    def __init__(self, proposals):
        self.proposals=proposals
        self.wires=[]
    def complete(self, **wire):
        payload=json.loads(wire["messages"][-1]["content"])
        if "target_utterances" in payload:
            rows=[]
            for t in payload["target_utterances"]:
                uid=t["utterance_id"]
                rows.append({"utterance_id":uid,"corrected_text":self.proposals[uid],
                    "reason":"Fixed authored alternative for comparator isolation.",
                    "discourse_terms":[],"evidence_request":{"kind":"none","reference_id":"",
                    "question":"","reason":"Controlled text-only case.","focus":"none"}})
            body={"reviews":rows}
        else:
            aliases,_,_=comparison_ownership(payload,wire["response_format"]["schema"])
            self.wires.append(deepcopy(wire))
            # Offline capture only. This placeholder never enters a native
            # request and is never treated as an assessed semantic outcome.
            body={"decisions":{key:{"findings":[{"dimension":"meaning","criterion":"offline_capture",
                "source_basis":"Structural capture, not semantic assessment.","materiality":"minor",
                "original":"supported","proposal":"supported"}],"reason":"Offline capture only."}
                for key in aliases}}
        return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body,ensure_ascii=False)}}]}


def authored_pairs(cases):
    by_id={c["id"]:c for c in cases}
    require(len(by_id)==18 and set(by_id)=={f"A{i:02d}" for i in range(1,19)}, "Frozen authored cohort")
    ordinary=[c for c in cases if c["id"] not in ("A08","A14","A16")]
    groups=[ordinary[i:i+3] for i in range(0,len(ordinary),3)]+[[by_id["A08"]],[by_id["A14"]]]
    pairs=[]
    for group in groups:
        rows,proposals,targets=authored_rows(group)
        capture=Capture(proposals)
        _,report=review_translated_utterances(rows,source_language="zh",config=config(),
            text_client=capture,resume=False,target_utterance_ids=set(targets),adaptive_semantics=True)
        require(report["status"]=="completed" and len(capture.wires)==1, "Authored canonical wire capture")
        pairs.append(matched_pair("+".join(c["id"] for c in group),capture.wires[0],
                                  candidate_present=True))
    return pairs


def natural_input(spec):
    """Admit one already acquired, independently screened natural family.
    Spec is private; no acquisition or guessing of recording identity.
    """
    require(spec["exposure_status"]=="unseen_independently_screened" and
            isinstance(spec["exposure_basis"],str) and spec["exposure_basis"].strip(),
            "Independent natural exposure not established")
    c=stable_read(spec["contract"],spec["contract_sha256"])
    admit_baseline_contract(c)
    require((c.get("translation_review") or {}).get("status") in (None,"disabled"),
            "Natural input must be pre-candidate source/MT")
    require(is_sha(c["source"].get("content_sha256")) and
            c["source"]["content_sha256"]==spec["media_sha256"], "Natural media identity")
    mt=stable_read(spec["mt_checkpoint"],spec["mt_checkpoint_sha256"])
    inventory=mt_inventory(c,mt)
    require(inventory["state"]=="validated_with_checkpoint", "Natural MT authority")
    rows=primary_rows(c)
    targets=spec["target_ids"]
    require(isinstance(targets,list) and 1<=len(targets)<=6 and len(set(targets))==len(targets),
            "Natural bounded target IDs")
    groups=connected_units.groups(rows)
    selected=[g for g in groups if any(connected_units.uid(rows[i]) in targets for i in g)]
    require(len(selected)==2 and selected[0][-1]+1==selected[1][0] and
            [connected_units.uid(rows[i]) for g in selected for i in g]==targets,
            "Natural input needs two complete adjacent allocations")
    meta=stable_read(spec["metadata"],spec["metadata_sha256"])
    cfg=meta["render_config"]
    SubtitleConfig(**cfg)
    obs=None
    expected=(meta.get("presentation") or {}).get("observations_sha256")
    if expected:
        require(expected==spec.get("observations_sha256"), "Natural presentation binding")
        obs=stable_read(spec["observations"],expected)
    require(cfg["ass_layout"]!="auto" or obs is not None,"Natural presentation unavailable")
    return {"label":"natural-1","contract":c,"rows":rows,"targets":targets,
            "render_config":cfg,"observations":obs,"language":c["source_language"],
            "media_sha256":spec["media_sha256"],"scope":"novel natural; exposure is host-attested",
            "input_commitments":{k:v for k,v in spec.items() if k.endswith("sha256")}}


def prepare(args):
    # The previous Slice 2 execution remains immutable at its producing commit.
    # No new native plan may bypass the actual physical-opportunity preflight.
    from scripts.issue97_preflight import prepare_refinement
    prepare_refinement(args)


class Ledger:
    def __init__(self):
        self.reserved={"matched":0,"realization":0}
        self.work=0
        self.wall=0.
        self.started=time.monotonic()
        self.identities=set()
        self.stopped=False
        self.unknown=0
    def report(self):
        return {"reserved":self.reserved,"known_work_tokens":self.work,"native_wall_s":self.wall,
                "elapsed_s":time.monotonic()-self.started,"settled":len(self.identities),
                "stopped":self.stopped,"unknown_work_attempts":self.unknown}


class Bounded:
    def __init__(self,client,directory,ledger,category):
        self.client,self.directory,self.ledger,self.category=client,directory,ledger,category
        self.calls=0
        self.receipts=[]
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self,**kwargs):
        try:
            return self._complete(**kwargs)
        except BaseException:
            # Canonical review may catch a request rejection. Latch the
            # campaign stop even for a pre-dispatch failure.
            self.ledger.stopped=True
            raise

    def _complete(self,**kwargs):
        l=self.ledger
        require(not l.stopped and kwargs.get("retry_max_tokens") is None,"Prior stop or multiple attempts")
        payload=json.loads(kwargs["messages"][-1]["content"])
        if "ordered_passage" in payload:
            aliases,_,_=comparison_ownership(payload,kwargs["response_format"]["schema"])
            require(len(aliases)<=LIMITS["owners_per_comparison"],"Comparison owner bound")
        else:
            require(self.category=="realization" and "target_utterances" in payload
                    and len(payload["target_utterances"])<=6,"Unplanned native stage")
        body,images=wire_body(kwargs["messages"],kwargs["max_tokens"],kwargs["thinking_budget"],
            kwargs["reasoning_effort"],kwargs["response_format"],kwargs["temperature"])
        raw=wire_bytes(body)
        require(not images,"No supplementary/visual acquisition")
        # Conservative pre-dispatch text wire proxy plus output cap. Exact
        # known work is settled from native terminal usage; unknown stays unknown.
        reserve=len(raw)+8192+kwargs["max_tokens"]
        require(l.reserved[self.category]<LIMITS[self.category] and
                l.work+reserve<=LIMITS["known_work"] and
                time.monotonic()-l.started+LIMITS["timeout_s"]<LIMITS["wall_s"],
                "Prospective qualification ceiling")
        self.calls+=1
        l.reserved[self.category]+=1
        prefix=self.directory/f"call-{self.calls:03d}"
        native_sha=hashlib.sha256(raw).hexdigest()
        write_new(prefix.with_suffix(".intent.json"),{"kwargs":kwargs,"request_sha256":digest(kwargs),
            "native_wire_sha256":native_sha,"conservative_reservation":reserve})
        settled=False
        try:
            reply=self.client.complete(**kwargs)
            attempts=reply["_client_request_diagnostics"]["completion_attempts"]
            require(len(attempts)==1,"Physical attempt reservation mismatch")
            receipt=cost_receipt(attempts[0])
            identity=(receipt["session_id"],receipt["native_request_id"])
            work=receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
            wall=receipt["wall_s"]
            require(receipt["request_sha256"]==native_sha and identity not in l.identities
                    and type(work) is int and work>=0 and type(wall) in (float,int)
                    and math.isfinite(wall) and wall>=0,"Native terminal identity or cost")
            l.identities.add(identity)
            self.receipts.append(receipt)
            l.work+=work
            l.wall+=wall
            settled=True
            write_new(prefix.with_suffix(".terminal.json"),{"receipt":receipt,"response":reply})
            require(l.work<=LIMITS["known_work"] and l.wall<=LIMITS["wall_s"],"Actual ceiling exceeded")
            return reply
        except BaseException as exc:
            l.stopped=True
            if not settled:
                l.unknown+=1
            error={"error_type":type(exc).__name__,"known_positive_terminal":settled,
                   "disposition":"stop_no_replay"}
            if isinstance(getattr(exc,"receipt",None),dict):
                error["verified_error_receipt"]=exc.receipt
            write_new(prefix.with_suffix(".failure.json"),error)
            raise


def check_release(life, budget):
    if budget and budget.calls:
        require(len(life.selected_stages)==1 and
                life.selected_stages[0].get("gpu_restored") is True and
                life.selected_stages[0].get("stage_completed") is True,"Owned stage release unproved")


def comparator_run(directory,plan,resource,ledger):
    life=ModelLifecycle()
    budget=None
    results=[]
    try:
        with managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                 reasoning_effort="xhigh",recover_verified_errors=False) as client:
            require_campaign_runtime(client,plan["runtime"])
            client.bind_native_attempt_journal(directory/"comparator-journal.json")
            budget=Bounded(client,directory,ledger,"matched")
            for index,pair in enumerate(plan["pairs"]):
                item={"label":pair["label"],"arms":{}}
                # Alternate order prospectively to limit fixed order confounding.
                order=("control","candidate") if index%2==0 else ("candidate","control")
                for arm in order:
                    wire=pair[arm]
                    reply=budget.complete(**wire)
                    payload=json.loads(wire["messages"][-1]["content"])
                    schema=wire["response_format"]["schema"]
                    aliases,_,_=comparison_ownership(payload,schema)
                    try:
                        decision=keyed_decisions(reply,aliases,schema=schema,payload=payload)
                    except (ValueError,TypeError,KeyError,IndexError):
                        item["arms"][arm]={"status":"settled_invalid_no_retry","call":budget.calls}
                    else:
                        item["arms"][arm]={"status":"decoded","call":budget.calls,"decisions":decision}
                    write_new(directory/f"pair-{index:02d}-{arm}.json",item["arms"][arm])
                results.append(item)
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(life.selected_stages))
        write_new(directory/"cost.json",ledger.report())
    check_release(life,budget)
    return results


def render_snapshot(directory,cohort,rows,report):
    contract={**cohort["contract"],"utterances":rows,"translation_review":report}
    rendered=render_subtitles(contract,output_dir=directory,
        episode_stem=cohort.get("episode_stem","qualification"),
        config=SubtitleConfig(**cohort["render_config"]),formats=("ass","srt"),
        presentation_observations=cohort["observations"],require_reconciled_delivery=True)
    require(not rendered["no_renderable_dialogue"],"No physical delivery")
    files={fmt:Path(path).read_bytes() for fmt,path in rendered["outputs"].items()}
    return physical_snapshot(contract,{**rendered,"files":rendered["outputs"],
                                      "subtitles":rendered["stats"]},files)


def realize(directory,cohort,arm,plan,resource,ledger,*,measure_physical=False):
    cfg=config()
    rows=deepcopy(cohort["rows"])
    targets=set(cohort["targets"])
    render_cfg=SubtitleConfig(**cohort["render_config"])
    # Preserve exact old preview in the isolated proposal pair. Integrated
    # arm uses actual ordinary automatic candidate admission. Do not alter
    # the canonical renderer or findings reducer.
    if arm=="integrated":
        budgets=adaptive.pressure_budgets(cohort["contract"],rows,render_cfg,cohort["observations"])
    else:
        raw=pc.preview(cohort["contract"],rows,render_cfg,cohort["observations"],permit_next_clamp=True)
        by_id={connected_units.uid(r):r for r in rows}
        budgets=pc.validate(rows,{uid:b for uid,b in raw.items() if pc.qualification_eligible(by_id[uid],b)})
    budgets={uid:b for uid,b in budgets.items() if uid in targets}
    from nvidia_transcribe.allocation_physics import physical_context_for
    physical=physical_context_for(cohort["contract"],rows,render_cfg,cohort["observations"]) if measure_physical else None
    require(not measure_physical or (arm=="integrated" and physical is not None),
            "Measured realization requires ordinary physical context")
    write_new(directory/"budget-projection.json",budgets)
    life=ModelLifecycle()
    bounded=None
    checkpoint=directory/"review.json"
    proposal_patch=(patch.object(ac,"proposal_guidance",return_value="") if arm=="control" else nullcontext())
    compare_patch=(patch.object(ac,"comparison_guidance",return_value="") if arm!="integrated" else nullcontext())
    try:
        with proposal_patch,compare_patch,managed_text_client(life,resource,timeout_s=LIMITS["timeout_s"],
                                     reasoning_effort="xhigh",recover_verified_errors=False) as client:
            require_campaign_runtime(client,plan["runtime"])
            bounded=Bounded(client,directory,ledger,"realization")
            selected,report=review_translated_utterances(rows,source_language=cohort["language"],config=cfg,
                text_client=bounded,checkpoint_path=checkpoint,resume=False,
                target_utterance_ids=targets,recording_media_sha256=cohort["media_sha256"],
                adaptive_semantics=True,physical_display_budgets=budgets or None,
                physical_context=physical)
            write_new(directory/"selected.json",selected)
            write_new(directory/"review-report.json",report)
            require(report["status"]=="completed","Incomplete canonical review")
            require(len(rows)==len(selected) and all(immutable(a)==immutable(b)
                    for a,b in zip(rows,selected,strict=True)),"Source/MT identity changed")
            require(all(a==b for a,b in zip(rows,selected,strict=True)
                        if connected_units.uid(a) not in targets),"Unowned row changed")
            connected_units.validate_selected_units(selected,require_complete=True)
            require([cost_receipt(x) for x in report["native_attempts"]]==bounded.receipts,
                    "Canonical native receipt disagreement")
            identity=client.execution_fingerprint
            runtime=client.execution_receipt
            # Current version continuation under identical intervention, no
            # inference. This is not an old-checkpoint compatibility claim.
            class NoCalls:
                execution_fingerprint=identity
                execution_receipt=runtime
                def complete(self,**kwargs):
                    raise AssertionError("Completed exact current review attempted inference")
            saved=sha_file(checkpoint)
            resumed_physical=physical_context_for(cohort["contract"],rows,render_cfg,cohort["observations"]) if measure_physical else None
            again,again_report=review_translated_utterances(deepcopy(rows),source_language=cohort["language"],
                config=cfg,text_client=NoCalls(),checkpoint_path=checkpoint,resume=True,
                target_utterance_ids=targets,recording_media_sha256=cohort["media_sha256"],
                adaptive_semantics=True,physical_display_budgets=budgets or None,
                physical_context=resumed_physical)
            require(not measure_physical or (resumed_physical.attempted==0
                and again_report["physical_preview_execution"]["reconciliation_owner_attempts_this_invocation"]==0
                and again_report.get("physical_reconciliation")==report.get("physical_reconciliation")),
                "Completed continuation rerendered previews or changed reconciliation")
            require(again==selected and again_report["api_calls"]==0 and sha_file(checkpoint)==saved,
                    "Current continuation mismatch")
    finally:
        write_new(directory/"lifecycle.json",lifecycle_projection(life.selected_stages))
        write_new(directory/"cost.json",ledger.report())
    check_release(life,bounded)
    contract={**cohort["contract"],"utterances":selected,"translation_review":report}
    replay=replay_comparisons(contract,read(checkpoint))
    write_new(directory/"replay.json",replay)
    snapshot=render_snapshot(directory/"render",cohort,selected,report)
    write_new(directory/"physical.json",snapshot)
    return {"selected":selected,"physical":snapshot,"report":report,"replay":replay}


def proposal_isolation(directory):
    """Verify effective proposal inputs, not just configured arm names."""
    def wires(arm):
        result=[]
        for path in sorted((directory/arm).glob("call-*.intent.json")):
            kwargs=read(path)["kwargs"]
            payload=json.loads(kwargs["messages"][-1]["content"])
            if "target_utterances" in payload:
                result.append(kwargs)
        return result
    baseline=wires("control")
    candidate=wires("proposal_only")
    guidance=ac.proposal_guidance(accessibility=True)
    equal=[]
    for a,b in zip(baseline,candidate):
        normalized=deepcopy(b)
        system=normalized["messages"][0]["content"]
        if system.count(guidance)!=1:
            equal.append(False)
            continue
        normalized["messages"][0]["content"]=system.replace(guidance,"",1)
        equal.append(a==normalized)
    return {"control_count":len(baseline),"proposal_only_count":len(candidate),
            "matched":equal,"isolated":bool(baseline) and len(baseline)==len(candidate)
                and all(equal),"scope":"proposal request equality except candidate instruction"}


def assess_projection(root, plan, matches, realized):
    """Separate blinded semantic review from transport, model reasons and scores."""
    blind=[]
    mapping={}
    pairs={p["label"]:p for p in plan["pairs"]}
    for item in matches:
        pair=pairs[item["label"]]
        payload=json.loads(pair["control"]["messages"][-1]["content"])
        schema=pair["control"]["response_format"]["schema"]
        aliases,_,owners=comparison_ownership(payload,schema)
        for block in payload["ordered_passage"]:
            if "key" not in block:
                continue
            owner=aliases[block["key"]]
            cid=digest({"label":item["label"],"owner":owner})
            order=["machine_translation","proposed_translation"]
            if int(cid[-1],16)%2:
                order.reverse()
            blind.append({"case_id":cid,"kind":"fixed_alternatives","source_context":payload.get("recording_context"),
                          "context_before":payload.get("context_before"),"context_after":payload.get("context_after"),
                          "source":[{"text":r["source_text"],"speaker":r.get("speaker"),
                                     "start":r.get("start"),"end":r.get("end")} for r in block["constituents"]],
                          "A":[r[order[0]] for r in block["constituents"]],
                          "B":[r[order[1]] for r in block["constituents"]]})
            mapping[cid]={"label":item["label"],"owner":owner,"A":order[0],"B":order[1],
                          "arm_results":{arm:x.get("decisions",{}).get(owner) for arm,x in item["arms"].items()}}
    for cohort in plan["cohorts"]:
        label=cohort["label"]
        if label not in realized:
            continue
        arms=realized[label]
        groups=connected_units.groups(cohort["rows"])
        targets=set(cohort["targets"])
        for g in groups:
            ids=[connected_units.uid(cohort["rows"][i]) for i in g]
            if not set(ids)<=targets:
                continue
            cid=digest({"cohort":label,"members":ids})
            order=sorted(arms,key=lambda arm:digest({"case_id":cid,"arm":arm}))
            variants={}
            for i,arm in enumerate(order):
                selected={connected_units.uid(r):r["translated_text"] for r in arms[arm]["selected"]}
                variants[chr(65+i)]=[selected[uid] for uid in ids]
            blind.append({"case_id":cid,"kind":"realized_alternatives",
                          "source":[{"text":cohort["rows"][i]["source_text"],
                              "speaker":cohort["rows"][i].get("speaker_id"),
                              "start":cohort["rows"][i].get("source_start"),
                              "end":cohort["rows"][i].get("source_end")} for i in g],
                          "read_only_context":[{"text":r["source_text"],"speaker":r.get("speaker_id")}
                              for r in cohort["rows"][max(0,g[0]-5):min(len(cohort["rows"]),g[-1]+5)]
                              if connected_units.uid(r) not in ids],"variants":variants})
            mapping[cid]={"cohort":label,"members":ids,"variants":dict(zip(variants,order,strict=True))}
    write_new(root/"blind-assessment.json",{"cases":blind,
        "instructions":"Grade material adequacy, consequential introduced/lost meaning, reasonable ambiguity, and natural condensation from actual source/context before unblinding. No model reason is independent evidence."})
    write_new(root/"private-assessment-map.json",mapping)


def run(args):
    require(args.confirm_live,"Explicit native execution authorization required")
    source(args.root,args.commit)
    plan=stable_read(args.plan,args.plan_sha256)
    from scripts.issue97_preflight import validate_preflight_binding
    validate_preflight_binding(args, plan)
    require(plan["schema"]==SCHEMA and plan["source_commit"]==args.commit
            and plan["limits"]==LIMITS and plan["arms"]==list(ARMS)
            and 2*len(plan["pairs"])<=LIMITS["matched"] and 1<=len(plan["cohorts"])<=2,
            "Frozen plan mismatch")
    require(sha_file(args.registry)==plan["registry_sha256"],"Frozen registry drift")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    root=safe_root(args.output)
    ledger=Ledger()
    matched=[]
    realized={}
    outcome="incomplete"
    try:
        matched=comparator_run(private_dir(root/"matched"),plan,resource,ledger)
        write_new(root/"matched-summary.json",matched)
        for cohort in plan["cohorts"]:
            cdir=private_dir(root/cohort["label"])
            realized[cohort["label"]]={}
            for arm in ARMS:
                # Control/proposal_only use the accepted preintervention
                # comparator. Integrated is a diagnostic candidate, not
                # promotion or a claim that the new comparator qualified.
                realized[cohort["label"]][arm]=realize(private_dir(cdir/arm),cohort,arm,plan,resource,ledger)
            arms=realized[cohort["label"]]
            write_new(cdir/"proposal-isolation.json",proposal_isolation(cdir))
            groups=[[connected_units.uid(cohort["rows"][i]) for i in g]
                    for g in connected_units.groups(cohort["rows"])]
            paired=[allocation_gain(arms["control"]["physical"],arms["integrated"]["physical"],ids)
                    for ids in groups if set(ids)<=set(cohort["targets"])]
            # Joint effects across target groups are also reported, without
            # counting a gain in one owner as proof for another owner.
            # Actual combined deliveries are authoritative. A single-owner
            # counterfactual holds the other selected allocations fixed and
            # localizes effects obscured by simultaneous intended edits.
            from scripts.issue97_preflight import paired_owner_delivery
            isolated=paired_owner_delivery(cdir,cohort,arms)
            write_new(cdir/"physical-pairs.json",{"groups":paired,
                "isolated_owner_diagnostics":isolated,
                "whole_target_set":allocation_gain(arms["control"]["physical"],
                    arms["integrated"]["physical"],cohort["targets"])})
        outcome="executed_pending_independent_assessment"
    finally:
        try:
            assess_projection(root,plan,matched,realized)
        finally:
            write_new(root/"campaign.json",{"status":outcome,"plan_sha256":args.plan_sha256,
                "source_commit":args.commit,"cost":ledger.report(),"native_natural_status":plan["native_natural_status"],
                "acceptance":"not_adjudicated","registry_unchanged":sha_file(args.registry)==plan["registry_sha256"]})
    print(json.dumps({"status":outcome,"cost":ledger.report(),"semantic_acceptance":"pending",
                      "natural_status":plan["native_natural_status"]}))


def main(argv=None):
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare")
    b=sub.add_parser("run")
    c=sub.add_parser("preflight")
    for q in (a,b,c):
        for name in ("root","commit","output"):
            q.add_argument("--"+name,required=True)
    for q in (a,b):
        q.add_argument("--registry",required=True)
    for name in ("slice1-archive","slice2-archive","retained-root","private-cases"):
        c.add_argument("--"+name,required=True)
    a.add_argument("--preflight",required=True)
    a.add_argument("--preflight-sha256",required=True)
    a.add_argument("--natural-spec")
    a.add_argument("--natural-spec-sha256")
    b.add_argument("--preflight",required=True)
    b.add_argument("--preflight-sha256",required=True)
    b.add_argument("--plan",required=True)
    b.add_argument("--plan-sha256",required=True)
    b.add_argument("--confirm-live",action="store_true")
    args=p.parse_args(argv)
    if args.command=="preflight":
        from scripts.issue97_preflight import preflight
        preflight(args)
    else:
        (prepare if args.command=="prepare" else run)(args)


if __name__=="__main__":
    main()
