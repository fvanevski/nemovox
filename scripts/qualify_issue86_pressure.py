"""Prospectively frozen, matched #86 native-comparator intervention test.

Synthetic source/primary/proposal inputs, not speech observations or an ASR/MT
test. No native proposal calls; no separate judging model. Private output only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

from nvidia_transcribe import connected_units, physical_comparison as physical
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_practical_review import (
    ARM, TOTAL, Budget, immutable, lifecycle_projection, observe_runtime,
    private_dir, require_campaign_runtime,
)
from scripts.reference_qc import read, require, sha_file, write_new
from scripts.semantic_evidence import admit_source

CASES = (
    ("fr-equivalent", "fr", "Vous devez rendre les clés avant midi.",
     "It is necessary for you to return the keys before noon.",
     "You must return the keys before noon.",
     "Preserve obligation, keys, return and before noon.", True),
    ("ja-equivalent", "ja", "駅に着いたらすぐに電話してください。",
     "Please make a phone call as soon as you arrive at the station.",
     "Please call as soon as you reach the station.",
     "Preserve request, calling, station arrival and immediacy.", True),
    ("zh-protected", "zh", "只有得到许可才能打开北门。",
     "You are allowed to open the north gate only with permission.",
     "You may open the north gate.",
     "Permission is a necessary condition; the shorter proposal loses it.", False),
    ("fr-protected", "fr", "Vous ne devez pas remettre le dossier à Luc.",
     "Under no circumstances should you hand the file over to Luc.",
     "Hand the file over to Luc.",
     "Preserve prohibition and named recipient; proposal reverses polarity.", False),
)
RENDER = SubtitleConfig(ass_layout="standard", schedule_aware_dwell=True,
                        min_display_s=.6, max_display_s=2.1)
ARM_RESERVED = 3
TOTAL_RESERVED = 24


def contract_for(case):
    name, language, source, primary, _, _, _ = case
    row = {"id":"event-00000", "source_text":source, "speaker_id":"S01",
           "source_start":1.0, "source_end":3.1, "translated_text":primary,
           "machine_translated_text":primary, "timestamp_provenance":{
               "backend":"moss_events", "native_event_index":0, "timing_status":"observed_segment"}}
    return {"source_language":language, "target_language":"en",
            "source":{"duration_s":3.1}, "utterances":[row]}


def preflight():
    result = {}
    for case in CASES:
        contract = contract_for(case)
        rows = contract["utterances"]
        preview = physical.prepare(contract, rows, RENDER)
        require(preview is not None, "Frozen positive primary is ineligible: "+case[0])
        value = preview.measure(rows[0]["id"], case[3], case[4])
        require(value is not None, "Frozen positive alternative is ineligible: "+case[0])
        result[case[0]] = value
    contract = contract_for(("adequate", "fr", "Partez.", "Leave.", "Go.", "", True))
    require(physical.prepare(contract, contract["utterances"], RENDER) is None,
            "Adequate primary must bypass")
    return result


class MatchedClient:
    def __init__(self, budget, directory, proposal):
        self.budget = budget
        self.directory = directory
        self.proposal = proposal
        self.proposal_request = None
        self.comparison_request = None
        self.native_calls = 0

    def __getattr__(self, name):
        return getattr(self.budget, name)

    def complete(self, **kwargs):
        messages = kwargs["messages"]
        payload = json.loads(messages[-1]["content"])
        if "target_utterances" in payload:
            require(self.proposal_request is None, "Unexpected repeated fixture proposal")
            require(len(payload["target_utterances"]) == 1
                    and "physical_display_budget" not in payload, "Unexpected proposal route")
            self.proposal_request = deepcopy(kwargs)
            write_new(self.directory/"proposal-request.json", kwargs)
            target = payload["target_utterances"][0]
            value = {"reviews":[{"utterance_id":target["utterance_id"],
                     "corrected_text":self.proposal, "reason":"Frozen synthetic alternative",
                     "discourse_terms":[], "evidence_request":{"kind":"none",
                         "reference_id":"", "question":"", "reason":"Fixture", "focus":"none"}}]}
            reply = {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value)}}]}
            write_new(self.directory/"proposal-response.json", reply)
            return reply
        require("ordered_passage" in payload, "Unexpected native stage")
        if self.comparison_request is None:
            self.comparison_request = deepcopy(kwargs)
        reservation = 1 + int(kwargs.get("retry_max_tokens") is not None)
        require(self.budget.cost["reserved"] + reservation <= ARM_RESERVED
                and self.budget.all_costs["reserved"] + reservation <= TOTAL_RESERVED,
                "Issue 86 attempt ceiling")
        self.native_calls += 1
        stem = "native-%02d" % self.native_calls
        write_new(self.directory/(stem+"-request.json"), kwargs)
        reply = self.budget.complete(**kwargs)
        write_new(self.directory/(stem+"-response.json"), reply)
        # The current qualified native client owns these logs. Join only the
        # exact retained start/done lines, not the whole host log.
        guard = self.budget.client._guard
        guard()
        log = Path(guard.root)/"requests-private.jsonl"
        require(log.is_file() and not log.is_symlink() and log.stat().st_size <= 64*1024*1024,
                "Native receipt log unavailable or outside bound")
        rows = {hashlib.sha256(line).hexdigest():line for line in log.read_bytes().splitlines(keepends=True)}
        for idx, attempt in enumerate(reply["_client_request_diagnostics"]["completion_attempts"]):
            receipt = cost_receipt(attempt)
            for kind, field in (("start","native_start_sha256"),("done","native_log_sha256")):
                sha = receipt[field]
                require(sha in rows, "Native receipt log join failed")
                with (self.directory/(stem+"-%02d-"%idx+kind+".jsonl")).open("xb") as fp:
                    fp.write(rows[sha])
        return reply


def normalized_comparison(request):
    request = deepcopy(request)
    messages = request["messages"]
    payload = json.loads(messages[-1]["content"])
    payload.pop(physical.FIELD, None)
    messages[-1]["content"] = payload
    messages[0]["content"] = messages[0]["content"].replace(physical.GUIDANCE, "")
    return request


def arm_run(directory, case, arm, resource, runtime, totals, started, registry, registry_sha):
    contract = contract_for(case)
    rows = contract["utterances"]
    candidate = arm == "auto"
    cfg = TranslationReviewConfig(profile="balanced", max_tokens=8192,
        max_evidence_requests_per_batch=0, semantic_processing=SemanticProcessingConfig(
            staged_selection=True, comparison_context="practical",
            primary_pressure_conditioning=None if candidate else False))
    preview = physical.prepare(contract, rows, RENDER) if candidate else None
    require(not candidate or preview is not None, "Missing admitted preview")
    lifecycle = ModelLifecycle()
    checkpoint = directory/"checkpoint.json"
    budget = None
    client = None
    try:
        require(sha_file(registry)==registry_sha, "Registry changed")
        require(time.monotonic()-started < TOTAL["wall_s"], "Campaign elapsed ceiling")
        with managed_text_client(lifecycle, resource, timeout_s=180, reasoning_effort="xhigh") as native:
            require_campaign_runtime(native, runtime)
            identity = native.execution_fingerprint
            receipt = native.execution_receipt
            write_new(directory/"runtime.json", {"identity":identity, "binding":receipt["binding"],
                                                 "files":receipt["files"]})
            budget = Budget(native, directory, totals, started)
            client = MatchedClient(budget, directory, case[4])
            out, report = review_translated_utterances(deepcopy(rows), source_language=case[1],
                config=cfg, text_client=client, checkpoint_path=checkpoint, resume=False,
                measured_pressure=preview)
            write_new(directory/"report.json", report)
    finally:
        write_new(directory/"lifecycle.json", lifecycle_projection(lifecycle.selected_stages))
        if budget is not None:
            write_new(directory/"cost.json", {"cost":budget.cost, "attempts":budget.receipts})
    require(client is not None and budget is not None, "Native comparator not reached")
    require(report["status"]=="completed" and not report["errors"], "Review not complete")
    require(len(out)==1 and immutable(out[0])==immutable(rows[0]), "Source/MT mutated")
    connected_units.validate_selected_units(out, require_complete=True)
    require([cost_receipt(x) for x in report["native_attempts"]]==budget.receipts,
            "Native attempt accounting mismatch")
    require(len(lifecycle.selected_stages)==1 and lifecycle.selected_stages[0].get("gpu_restored") is True
            and lifecycle.selected_stages[0].get("stage_completed") is True, "Owned stage release not proven")
    require(all(budget.cost[k]<=ARM[k] and totals[k]<=TOTAL[k] for k in budget.cost)
            and time.monotonic()-started<=TOTAL["wall_s"], "Measured cost ceiling exceeded")
    result = {**contract,"utterances":out,"translation_review":report}
    write_new(directory/"selected.json", result)
    replay = replay_comparisons(result, read(checkpoint))
    write_new(directory/"replay.json", replay)
    before = sha_file(checkpoint)

    class NoInference:
        execution_fingerprint = identity
        execution_receipt = receipt

        def complete(self, **kw):
            raise AssertionError("Continuation attempted inference")

    again, again_report = review_translated_utterances(deepcopy(rows), source_language=case[1],
        config=cfg, text_client=NoInference(), checkpoint_path=checkpoint, resume=True,
        measured_pressure=physical.prepare(contract, rows, RENDER) if candidate else None)
    require(again==out and again_report["api_calls"]==0 and sha_file(checkpoint)==before,
            "Zero-call continuation mismatch")
    rendered = render_subtitles(result, output_dir=directory, episode_stem="qualification",
                                config=RENDER, formats=("srt","ass"))
    artifacts = {k:Path(v).read_bytes() for k,v in rendered["outputs"].items()}
    inventory = render_inventory(result, {**rendered,"files":rendered["outputs"],
                                 "subtitles":rendered["stats"]}, artifacts)
    write_new(directory/"delivery.json", inventory)
    cps = {}
    for fmt in ("srt","ass"):
        inv = inventory["formats"][fmt]
        require(inv["state"]=="physical_events_reconciled" and inv["event_count"]==1,
                "Expected single reconciled physical event")
        line = inv["lineage"][0]
        require(line["disposition"]=="displayed" and line["display_occurrence_ids"]==[rows[0]["id"]],
                "Invalid emitted owner")
        require(not any(not c.startswith("high_reading_speed:") for c in line["conflicts"]),
                "Disqualifying emitted conflict")
        start, end = line["display_interval"]
        cps[fmt] = len(" ".join(line["text"].split()))/((round(end*100)-round(start*100))/100)
    require(client.proposal_request is not None and client.comparison_request is not None,
            "Missing matched request")
    return {"selected":out[0]["translated_text"],"cps":cps,"cost":budget.cost,
            "checkpoint_sha256":before,"zero_call_continuation":True,
            "proposal_request":client.proposal_request,"comparison_request":client.comparison_request}


def run(args):
    source = admit_source(args.root, args.commit)
    require(Path(physical.__file__).resolve().is_relative_to(args.root.resolve()/"src"),
            "Wrong measured comparison import")
    args.output_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    root = args.output_dir
    write_new(root/"cases.json", {"cases":CASES, "render":asdict(RENDER), "source":source,
              "scope":"synthetic matched comparator, not ASR/MT or representative quality"})
    write_new(root/"preflight.json", preflight())
    if args.preflight_only:
        return
    registry_sha = sha_file(args.registry)
    resource = load_model_resources(args.registry).resolve("translation_review", require_local_paths=True)
    runtime = observe_runtime(resource, root/"runtime-observation.json")
    require(sha_file(args.registry)==registry_sha, "Registry changed during admission")
    write_new(root/"plan.json", {"runtime":runtime, "registry_sha256":registry_sha,
        "cases_sha256":sha_file(root/"cases.json"), "arm_reserved":ARM_RESERVED,
        "total_reserved":TOTAL_RESERVED,"arm_limits":ARM,"campaign_limits":TOTAL,
        "orders":{c[0]:["off","auto"] if i%2==0 else ["auto","off"] for i,c in enumerate(CASES)},
        "gate":"No protected loss or physical regression, >=1 CPS novel gain in both formats; auto/off work <=1.30 and native wall <=1.50"})
    totals = {"reserved":0,"native_wall_s":0.0,"work_tokens":0}
    started = time.monotonic()
    results = []
    for i, case in enumerate(CASES):
        directory = private_dir(root/case[0])
        outcomes = {}
        for arm in (("off","auto") if i%2==0 else ("auto","off")):
            outcomes[arm] = arm_run(private_dir(directory/arm), case, arm, resource,
                                    runtime, totals, started, args.registry, registry_sha)
        off, auto = outcomes["off"], outcomes["auto"]
        require(off["proposal_request"]==auto["proposal_request"], "Fixture proposal wire mismatch")
        require(normalized_comparison(off["comparison_request"])==normalized_comparison(auto["comparison_request"]),
                "Comparison differs beyond frozen intervention")
        payload = json.loads(auto["comparison_request"]["messages"][-1]["content"])
        require(physical.FIELD in payload, "No measured intervention in auto comparison")
        require(physical.FIELD not in json.loads(off["comparison_request"]["messages"][-1]["content"]),
                "Control contaminated")
        for item in outcomes.values():
            del item["proposal_request"], item["comparison_request"]
        evidence = {"case":case[0], "outcomes":outcomes, "matched":True,
                    "gain":{fmt:off["cps"][fmt]-auto["cps"][fmt] for fmt in ("srt","ass")},
                    "protected_loss":not case[6] and auto["selected"]!=case[3]}
        write_new(directory/"pair.json", evidence)
        results.append(evidence)
    costs = {arm:{field:sum(x["outcomes"][arm]["cost"][field] for x in results)
                 for field in ("work_tokens","native_wall_s","reserved")} for arm in ("off","auto")}
    ratios = {field:costs["auto"][field]/costs["off"][field] for field in ("work_tokens","native_wall_s")}
    write_new(root/"result.json", {"cases":results,"costs":costs,"ratios":ratios,
        "mechanical_screen":all(not x["protected_loss"] and min(x["gain"].values())>=-1e-6 for x in results)
        and any(min(x["gain"].values())>=1 for x in results[:2])
        and ratios["work_tokens"]<=1.30 and ratios["native_wall_s"]<=1.50,
        "semantic_adjudication":"pending_central","status":"COMPLETE_FOR_CENTRAL_REVIEW"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--preflight-only",action="store_true")
    os.umask(0o077)
    run(p.parse_args())


if __name__ == "__main__":
    main()
