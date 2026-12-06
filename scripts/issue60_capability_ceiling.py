#!/usr/bin/env python3
"""Issue 60 capability-ceiling probe, not production qualification.

Exact v24 proposal requests and frozen comparison pairs; factorial reasoning
envelopes and optional authenticated adjacent native-source context. Candidate
banks are reused verbatim across comparator profiles. Optional separately acquired adjacent native source only; no supplementary
evidence execution, grading by the evaluated model, or cache admission.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from unittest.mock import patch

from scripts import issue60_phase0_calibration as p
from scripts import issue60_policy_screen as s
from nvidia_transcribe import review_execution, specialist_runtime
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.recording_context import digest, supported_terms
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.selected_models import QWEN4

COMMON_CAP = 147456
HIGH_BUDGET = 131072
ESC_CAP = 212992
ESC_BUDGET = 196608
SEED = 601027
LANGUAGES = ("fr", "ja", "zh")
REPEAT_WITNESSES = {"proposal": "occ-2bf5e8e0283b", "frozen": "occ-425093d00b0d"}
COLS = ["id", "speaker", "start", "end", "source", "provisional_english"]


def profile(stage, level, escalated=False, *, high_budget=HIGH_BUDGET):
    p.check(stage in ("proposal", "frozen", "integrated") and level in ("L", "H"), "profile")
    p.check(high_budget in (65536,HIGH_BUDGET),"admitted_high_budget")
    cap=high_budget+16384
    if level == "L":
        p.check(not escalated, "low_not_escalated")
        return ("low", 2048 if stage == "proposal" else 1024), cap
    return (("xhigh", ESC_BUDGET), ESC_CAP) if escalated else (("xhigh", high_budget), cap)


def payload(case):
    return json.loads(case["messages"][-1]["content"])


def adjacent_manifest(path):
    """Local operator-private manifest of retained or bounded adjacent source contracts.

    Parent/clip lineage is independently verified by the host before freeze.
    This validates content digests and geometry, not acoustic truth or lineage
    merely from supplied digest strings. The runner never searches for or creates media.
    """
    if path is None:
        return {}, None
    manifest = p.read(path)
    p.check(manifest["schema"] == "issue60-adjacent-context/v1", "adjacent_manifest_schema")
    result = {}
    from nvidia_transcribe.moss_recording import validate_moss_contract
    seen_languages=set()
    for item in manifest["recordings"]:
        lang = item["language"]
        p.check(lang in LANGUAGES and lang not in seen_languages, "unique_adjacent_language")
        seen_languages.add(lang)
        evidence = Path(item["binding_evidence"])
        p.check(evidence.is_file() and not evidence.is_symlink() and
                p.sha_file(evidence) == item["binding_evidence_sha256"], "parent_clip_binding_evidence")
        p.check(item["parent_clip_binding"] == "verified_host_retained_lineage", "parent_clip_binding")
        start, end = item["clip_start_s"], item["clip_end_s"]
        p.check(all(type(x) in (int, float) and math.isfinite(x) for x in (start, end))
                and 0 <= start < end, "adjacent_clip_geometry")
        before, after, identities = [], [], []
        skipped_untimed=0
        sources=item["sources"]
        p.check(isinstance(sources,list) and 1<=len(sources)<=2,"bounded_adjacent_sources")
        used=set()
        for k,segment in enumerate(sources):
            source = Path(segment["source_contract"])
            p.check(source.is_file() and not source.is_symlink() and
                    p.sha_file(source) == segment["source_contract_sha256"], "adjacent_source_digest")
            doc = p.read(source)
            media=segment.get("media_path")
            validate_moss_contract(doc,media_path=media,source_language=lang)
            p.check(doc["source_language"] == lang,"adjacent_language")
            offset=segment["parent_offset_s"]
            p.check(type(offset) in (int,float) and math.isfinite(offset) and offset>=0,
                    "adjacent_parent_offset")
            identities.append({"source_sha256":segment["source_contract_sha256"],
                "media_sha256":doc["source"]["content_sha256"],"parent_offset_s":offset})
            for i, row in enumerate(doc["utterances"]):
                a, b = row["source_start"], row["source_end"]
                if a is None and b is None:
                    skipped_untimed+=1
                    continue
                a,b=a+offset,b+offset
                if start-120 <= a and b <= start:
                    dst = before
                elif end <= a and b <= end+120:
                    dst = after
                else:
                    continue
                text = row["source_text"]
                p.check(isinstance(text, str) and text.strip(), "adjacent_native_source")
                identity=(a,b,text)
                p.check(identity not in used,"duplicate_adjacent_source")
                used.add(identity)
                dst.append([f"adjacent-{lang}-{k}-{i}", None, a-start, b-start, text, None])
        before.sort(key=lambda row: (row[2], row[3], row[0]))
        after.sort(key=lambda row: (row[2], row[3], row[0]))
        if before or after:
            result[lang] = {"before":before, "after":after, "clip_duration_s":end-start,
                            "sources":identities,"untimed_excluded":skipped_untimed,
                            "binding_sha256":item["binding_evidence_sha256"]}
    return result, p.sha_file(path)


def expand(case, adjacent):
    result = deepcopy(case)
    if case["language"] not in adjacent or case["kind"] == "authored":
        return result, False
    ext = adjacent[case["language"]]
    data = payload(result)
    rc = data["recording_context"]
    p.check(rc["columns"] == COLS and rc["coverage"] == "complete"
            and len(rc["dialogue"]) == rc["included_occurrences"] == rc["total_occurrences"],
            "complete_original_clip_context")
    original = rc["dialogue"]
    p.check(all(0 <= row[2] <= row[3] <= ext["clip_duration_s"]+.05 for row in original),
            "adjacent_clip_duration")
    ids = [row[0] for row in ext["before"]+original+ext["after"]]
    p.check(len(ids) == len(set(ids)), "adjacent_id_collision")
    rc["dialogue"] = ext["before"]+original+ext["after"]
    rc["included_occurrences"] = len(rc["dialogue"])
    rc["total_occurrences"] = len(rc["dialogue"])
    # Complete relative to the declared retained expanded projection; not
    # a claim that the parent recording has been exhaustively transcribed.
    rc["coverage"] = "complete"
    rc["adjacent_context"] = {"scope":"retained source only, within 120 s of clip boundaries",
                             "original_occurrences":len(original),
                             "before_occurrences":len(ext["before"]), "after_occurrences":len(ext["after"]),
                             "speaker_mapping":"unknown", "english":"not supplied"}
    result["messages"][-1]["content"] = json.dumps(data, ensure_ascii=False, separators=(",",":"))
    p.check(result["messages"][0] == case["messages"][0] and result["schema"] == case["schema"],
            "context_only_treatment")
    return result, True


def freeze(args, v24):
    comparison = p.freeze(args, v24)
    proposals = s.proposal_cases(args, v24)
    adjacent, adjacent_sha = adjacent_manifest(args.adjacent_manifest)
    # All retained natural comparator requests have the identical v24
    # system prompt including keyed wire response contract.
    systems = {case["messages"][0]["content"] for case in comparison["cases"]
               if case["kind"] == "historical"}
    p.check(len(systems) == 1, "v24_common_comparator_prompt")
    full = {lang: {} for lang in LANGUAGES}
    for case in proposals:
        retained=payload(case)["target_utterances"]
        targets=[]
        for u,t in zip(case["units"],retained,strict=True):
            p.check(u["owner"] == t["utterance_id"] and u["owner"] not in full[case["language"]]
                    and t["source_text"]==u["row"]["source_text"],"all_source_entries")
            # v24 strips only machine_translation in source-only proposal
            # rows. Restore it from authenticated immutable primary MT,
            # not any post-review source/evidence metadata in final rows.
            target={**t,"machine_translation":u["row"]["machine_translated_text"]}
            full[case["language"]][u["owner"]]=target
            targets.append(target)
        case["targets"]=targets
    changed = {}
    for stage, cases in (("proposal", proposals),("frozen",comparison["cases"])):
        for case in cases:
            c1, exercised = expand(case, adjacent)
            changed[f"{stage}:{case['id']}"] = {
                "C0":digest(case["messages"]), "C1":digest(c1["messages"]), "C1_exercised":exercised}
    return {"schema":"issue60-capability-ceiling/v1","head":args.expected_head,
            "comparison":comparison,"proposals":proposals,"source_entries":full,
            "comparator_system":next(iter(systems)),"adjacent":adjacent,
            "adjacent_manifest_sha256":adjacent_sha,"changes":changed,"seed":SEED,
            "common_cap":args.high_budget+16384,"high_budget":args.high_budget,"escalation_cap":ESC_CAP,
            "escalation_budget":ESC_BUDGET}


def restore_primary(rows, all_source_entries):
    restored=[]
    for row in rows:
        entry=all_source_entries[row["utterance_id"]]
        p.check(row["source_text"]==entry["source_text"],"neighbor_source_binding")
        restored.append({**row,"machine_translation":entry["machine_translation"]})
    return restored


def make_integrated(case, result, system, all_source_entries, v24):
    """Build v24 comparison using admitted initial proposal bank.

    Historical stage snapshots stay frozen; no new observations or nominated
    facts admitted. The actual v24 keyed serializer supplies owner schema.
    Only changed texts receive verdicts, all target rows remain in passage.
    This is a singleton diagnostic; not ordinary ledger evolution or delivery.
    """
    p.check(result["valid"],"admitted_bank_required")
    bank = {x["id"]:x for x in result["decisions"]}
    p.check(len(bank)==len(case["units"])==len(result["decisions"]), "bank_coverage")
    data = payload(case)
    targets = case["targets"]
    entries = {}
    units = []
    for u in case["units"]:
        candidate = deepcopy(bank[u["id"]]["entry"])
        p.check(candidate["utterance_id"] == u["owner"] and
                p.sha_text(candidate["corrected_text"].strip()) == bank[u["id"]]["proposal_sha256"],
                "bank_identity")
        entries[u["owner"]] = candidate
        units.append({**u,"proposal":candidate["corrected_text"]})
    changed = [u["owner"] for u in units if entries[u["owner"]]["changed"]]
    if not changed:
        return None, units
    # Authentic v24 proposal payload fields; no response reasons used as
    # evidence, no invented supplementary receipt or caption citation.
    comp = {k:deepcopy(data[k]) for k in (
        "recording_context","advisory_discourse_terms","advisory_scene_observations",
        "caption_context","context_before","context_after","operator_translation_examples",
        "glossary_characters","glossary_terms","series_notes")}
    comp["context_before"]=restore_primary(comp["context_before"],all_source_entries)
    comp["context_after"]=restore_primary(comp["context_after"],all_source_entries)
    comp.update(source_language=case["language"],
        comparisons=[{"utterance_id":uid,
                      "source_and_original":next(t for t in targets if t["utterance_id"]==uid),
                      "proposed_translation":entries[uid]["corrected_text"]} for uid in changed],
        passage_checks=[],
        complete_target_passage=[{**t,"proposed_translation":entries[t["utterance_id"]]["corrected_text"]}
                                 for t in targets],
        candidate_discourse_terms=[{"id":uid,"terms":[
            {**{k:v for k,v in term.items() if k not in ("accepted_target_id","status")},
             "status":"candidate_interpretation_not_selected"}
            for term in supported_terms(item,all_source_entries[uid],all_source_entries)]}
            for uid,item in entries.items() if item.get("discourse_terms")],
        supplementary_observations=[],caption_interpretations=[],
        caption_alternatives=v24._comparison_caption_alternatives(targets,entries,
                                                                  [[i] for i in range(len(targets))],0))
    p.check(not v24._passage_checks(targets,entries),"unexpected_connected_geometry")
    messages, aliases, schema = review_execution.comparison_messages(
        [{"role":"system","content":""},
         {"role":"user","content":json.dumps(comp,ensure_ascii=False,separators=(",",":"))}],changed)
    messages[0]["content"] = system
    actual, ordered, members = review_execution.comparison_ownership(payload({"messages":messages}),schema)
    p.check(actual==aliases and set(aliases.values())==set(changed)
            and all(len(m)==1 for m in members.values()),"new_bank_ownership")
    p.check(ordered==comp["complete_target_passage"],"exact_new_bank_allocation")
    return {"id":case["id"],"kind":"integrated","language":case["language"],
            "messages":messages,"schema":schema,"aliases":aliases,"units":units}, units


def selection(case,response,v24,glossary):
    decisions = review_execution.keyed_decisions(response,case["aliases"])
    rows = []
    for u in case["units"]:
        primary = u["row"]["machine_translated_text"]
        proposal = u["proposal"]
        if u["owner"] not in decisions:
            p.check(primary.strip()==proposal.strip(),"missing_changed_owner")
            choice, selected, text, status = "unchanged","original",primary,"unchanged"
        else:
            choice = decisions[u["owner"]]["choice"]
            text,status = p.guard_singleton(v24,u["row"],proposal,choice,case["language"],glossary)
            selected = "proposal" if status == "corrected" else "original"
        rows.append({"id":u["id"],"primary_sha256":p.sha_text(primary),
                     "proposal_sha256":p.sha_text(proposal.strip()),
                     "raw_choice":choice,"selected":selected,"guard_status":status,
                     "raw_sha256":p.sha_text(proposal.strip() if choice=="proposal" else primary),
                     "selected_sha256":p.sha_text(text)})
    return rows


def needs_escalation(result):
    # Escalate only documented capacity termination, never a semantic choice
    # or arbitrary invalid response. Unknown telemetry remains inconclusive.
    native = result.get("native",{})
    return native.get("status")=="VERIFIED" and (
        native.get("forced_close") is True or native.get("native_finish") in
        ("output_limit","max_tokens","length"))


def capacity_bound(case, controls, cap, overhead):
    # Conservative transport byte bound, only admitted after the host
    # authenticates the actual tokenizer/template and overhead. Includes
    # full user/system/schema strings, not just the context projection.
    body=p.wire_body(case,"capability",controls=controls,cap=cap)
    return len(json.dumps(body,ensure_ascii=False,separators=(",",":")).encode("utf-8"))+overhead


class Campaign:
    def __init__(self,args,out,v24,glossary):
        self.args,self.out,self.v24,self.glossary=args,out,v24,glossary
        self.registry=load_model_resources(args.resources)
        self.resource=self.registry.resolve("specialist_review",require_local_paths=True)
        p.check(self.resource.adapter=="ninfer_qwen4","selected_qwen4")
        self.lifecycle=ModelLifecycle(config_path=args.lifecycle)
        self.client=None
        self.stack=None
        self.native_roots=[]
        self.runtime=None
        self.started=None
        self.session=-1
        self.count=0
        self.startup=None
        self.receipts=[]
        self._cleanup=specialist_runtime._cleanup
        self._scratch=specialist_runtime.scratch

    def close(self):
        if self.stack is not None:
            stack,self.stack=self.stack,None
            self.client=None
            stack.close()

    def open(self):
        self.close()
        self.session+=1
        self.native_roots=[]
        self.startup=None
        folder=self.out/f"session-{self.session:02d}"
        folder.mkdir(mode=0o700)
        def scratch(kind):
            root=self._scratch(kind)
            if kind=="q4":
                self.native_roots.append(root)
            return root
        def cleanup(unit,sampler,root,*,port=None):
            receipt=self._cleanup(unit,sampler,root,port=port)
            if port==8001:
                for name in ("worker-private.log","requests-private.jsonl"):
                    src=root/name
                    if src.is_file() and not src.is_symlink():
                        with src.open("rb") as a,(folder/name).open("xb") as b:
                            shutil.copyfileobj(a,b)
            return receipt
        self.stack=ExitStack()
        try:
            self.stack.enter_context(patch.object(specialist_runtime,"_cleanup",cleanup))
            self.stack.enter_context(patch.object(specialist_runtime,"scratch",scratch))
            self.client=self.stack.enter_context(managed_text_client(
                self.lifecycle,self.resource,timeout_s=self.args.timeout_s,wire_protocol="ninfer_messages"))
            runtime=self.client.execution_receipt
            p.check(runtime is not None and runtime["requested_speculative"]=={
                "backend":"dflash2","draft_tokens":7,"proposal_head":"full","length_policy":"adaptive"},
                "capability_dflash2_configuration")
            if self.runtime is None:
                self.runtime=runtime
            p.check(runtime==self.runtime,"matched_runtime_continuity")
            p.write(folder/"runtime-identity.json",runtime)
            self.started=time.monotonic()
        except BaseException:
            self.close()
            raise

    def call(self,stage,case,context,level,bank=None,repeat=False,escalated=False,*,projector=None):
        controls,cap=profile(stage,level,escalated,high_budget=self.args.high_budget)
        bound=capacity_bound(case,controls,cap,self.args.input_overhead_bound)
        # Rotate only between known-complete attempts, retaining the same
        # observed installation. Leave enough owned unit lifetime for a
        # long request; not a latency or semantic acceptance criterion.
        admitted=bound+cap<=self.args.context_limit
        if admitted and (self.client is None or time.monotonic()-self.started + self.args.timeout_s+600 >= QWEN4["runtime_max_s"]):
            self.open()
        tag=f"{stage}-{context}-{level}"
        folder=self.out/f"call-{self.count:03d}"
        self.count+=1
        intent={"stage":stage,"context":context,"level":level,"bank":bank,"repeat":repeat,
                "escalated":escalated,"request":case["id"],"session":self.session,
                "call_dir":folder.name,"controls":controls,"cap":cap,
                "input_token_upper_bound":bound,"capacity_admitted":admitted}
        p.write(self.out/f"{folder.name}-intent.json",intent)
        if not admitted:
            folder.mkdir(mode=0o700)
            result={"request":case["id"],"cell":tag,"valid":False,
                    "capacity_blocked":True,"elapsed_s":0.,"production_admission":False}
            p.write(folder/"result-private.json",result)
            row={**intent,"result":result}
            self.receipts.append(row)
            p.write(folder/"capability-index.json",intent)
            return row
        projector=projector or {"proposal":s.proposal_projection,"frozen":p.projection,"integrated":selection}[stage]
        result=p.run_one(self.client,case,tag,folder,self.v24,self.glossary,
                         self.args.context_limit,self.native_roots,controls=controls,
                         projector=projector,cap=cap)
        p.check(len(self.native_roots)==1,"unique_owned_native_root")
        if self.startup is None:
            self.startup=s.effective_dflash(self.native_roots[0]/"requests-private.jsonl",self.args.context_limit)
            p.write(self.out/f"session-{self.session:02d}"/"effective-runtime.json",self.startup)
        native=result.get("native",{})
        if native.get("status")=="VERIFIED":
            p.check((native.get("speculative") or {}).get("backend")=="dflash2","actual_dflash2")
            p.check(native["prompt_tokens"]<=bound,"admitted_prompt_bound")
        row={**intent,"result":result}
        self.receipts.append(row)
        p.write(folder/"capability-index.json",intent)
        # No further calls after an unknown transport outcome. Owned
        # cleanup remains authoritative, not merely a healthy listener.
        p.check(not result.get("transport_uncertain"),"unknown_inflight_request")
        return row

    def run_profile(self,stage,case,context,level,bank=None,repeat=False):
        initial=self.call(stage,case,context,level,bank,repeat)
        if level=="H" and needs_escalation(initial["result"]):
            # Always preserve the first attempt, regardless of semantic
            # quality. The higher headroom attempt is prospectively selected
            # for capability analysis; its failure is not rescued by cherry picking.
            return self.call(stage,case,context,level,bank,repeat,escalated=True)
        return initial


def assessment(out,frozen,banks,integrated,frozen_results,repeats):
    """Blind alternatives; compare C0 and C1 under a shared evidence view.

    Original C0 judgments remain sealed. When C1 is exercised, every C0
    and C1 generated option also appears under the same expanded source
    view. Frozen comparison pairs use their own evidence (including
    previously observed supplementary evidence) rather than silently
    merging their context with the initial proposal snapshot.
    """
    options={}
    mapping=[]
    original_cases={case["id"]:case for case in frozen["proposals"]}

    def clean_source_row(row):
        return {k:v for k,v in row.items() if k in (
            "utterance_id","speaker","start","end","source_text","source_quality_status",
            "source_caption_evidence","source_semantic_resolution","accepted_source_context",
            "unresolved_source_evidence","native_dialogue")}

    def admit(case,evidence_context,execution_context,track,unit,text,identity,role):
        uid=unit["id"] if "id" in unit else unit["label"]["id"]
        key=(track,evidence_context,uid)
        source=unit["row"]
        data=payload(case)
        if key not in options:
            rc=deepcopy(data["recording_context"])
            if "provisional_english" in rc["columns"]:
                col=rc["columns"].index("provisional_english")
                for row in rc["dialogue"]:
                    row[col]=None
            if track=="generated":
                target=next(t for t in data["target_utterances"] if t["utterance_id"]==unit["owner"])
            else:
                _,rows,_=review_execution.comparison_ownership(data,case["schema"])
                target=next(t for t in rows if t["utterance_id"]==unit["owner"])
            context={"recording_context":rc,
                "context_before":[clean_source_row(t) for t in data.get("context_before",[])],
                "context_after":[clean_source_row(t) for t in data.get("context_after",[])],
                "advisory_scene_observations":data.get("advisory_scene_observations",[]),
                "caption_context":data.get("caption_context")}
            if track=="frozen":
                # Observed facts remain fallible evidence. Never substitute
                # the previous comparator's judgment or proposal citations.
                context["supplementary_observations"]=[
                    {k:v for k,v in obs.items() if k not in
                     ("reason","question","provider","model_receipt","reasoning")}
                    for obs in data.get("supplementary_observations",[])]
                context["available_caption_literals"]=[
                    {"id":item["id"],"alternatives":[
                        {k:v for k,v in cap.items() if k!="cited_by_proposal"}
                        for cap in item["alternatives"]]}
                    for item in data.get("caption_alternatives",[])]
            options[key]={"track":track,"id":uid,"evidence_context":evidence_context,
                          "language":case["language"],"source":source["source_text"],
                          "primary":source["machine_translated_text"],
                          "target_evidence":clean_source_row(target),"context":context,"_options":{}}
        view=options[key]
        view["_options"].setdefault(text,[]).append(
            {"identity":identity,"role":role,"execution_context":execution_context})

    def generated(case,context,row,repeat=False):
        original=original_cases[case["id"]]
        expanded,exercised=expand(original,frozen["adjacent"])
        views=[("C0",original)]
        if exercised:
            views.append(("C1",expanded))
        by_id={x["id"]:x for x in row["result"].get("decisions",[])}
        role="proposal_repeat" if repeat else "proposal"
        for evidence_context,evidence_case in views:
            for unit in case["units"]:
                uid=unit["id"]
                admit(evidence_case,evidence_context,context,"generated",unit,
                      unit["row"]["machine_translated_text"],row["call_dir"],"primary")
                if uid in by_id:
                    admit(evidence_case,evidence_context,context,"generated",unit,
                          by_id[uid]["entry"]["corrected_text"].strip(),row["call_dir"],role)
                else:
                    mapping.append({"track":"generated","evidence_context":evidence_context,
                                    "execution_context":context,"id":uid,"identity":row["call_dir"],
                                    "role":role,"status":"missing_or_invalid"})

    for case,context,level,row in banks:
        generated(case,context,row)
    for case,context,row in repeats:
        if row["stage"]=="proposal":
            generated(case,context,row,True)
    # Historical C0 pair labels already sealed. Reassess the same frozen
    # alternatives on richer evidence if C1 is available, independently
    # of selection and with their actual retained supplemental context.
    for case,context,row in frozen_results:
        if context!="C1":
            continue
        for unit in case["units"]:
            admit(case,"C1","C1","frozen",unit,unit["row"]["machine_translated_text"],
                  row["call_dir"],"frozen_primary")
            admit(case,"C1","C1","frozen",unit,unit["proposal"].strip(),
                  row["call_dir"],"frozen_proposal")
    rng=random.Random(SEED+1)
    views=[]
    for key,view in sorted(options.items()):
        entries=list(view.pop("_options").items())
        rng.shuffle(entries)
        view["alternatives"]=[]
        for i,(text,links) in enumerate(entries):
            option=f"O{i+1:02d}"
            view["alternatives"].append({"option":option,"english":text})
            mapping.extend({"track":key[0],"evidence_context":key[1],"id":key[2],"option":option,
                "sha256":p.sha_text(text),"status":"present",**link} for link in links)
        views.append(view)
    path=out/"capability-assessment-private.json"
    p.write(path,{"schema":"issue60-capability-assessment/v1","rows":views,
                 "limitations":"Previously exposed development cases; shared C1 view for C0/C1 outputs; no new acoustic verification."})
    p.write(out/"capability-mapping-local-only.json",{
        "assessment_sha256":p.sha_file(path),"mapping":mapping,
        "integrated_selections":[{"context_id":c,"bank":b,"level":lev,
            "request":req,"disposition":disp,"decisions":r}
            for c,b,lev,req,disp,r in integrated]})

def run(args,frozen,v24):
    out=args.output_dir
    out.mkdir(mode=0o700,exist_ok=False)
    p.write(out/"execution-plan.json",{"freeze_sha256":args.freeze_sha256,"head":args.expected_head,
                                       "common_cap":args.high_budget+16384,"escalation_cap":ESC_CAP,
                                       "input_overhead_bound":args.input_overhead_bound,
                                       "production_admission":False})
    campaign=Campaign(args,out,v24,load_glossary(args.glossary))
    rng=random.Random(SEED)
    banks=[]
    integrated=[]
    frozen_results=[]
    repeats=[]
    try:
        # Full C0 and only genuinely exercised C1. Randomized paired
        # ordering, no unsupported fixed native seed assumptions.
        for stage,cases in (("frozen",frozen["comparison"]["cases"]),("proposal",frozen["proposals"])):
            work=[]
            for case in cases:
                for ctx in ("C0","C1"):
                    actual,exercised=expand(case,frozen["adjacent"]) if ctx=="C1" else (case,True)
                    if not exercised:
                        continue
                    p.check(digest(actual["messages"])==frozen["changes"][f"{stage}:{case['id']}"][ctx],
                            "frozen_context_binding")
                    levels=["L","H"]
                    rng.shuffle(levels)
                    work.append((actual,ctx,levels))
            rng.shuffle(work)
            p.write(out/f"{stage}-schedule.json",[
                {"request":case["id"],"context":ctx,"levels":levels} for case,ctx,levels in work])
            for actual,ctx,levels in work:
                for level in levels:
                    row=campaign.run_profile(stage,actual,ctx,level)
                    if stage=="proposal":
                        banks.append((actual,ctx,level,row))
                    else:
                        frozen_results.append((actual,ctx,row))
        # Same candidate bank passed to both comparator envelopes. Freeze
        # every constructed request and allocation before comparative calls.
        work=[]
        for case,ctx,level,row in banks:
            bank_id=row["call_dir"]
            if not row["result"]["valid"]:
                for comparator_level in ("L","H"):
                    integrated.append((ctx,bank_id,comparator_level,case["id"],"invalid_bank",[]))
                continue
            comp,units=make_integrated(case,row["result"],frozen["comparator_system"],
                                      frozen["source_entries"][case["language"]],v24)
            if comp is None:
                unchanged=[{"id":u["id"],"selected":"original","raw_choice":"unchanged",
                    "selected_sha256":p.sha_text(u["row"]["machine_translated_text"]),
                    "guard_status":"unchanged"} for u in units]
                for comparator_level in ("L","H"):
                    integrated.append((ctx,bank_id,comparator_level,case["id"],"no_distinct_pair",unchanged))
            else:
                work.append((comp,ctx,bank_id))
        p.write(out/"generated-comparison-plan-private.json",work)
        rng.shuffle(work)
        scheduled=[]
        for comp,ctx,bank_id in work:
            levels=["L","H"]
            rng.shuffle(levels)
            scheduled.append((comp,ctx,bank_id,levels))
        p.write(out/"integrated-schedule.json",[
            {"request":comp["id"],"context":ctx,"bank":bank_id,"levels":levels}
            for comp,ctx,bank_id,levels in scheduled])
        for comp,ctx,bank_id,levels in scheduled:
            for level in levels:
                row=campaign.run_profile("integrated",comp,ctx,level,bank_id)
                result=row["result"]
                integrated.append((ctx,bank_id,level,comp["id"],
                    "valid" if result["valid"] else "invalid_comparison",result.get("decisions",[])))
        # Fixed two whole historical witnesses, both envelopes; not selected
        # on results. Repeated proposals assessed but not fed back into arms.
        for stage,identifier in REPEAT_WITNESSES.items():
            cases=frozen["proposals"] if stage=="proposal" else frozen["comparison"]["cases"]
            matches=[c for c in cases if any((u.get("id") or u.get("label",{}).get("id"))==identifier
                                           for u in c["units"])]
            p.check(len(matches)==1,"repeat_witness_identity")
            for level in ("L","H"):
                row=campaign.run_profile(stage,matches[0],"C0",level,repeat=True)
                repeats.append((matches[0],"C0",row))
    finally:
        try:
            campaign.close()
        finally:
            p.write(out/"lifecycle.json",{"runtime":campaign.runtime,
                     "selected_stages":campaign.lifecycle.selected_stages})
            p.write(out/"capability-results-private.json",{
                "attempts":campaign.receipts,
                "banks":[{"context_id":ctx,"level":lev,"request":case["id"],"call_dir":row["call_dir"]}
                         for case,ctx,lev,row in banks],
                "integrated":integrated,
                "frozen_first":[{"context_id":ctx,"request":case["id"],"call_dir":row["call_dir"]}
                                for case,ctx,row in frozen_results],
                "repeat_selected":[row["call_dir"] for _,_,row in repeats]})
            # Even interrupted campaigns preserve partial evidence; do not
            # rerun merely to fill a handback. All successful banks retained.
            assessment(out,frozen,banks,integrated,frozen_results,repeats)
    p.authenticate_source(args.expected_head)
    print(json.dumps({"actual_calls":sum(x["capacity_admitted"] for x in campaign.receipts),
                      "attempt_dispositions":campaign.count,"bank_count":len(banks),
                      "integrated_dispositions":len(integrated),"production_admission":False,
                      "context_languages":sorted(frozen["adjacent"])}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run"))
    for name in ("expected-head","labels","ordinary-root","semantic-join","output-dir"):
        parser.add_argument("--"+name,required=True,type=str if name=="expected-head" else Path)
    parser.add_argument("--glossary")
    parser.add_argument("--adjacent-manifest",type=Path)
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--resources",type=Path)
    parser.add_argument("--lifecycle",type=Path)
    parser.add_argument("--context-limit",type=int)
    parser.add_argument("--timeout-s",type=float,default=7200.)
    parser.add_argument("--high-budget",type=int,choices=(65536,HIGH_BUDGET),default=HIGH_BUDGET)
    parser.add_argument("--input-overhead-bound",type=int,default=8192)
    args=parser.parse_args()
    os.umask(0o077)
    p.authenticate_source(args.expected_head)
    v24=p.load_v24()
    doc=freeze(args,v24)
    if args.mode=="freeze":
        args.output_dir.mkdir(mode=0o700,exist_ok=False)
        path=args.output_dir/"capability-freeze-private.json"
        p.write(path,doc)
        print(json.dumps({"path":str(path),"sha256":p.sha_file(path),
                          "frozen_comparison_requests":9,"proposal_requests":6,
                          "adjacent_languages":sorted(doc["adjacent"])}))
        return
    p.check(all((args.frozen,args.freeze_sha256,args.resources,args.lifecycle,args.context_limit)),
            "required_run_inputs")
    p.check(args.context_limit>args.high_budget+16384 and args.context_limit<=262144
            and 0<=args.input_overhead_bound<=32768
            and 600<=args.timeout_s<=QWEN4["runtime_max_s"]-1200,
            "capability_context_and_owned_timeout")
    p.check(p.sha_file(args.frozen)==args.freeze_sha256 and
            p.read(args.frozen)==json.loads(json.dumps(doc,ensure_ascii=False)),"exact_capability_freeze")
    run(args,doc,v24)


if __name__=="__main__":
    main()
