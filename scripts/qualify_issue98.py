"""Bounded issue-98 B3 experiment, never a deployment or source/MT rewrite.

Run only a frozen private plan. A = accepted automatic route without B3;
B = gate alone, exact A request/receipt reuse; C = reasoning-only on A's
settled supplementary wire; D = current integrated policy. No acoustic
crop inference is authorized in this visual qualification.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import sys
import tarfile
from pathlib import PurePosixPath
from unittest.mock import patch

from nvidia_transcribe import adaptive_semantics as adaptive, connected_units
from nvidia_transcribe import evidence_proportionality as ep
from nvidia_transcribe.allocation_physics import physical_context_for
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes, QUALITY_RETRY_TOKENS, VerifiedNativeError
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.subtitles import SubtitleConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances, _native_proposals
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.native_cost_receipt import cost_receipt
from scripts.qualify_issue97 import safe_root, render_snapshot
from scripts.qualify_practical_review import (private_dir, stable_read, observe_runtime,
    require_campaign_runtime, lifecycle_projection, primary_rows, immutable)
from scripts.reference_qc import read, require, sha_file, write_new, is_sha
from scripts.semantic_evidence import admit_source, mt_inventory

SCHEMA = "nemovox-98-b3-visual-continuation/v2"
LIMITS = {"cases": 4, "native_attempts": 40, "visual_attempts": 8,
          "known_work_tokens": 900000, "wall_s": 3600, "timeout_s": 180,
          "image_reservation": 262144, "text_reservation_extra": 8192}
B12 = "39510ed17be5edfe523fbc30fbccbf719228c5f3db05bdfc6fd3dc14236a64a5"


PRIOR_ARCHIVE = "9b54820f4a9a7dce8d1aa2df2d9eafbce9e26415318f22dff18580e378ede8fd"
PRIOR_MANIFEST = "5bd984e973c2545ceda62605b4b017e1e33748ce6a1f1cc32b4bb87da1a4b256"
PRIOR_COMMIT = "5f71fc7ffced66634e180f8d8ab0460c590f9607"
PRIOR_PLAN = "c00d09e5aaf4327e244e8da65724f8be1865e168fac72339be7724597573ba11"


def prior_evidence(path):
    """Authenticate already adjudicated evidence, never import or replay its wires."""
    require(sha_file(path) == PRIOR_ARCHIVE, "Wrong accepted B3 archive")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        require(len(names) == len(set(names)) == 52
                and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                        and ".." not in PurePosixPath(m.name).parts
                        and str(PurePosixPath(m.name)) == m.name for m in members),
                "Unsafe prior archive")
        def raw(name):
            return archive.extractfile(name).read()
        manifest = raw("manifest.json")
        require(hashlib.sha256(manifest).hexdigest() == PRIOR_MANIFEST, "Prior manifest mismatch")
        items = json.loads(manifest)["items"]
        require(set(items) == set(names)-{"manifest.json"}, "Prior inventory mismatch")
        for name, item in items.items():
            data = raw(name)
            require(len(data) == item["size"] and hashlib.sha256(data).hexdigest() == item["sha256"],
                    "Prior payload mismatch")
        plan_bytes = raw("plan/plan.json")
        require(hashlib.sha256(plan_bytes).hexdigest() == PRIOR_PLAN, "Prior plan mismatch")
        old_plan = json.loads(plan_bytes)
        campaign = json.loads(raw("campaign/campaign.json"))
        require(campaign["source_commit"] == PRIOR_COMMIT and campaign["plan_sha256"] == PRIOR_PLAN,
                "Prior producing identity mismatch")
        old = campaign["ledger"]
        failed = json.loads(raw("campaign/case-01/C/call-001.failure.json"))["verified_error_receipt"]
        intent = json.loads(raw("campaign/case-01/C/call-001.intent.json"))
        require(failed["outcome"] == "verified_error" and failed["usage"] is None
                and failed["request_sha256"] == intent["native_wire_sha256"]
                and old["attempts_reserved"] == 5 and old["settled"] == 4
                and old["unknown_work_attempts"] == 1 and old["known_work_tokens"] == 69330,
                "Prior failure accounting mismatch")
        a = json.loads(raw("campaign/case-01/A/selected.json"))
        b = json.loads(raw("campaign/case-01/B/selected.json"))
        require([r["translated_text"] for r in a] == [r["translated_text"] for r in b]
                and all(raw("campaign/case-01/A/render/qualification.en."+ext)
                        == raw("campaign/case-01/B/render/qualification.en."+ext)
                        for ext in ("ass", "srt")), "Prior pair output mismatch")
        supp = json.loads(raw("campaign/case-01/A/call-003.terminal.json"))["receipt"]
        saved = supp["uncached_prompt_tokens"]+supp["output_tokens"]
        require(saved == 21399, "Prior supplement cost mismatch")
        result = {"archive_sha256": PRIOR_ARCHIVE, "plan_sha256": PRIOR_PLAN,
                  "producing_commit": PRIOR_COMMIT, "runtime_identity": old_plan["runtime"]["identity"],
                  "registry_sha256": old_plan["registry_sha256"], "accepted_exposed_pair":
                  {"A_work": old["known_work_tokens"], "B_work": old["known_work_tokens"]-saved,
                   "avoided_supplements": 1, "quality": "adequate_source_relative_central_adjudicated"},
                  "attempts_reserved": old["attempts_reserved"], "visual_reserved": old["visual_reserved"],
                  "known_work_tokens": old["known_work_tokens"], "unknown_work_attempts": 1,
                  "unknown_reservation_charge": intent["reservation"],
                  "verified_error_terminals": 1, "success_terminals": old["settled"],
                  "native_wall_s": old["native_wall_s"]+failed["wall_s"],
                  "elapsed_s": old["elapsed_s"],
                  "excluded_media": sorted({c["media_sha256"] for c in old_plan["cases"]}),
                  "excluded_families": sorted({c["source_family"] for c in old_plan["cases"]})}
    require(sha_file(path) == PRIOR_ARCHIVE, "Prior archive changed")
    return result


def validate_cases(cases, prior):
    require(isinstance(cases, list) and 1 <= len(cases) <= 2, "One or two novel cases required")
    require(all(c["exposure"] == "novel_screened"
                and c["stratum"] in ("caption_empty", "caption_positive")
                and isinstance(c["source_family"], str) and c["source_family"]
                and c["source_family"] not in prior["excluded_families"]
                and c["media_sha256"] not in prior["excluded_media"]
                for c in cases), "Prior/exposed or invalid continuation case")
    for field in ("source_family", "media_sha256", "stratum"):
        require(len({c[field] for c in cases}) == len(cases), "Duplicate continuation "+field)
    # Host exposure attestation remains necessary: distinct clip hashes do not
    # establish independence of source families.


def source(root, commit):
    result = admit_source(root, commit)
    root = Path(root).resolve()
    require(Path(__file__).resolve().is_relative_to(root / "scripts")
            and Path(ep.__file__).resolve().is_relative_to(root / "src"), "Wrong B3 import")
    return result


def inputs(case):
    c = stable_read(case["contract"], case["contract_sha256"])
    require(sha_file(case["media"]) == case["media_sha256"] == c["source"]["content_sha256"],
            "Media identity mismatch")
    admit_baseline_contract(c, case["media"])
    inv = mt_inventory(c, stable_read(case["mt_checkpoint"], case["mt_checkpoint_sha256"]))
    require(inv["state"] == "validated_with_checkpoint", "MT authority unavailable")
    meta = stable_read(case["metadata"], case["metadata_sha256"])
    obs = stable_read(case["observations"], case["observations_sha256"])
    require((meta.get("presentation") or {}).get("observations_sha256") == case["observations_sha256"],
            "Presentation binding mismatch")
    gl = load_glossary(None)
    if case.get("glossary") is not None:
        require(sha_file(case["glossary"]) == case["glossary_sha256"], "Glossary changed")
        gl = load_glossary(case["glossary"])
    require(gl.digest() == case["glossary_digest"], "Glossary semantics changed")
    rows = primary_rows(c)
    ids = case["target_ids"]
    groups = [[connected_units.uid(rows[i]) for i in g] for g in connected_units.groups(rows)]
    require(ids in groups and len(ids) <= 3, "One complete canonical allocation required")
    require(all(connected_units.native(r) for r in rows), "Non-native input")
    return c, rows, meta["render_config"], obs, gl


def prepare(args):
    source(args.root, args.commit)
    require(sha_file(args.b12) == B12, "Wrong accepted B12 archive")
    spec = stable_read(args.spec, args.spec_sha256)
    cases = spec["cases"]
    prior = prior_evidence(args.prior_b3)
    validate_cases(cases, prior)
    seen = set()
    for case in cases:
        require(case["exposure"] in ("exposed", "novel_screened")
                and case["stratum"] in ("caption_empty", "caption_positive", "scene_or_no_need")
                and is_sha(case["source_first_key_sha256"])
                and sha_file(case["source_first_key"]) == case["source_first_key_sha256"]
                and isinstance(case["screening_basis"], str) and bool(case["screening_basis"]),
                "Source-first screening and sealed key commitment required")
        key = (case["media_sha256"], tuple(case["target_ids"]))
        require(key not in seen, "Duplicate case")
        seen.add(key)
        inputs(case)
    require(sum(c["exposure"] == "exposed" for c in cases) <= 2
            and sum(c["exposure"] == "novel_screened" for c in cases) <= 2,
            "Exposed/novel cohort limit")
    novel = [c for c in cases if c["exposure"] == "novel_screened"]
    require(len({c["media_sha256"] for c in novel}) == len(novel)
            and len({c["source_family"] for c in novel}) == len(novel)
            and all(isinstance(c["source_family"], str) and bool(c["source_family"]) for c in novel)
            and not ({c["media_sha256"] for c in novel} &
                     {c["media_sha256"] for c in cases if c["exposure"] == "exposed"}),
            "Novel recording independence")
    root = safe_root(args.output)
    registry_sha = sha_file(args.registry)
    resource = load_model_resources(args.registry).resolve("translation_review", require_local_paths=True)
    runtime = observe_runtime(resource, root / "runtime-observation.json")
    require(sha_file(args.registry) == registry_sha, "Registry changed during admission")
    require(registry_sha == prior["registry_sha256"] and runtime["identity"] == prior["runtime_identity"],
            "Continuation requires same admitted registry/runtime to pool prior pair")
    plan = {"schema": SCHEMA, "source_commit": args.commit, "limits": LIMITS,
            "registry_sha256": registry_sha, "spec_sha256": args.spec_sha256,
            "b12_sha256": B12, "runtime": runtime, "cases": cases, "prior": prior}
    write_new(root / "plan.json", plan)
    print(json.dumps({"plan_sha256": sha_file(root / "plan.json"), "cases": len(cases)}))


class Ledger:
    def __init__(self, prior):
        self.prior = prior
        self.started = time.monotonic()
        self.attempts = self.visual = self.work = self.unknown = 0
        self.wall = 0.0
        self.error_wall = 0.0
        self.errors = 0
        self.successes = 0
        self.unknown_reservation = 0
        self.stopped = False
        self.identities = set()

    def admit(self, visual, reserve):
        p = self.prior
        require(not self.stopped and p["attempts_reserved"]+self.attempts < LIMITS["native_attempts"]
                and p["visual_reserved"]+self.visual+int(visual) <= LIMITS["visual_attempts"]
                and p["known_work_tokens"]+p["unknown_reservation_charge"]+self.work+self.unknown_reservation+reserve <= LIMITS["known_work_tokens"]
                and p["elapsed_s"]+time.monotonic()-self.started+LIMITS["timeout_s"] < LIMITS["wall_s"],
                "Prospective cumulative campaign ceiling")

    def record_failure(self, exc, native_sha, reserve):
        # A positively authenticated failed terminal still has unknown work.
        self.unknown += 1
        self.unknown_reservation += reserve
        receipt = exc.receipt if isinstance(exc, VerifiedNativeError) else None
        if not isinstance(receipt, dict):
            return False
        sid, rid, wall = (receipt.get(k) for k in ("session_id", "native_request_id", "wall_s"))
        identity = (sid, rid)
        if (receipt.get("outcome") != "verified_error" or receipt.get("usage") is not None
                or receipt.get("request_sha256") != native_sha or not isinstance(sid,str) or not sid
                or type(rid) is not int or identity in self.identities
                or type(wall) not in (int,float) or not math.isfinite(wall) or wall < 0):
            return False
        self.identities.add(identity)
        self.errors += 1
        self.error_wall += wall
        return True

    def report(self):
        return {"attempts_reserved": self.attempts, "visual_reserved": self.visual,
                "known_work_tokens": self.work, "native_wall_s": self.wall+self.error_wall,
                "successful_native_wall_s": self.wall, "verified_error_native_wall_s": self.error_wall,
                "elapsed_s": time.monotonic()-self.started, "unknown_work_attempts": self.unknown,
                "unknown_reservation_charge": self.unknown_reservation,
                "successful_terminals": self.successes, "verified_error_terminals": self.errors,
                "reserved_without_verified_terminal": self.attempts-len(self.identities),
                "settled": len(self.identities), "stopped": self.stopped}


def stage(wire):
    messages = wire["messages"]
    if isinstance(messages[-1]["content"], list):
        return "visual"
    payload = json.loads(messages[-1]["content"])
    if "target_utterances" in payload:
        return "supplement" if "supplementary_observations" in payload else "proposal"
    return "comparison" if "ordered_passage" in payload else "other_canonical"


class Bounded:
    def __init__(self, client, directory, ledger, shared=None):
        self.client, self.directory, self.ledger = client, directory, ledger
        self.shared = shared
        self.records = []

    def __getattr__(self, name):
        return getattr(self.client, name)

    def complete(self, **wire):
        try:
            return self._complete(**wire)
        except BaseException:
            self.ledger.stopped = True
            raise

    def _complete(self, **wire):
        l = self.ledger
        require(not l.stopped and wire.get("retry_max_tokens") is None, "Stopped or implicit retry")
        key = digest(wire)
        kind = stage(wire)
        prefix = self.directory / f"call-{len(self.records)+1:03d}"
        if self.shared is not None:
            matches = [r for r in self.shared if r["wire_sha256"] == key]
            require(len(matches) <= 1, "Ambiguous matched wire")
            if matches:
                prior = matches[0]
                require(prior["wire"] == wire and prior["stage"] == kind, "Matched wire mismatch")
                rec = {**deepcopy(prior), "reused": True}
                write_new(prefix.with_suffix(".reused.json"), rec)
                self.records.append(rec)
                return deepcopy(rec["response"])
            require(kind == "comparison", "B changed a non-comparison wire; isolation failed")
        body, images = wire_body(wire["messages"], wire["max_tokens"], wire["thinking_budget"],
                                 wire["reasoning_effort"], wire["response_format"], wire["temperature"])
        raw = wire_bytes(body)
        visual = bool(images)
        require(visual == (kind == "visual"), "Unrecognized visual wire")
        reserve = LIMITS["image_reservation"] if visual else len(raw)+LIMITS["text_reservation_extra"]+wire["max_tokens"]
        l.admit(visual, reserve)
        l.attempts += 1
        l.visual += int(visual)
        native_sha = hashlib.sha256(raw).hexdigest()
        write_new(prefix.with_suffix(".intent.json"),
                  {"wire": wire, "wire_sha256": key, "stage": kind,
                   "native_wire_sha256": native_sha, "reservation": reserve})
        settled = False
        try:
            response = self.client.complete(**wire)
            attempts = response["_client_request_diagnostics"]["completion_attempts"]
            require(len(attempts) == 1, "Physical attempt reservation mismatch")
            receipt = cost_receipt(attempts[0])
            identity = (receipt["session_id"], receipt["native_request_id"])
            work = receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
            wall = receipt["wall_s"]
            require(receipt["request_sha256"] == native_sha and identity not in l.identities
                    and type(work) is int and work >= 0 and type(wall) in (int,float)
                    and math.isfinite(wall) and wall >= 0, "Native cost/identity mismatch")
            l.identities.add(identity)
            l.successes += 1
            l.work += work
            l.wall += wall
            settled = True
            record = {"wire": deepcopy(wire), "wire_sha256": key, "stage": kind,
                      "receipt": receipt, "response": response, "reused": False}
            self.records.append(record)
            write_new(prefix.with_suffix(".terminal.json"), record)
            require(l.prior["known_work_tokens"]+l.prior["unknown_reservation_charge"]+l.work+l.unknown_reservation <= LIMITS["known_work_tokens"]
                    and l.prior["native_wall_s"]+l.wall+l.error_wall <= LIMITS["wall_s"],
                    "Actual campaign ceiling exceeded")
            return response
        except BaseException as exc:
            verified_error = l.record_failure(exc, native_sha, reserve) if not settled else False
            error = {"error_type": type(exc).__name__, "known_positive_terminal": settled,
                     "known_error_terminal": verified_error}
            if isinstance(getattr(exc, "receipt", None), dict):
                error["verified_error_receipt"] = exc.receipt
            write_new(prefix.with_suffix(".failure.json"), error)
            raise


class Provider(ReviewEvidenceProvider):
    """Real visual acquisition; exact A receipt reuse only in B."""
    def __init__(self, *, ledger, shared=None, retained_only=False, **kwargs):
        super().__init__(**kwargs)
        self.ledger = ledger
        self.shared = shared
        self.retained_only = retained_only
        self.retained_mismatch = None
        self.actual = []
        if shared is not None:
            for receipt in shared:
                require(receipt.get("status") == "observed" and receipt.get("provider") == self.identity,
                        "Unsettled or incompatible A receipt")
                self.restore(receipt)

    def collect(self, target_id, request):
        if self.retained_only and not any(r["target_id"] == target_id and r["request"] == request
                                          for r in self.shared):
            self.retained_mismatch = {"target_id": target_id, "request": deepcopy(request)}
            raise ValueError("No compatible retained observation; no acquisition authorized")
        if request["kind"] != "visual":
            self.ledger.stopped = True
            raise ValueError("Acoustic crop outside this visual campaign")
        if self.shared is not None:
            matches = [r for r in self.shared if r["target_id"] == target_id and r["request"] == request]
            require(len(matches) == 1, "B nomination differs from A")
        receipt = super().collect(target_id, request)
        if self.shared is not None:
            require(receipt == matches[0], "B did not reuse exact A observation")
        self.actual.append(deepcopy(receipt))
        return receipt


def realized(case, directory, arm, registry, plan, ledger, control=None, *, retained_observations=None):
    require(control is None or retained_observations is None, "Conflicting reuse modes")
    c, rows, render_config, obs, gl = inputs(case)
    resource = registry.resolve("translation_review", require_local_paths=True)
    visual = registry.resolve("visual_inspection", require_local_paths=True) if "visual_inspection" in registry.roles else resource
    acoustic = registry.resolve("asr", require_local_paths=True)
    cfg = TranslationReviewConfig(profile="balanced", max_tokens=QUALITY_RETRY_TOKENS,
                                  batch_size=12, max_evidence_requests_per_batch=3)
    targets = set(case["target_ids"])
    rc = SubtitleConfig(**render_config)
    budgets = {}
    physical = None
    if adaptive.pressure_allowed(cfg, rc, ("ass", "srt")):
        budgets = adaptive.pressure_budgets(c, rows, rc, obs)
        budgets = {uid: b for uid, b in budgets.items() if uid in targets}
        physical = physical_context_for(c, rows, rc, obs)
    checkpoint = directory / "review.json"
    life = ModelLifecycle()
    bounded = provider = None
    policy = patch.object(ep, "caption_disposition", return_value=None) if arm == "A" else nullcontext()
    try:
        with policy, managed_text_client(life, resource, timeout_s=LIMITS["timeout_s"],
                                       reasoning_effort="xhigh", recover_verified_errors=False) as client:
            require_campaign_runtime(client, plan["runtime"])
            bounded = Bounded(client, directory, ledger, shared=control["records"] if control else None)
            provider = Provider(ledger=ledger,
                shared=control["observations"] if control else retained_observations,
                retained_only=retained_observations is not None,
                media_path=case["media"], contract=c, lifecycle=life, review_resource=resource,
                visual_resource=visual, acoustic_resource=acoustic, review_client=bounded,
                presentation_observations=obs)
            selected, report = review_translated_utterances(rows, source_language=c["source_language"],
                config=cfg, glossary=gl, text_client=bounded, checkpoint_path=checkpoint, resume=False,
                target_utterance_ids=targets, recording_media_sha256=case["media_sha256"],
                adaptive_semantics=True, evidence_provider=provider,
                physical_display_budgets=budgets or None, physical_context=physical)
            write_new(directory / "selected.json", selected)
            write_new(directory / "report.json", report)
            if provider.retained_mismatch is not None:
                require(not ledger.stopped and report["status"] != "completed",
                        "Unsettled attempt or false completion after retained mismatch")
                write_new(directory / "retained-nomination-block.json", provider.retained_mismatch)
                return {"status": "blocked_incompatible_retained_nomination", "records": bounded.records,
                        "observations": provider.actual, "report": report}
            require(not ledger.stopped and report["status"] == "completed", "Incomplete canonical review")
            require(len(rows) == len(selected) and all(immutable(a) == immutable(b)
                    for a,b in zip(rows,selected,strict=True)), "Source/MT identity changed")
            require(all(a == b for a,b in zip(rows,selected,strict=True)
                        if connected_units.uid(a) not in targets), "Unowned row changed")
            connected_units.validate_selected_units(selected, require_complete=True)
            if control:
                require(provider.actual == control["observations"], "B observation exposure changed")
                require(all(r["reused"] for r in bounded.records if r["stage"] != "comparison"),
                        "B non-comparison isolation failed")
            write_new(directory / "replay.json", replay_comparisons(
                {**c, "utterances": selected, "translation_review": report}, read(checkpoint)))
            snapshot = render_snapshot(directory / "render", {"contract": c, "render_config": render_config,
                "observations": obs}, selected, report)
            write_new(directory / "delivery.json", snapshot)
            return {"status": "completed", "selected": selected, "report": report, "records": bounded.records,
                    "observations": provider.actual}
    finally:
        write_new(directory / "lifecycle.json", lifecycle_projection(life.selected_stages))
        if bounded and any(not r["reused"] for r in bounded.records) and sys.exc_info()[0] is None:
            require(life.selected_stages and all(s.get("gpu_restored") is True
                    and s.get("stage_completed") is True for s in life.selected_stages),
                    "Owned resource release unproved")


def reasoning_only(directory, control, case, registry, plan, ledger):
    candidates = [r for r in control["records"] if r["stage"] == "supplement"]
    if len(candidates) != 1:
        return {"status": "not_isolable"}
    wire = deepcopy(candidates[0]["wire"])
    payload = json.loads(wire["messages"][-1]["content"])
    if (any(payload["admissible_caption_ids"].values()) or any(payload["caption_literal_alternatives"].values())
            or payload.get("response_keys")):
        return {"status": "protected_or_recovery"}
    payload["supplementary_observations"] = []
    wire["messages"][-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",",":"))
    anchor = "Reconsider ONLY these targets using actual visual and acoustic observations."
    require(wire["messages"][0]["content"].count(anchor) == 1, "Reasoning-only prompt anchor changed")
    wire["messages"][0]["content"] = wire["messages"][0]["content"].replace(
        anchor, "Reconsider ONLY these targets using the unchanged source and context; no new observation is supplied.")
    life = ModelLifecycle()
    bounded = None
    try:
        with managed_text_client(life, registry.resolve("translation_review", require_local_paths=True),
                                 timeout_s=LIMITS["timeout_s"], reasoning_effort="xhigh",
                                 recover_verified_errors=False) as client:
            require_campaign_runtime(client, plan["runtime"])
            client.bind_native_attempt_journal(directory / "reasoning-journal.json")
            bounded = Bounded(client, directory, ledger)
            response = bounded.complete(**wire)
            require(response["choices"][0]["finish_reason"] == "stop", "Incomplete reasoning-only response")
            # Supplement targets in a source-first prompt can withhold primary MT.
            _, rows, _, _, _ = inputs(case)
            mt = {connected_units.uid(r):r["machine_translated_text"] for r in rows}
            targets = [{**t, "machine_translation": mt[t["utterance_id"]]} for t in payload["target_utterances"]]
            proposed = _native_proposals(response, targets, supplemented=True)
            require(all(not x["caption_evidence_ids"] for x in proposed.values()), "Fabricated evidence citation")
            return {"status": "settled_proposal_only", "proposals": proposed}
    finally:
        write_new(directory / "lifecycle.json", lifecycle_projection(life.selected_stages))
        if bounded and bounded.records and sys.exc_info()[0] is None:
            require(life.selected_stages and all(s.get("gpu_restored") is True
                    and s.get("stage_completed") is True for s in life.selected_stages), "Reasoning resource release")


def work(records):
    identities = {}
    for r in records:
        receipt = r["receipt"]
        key = (receipt["session_id"], receipt["native_request_id"])
        identities[key] = receipt["uncached_prompt_tokens"]+receipt["output_tokens"]
    return {"attempts": len(identities), "known_work_tokens": sum(identities.values())}


def execute_cases(root, plan, registry, ledger, summaries):
    pending_reasoning = []
    for i, case in enumerate(plan["cases"], 1):
        directory = private_dir(root / f"case-{i:02d}")
        item = {"case": i, "exposure": case["exposure"], "stratum": case["stratum"], "state": "A_pending"}
        summaries.append(item)
        control = realized(case, private_dir(directory / "A"), "A", registry, plan, ledger)
        item.update(A=work(control["records"]), state="B_pending")
        write_new(directory / "A-summary.json", item)
        candidate = realized(case, private_dir(directory / "B"), "B", registry, plan, ledger, control)
        markers = candidate["report"][ep.REPORT_KEY]["groups"]
        a = work(control["records"])
        # B reuses the actual A visual receipts; count A physical visual
        # terminals once in B's counterfactual cost, not as new execution.
        b = work(candidate["records"]+[r for r in control["records"] if r["stage"]=="visual"])
        item.update({"A": a, "B": b, "gate_activated": bool(markers),
                "A_supplement_calls": sum(r["stage"]=="supplement" for r in control["records"]),
                "B_supplement_calls": sum(r["stage"]=="supplement" for r in candidate["records"]),
                "state": "D_pending", "C_status": "pending" if markers else "not_applicable"})
        write_new(directory / "AB-summary.json", item)
        if markers:
            pending_reasoning.append((directory, control, case, item))
        # Independent nomination and end-to-end integrated signal. No
        # matched-causal interpretation of this separately generated arm.
        if case["exposure"] == "novel_screened":
            integrated = realized(case, private_dir(directory / "D"), "D", registry, plan, ledger)
            item["D"] = work(integrated["records"])
            item["D_gate_activated"] = bool(integrated["report"][ep.REPORT_KEY]["groups"])
        item["state"] = "AB_D_completed"
        write_new(directory / "ABD-summary.json", item)
    # Primary results are durable before the secondary diagnostic.
    for directory, control, case, item in pending_reasoning:
        item["C_status"] = "started"
        reason = reasoning_only(private_dir(directory / "C"), control, case, registry, plan, ledger)
        write_new(directory / "reasoning-only.json", reason)
        item["C_status"] = reason["status"]
        write_new(directory / "summary.json", item)


def run(args):
    require(args.confirm_live, "Explicit B3 execution authorization required")
    source(args.root, args.commit)
    plan = stable_read(args.plan, args.plan_sha256)
    prior = prior_evidence(args.prior_b3)
    require(plan.get("prior") == prior and plan["registry_sha256"] == prior["registry_sha256"]
            and plan["runtime"]["identity"] == prior["runtime_identity"], "Continuation prior mismatch")
    validate_cases(plan["cases"], prior)
    for case in plan["cases"]:
        require(sha_file(case["source_first_key"]) == case["source_first_key_sha256"], "Source-first key changed")
    require(plan["schema"] == SCHEMA and plan["source_commit"] == args.commit
            and plan["limits"] == LIMITS and plan["b12_sha256"] == B12
            and 1 <= len(plan["cases"]) <= LIMITS["cases"]
            and sha_file(args.registry) == plan["registry_sha256"], "Frozen B3 plan mismatch")
    registry = load_model_resources(args.registry)
    root = safe_root(args.output)
    ledger = Ledger(prior)
    summaries = []
    try:
        execute_cases(root, plan, registry, ledger, summaries)
    except BaseException as exc:
        ledger.stopped = True
        for item in summaries:
            if item.get("C_status") == "started":
                item["C_status"] = "failed"
        write_new(root / "campaign-failure.json", {"error_type": type(exc).__name__, "summaries": summaries})
        raise
    finally:
        write_new(root / "campaign.json", {"schema": SCHEMA, "plan_sha256": args.plan_sha256,
                  "source_commit": args.commit, "prior": prior, "summaries": summaries, "ledger": ledger.report(),
                  "qualification": "requires independent blinded adjudication; no promotion"})


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    b = sub.add_parser("run")
    for q in (a,b):
        for name in ("root","commit","registry","output","prior-b3"):
            q.add_argument("--"+name, required=True)
    for name in ("spec","spec-sha256","b12"):
        a.add_argument("--"+name, required=True)
    for name in ("plan","plan-sha256"):
        b.add_argument("--"+name, required=True)
    b.add_argument("--confirm-live", action="store_true")
    args = p.parse_args()
    require(ep.POLICY == "proportional-evidence-reconsideration/v1",
            "Historical B3 runner requires its original producing source; use qualify_issue98_identity for v2")
    (prepare if args.command == "prepare" else run)(args)


if __name__ == "__main__":
    main()
