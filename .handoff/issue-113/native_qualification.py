"""Single-campaign, qualification-only native editorial route runner.

No change to production generation, prompts, model settings or resource identity.
The guarded child calls the actual CLI; Studio uses the actual JobRunner child
launch with an executable shim that admits the same guarded CLI.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUDGET = {"primary": 557, "fallback": 557, "requests": 1114,
          "generation_context_tokens": 2281472, "generated_tokens": 213888,
          "campaign_admission_seconds": 3600, "worker_seconds": 900,
          "lease_seconds": 30, "cleanup_reserve_seconds": 90,
          "asr": 0, "review": 0}
APPROVAL = "113-native-v1:557+557:2281472:213888:3600:900"
MAIN = "40b305b51c8b5fbac7102e677ebcb83995ee3bd1"
PARENT = "be520be9aa7945c82f42e74d1c18a72cbf84fcbf"
CASE_COUNTS = {"controls": 24, "retained-family-03": 211, "retained-family-29": 322}
NATIVE = {"hy_mt3_worker": ("hy_mt3_local", 128), "plamo_worker": ("plamo_local", 256)}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def source_identity(expected):
    require(re.fullmatch("[0-9a-f]{40}", expected) is not None, "invalid_head")
    require(git("rev-parse", "HEAD") == expected, "wrong_head")
    require(not git("status", "--porcelain", "--untracked-files=all"), "dirty_candidate")
    require(git("rev-parse", expected + "^") == PARENT, "unadmitted_parent")
    return {"sha": expected, "tree": git("rev-parse", "HEAD^{tree}")}


def stamp(ms):
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def control_sources():
    control = read(HERE / "native-controls.json")
    return [c["source"] for family in control["controls"] for c in family["cases"]]


def make_controls(root):
    sources = control_sources()
    require(len(sources) == len(set(sources)) == CASE_COUNTS["controls"], "control_inventory")
    path = root / "controls.srt"
    # Eight-second spacing, six-second authored cue duration; no acoustic claim.
    path.write_text("\n".join(f"{i+1}\n{stamp(500+i*8000)} --> {stamp(6500+i*8000)}\n{text}\n"
                             for i, text in enumerate(sources)), encoding="utf-8")
    media = root / "controls.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-i", str(path), "-t", "193",
                    "-map", "0:a", "-map", "1:s", "-c:a", "flac", "-c:s", "subrip",
                    "-metadata:s:a:0", "language=zho", "-metadata:s:s:0", "language=chi",
                    "-disposition:s:0", "0", str(media)], check=True, timeout=60)
    return media


def observe(media, stream):
    from nvidia_transcribe import embedded_source as route
    receipt, source = route.acquire(media, route="subtitle", stream=stream, audio=0, language="zh")
    contract = route.build_editorial(receipt, source)
    return receipt, contract["utterances"]


def sample_indices(n):
    # Deterministic stratified midpoint sample, independent of candidate output.
    return list(range(n)) if n <= 24 else [(2*i+1)*n//48 for i in range(24)]


class Guard:
    """Reserve all attempts before entering real runtime; unknown remains charged."""
    def __init__(self, owners, deadline, report_root):
        self.owners = dict(owners)
        self.deadline = deadline
        self.root = Path(report_root)
        self.seen = {}
        self.failed = set()
        self.primary_complete = False
        self.events = []
        self.in_flight = None
        self.blocked = False

    def remaining(self):
        return math.floor(self.deadline - time.monotonic())

    def reserve(self, resource, items):
        require(not self.blocked and self.in_flight is None, "unknown_or_active_attempt")
        adapter = resource.adapter
        require(adapter in NATIVE and resource.name == NATIVE[adapter][0], "unapproved_resource")
        ids = [i["id"] for i in items]
        require(ids and len(ids) == len(set(ids)), "duplicate_or_empty_batch")
        for item in items:
            uid, req = item["id"], item["request"]
            require(uid in self.owners and req == {"task": "direct", "direction": "zh-en",
                    "owners": [{"id": uid, "source": self.owners[uid]}]}, "unapproved_request")
            require((adapter, uid) not in self.seen, "repeat_attempt")
        if adapter == "hy_mt3_worker":
            require(not self.events and set(ids) == set(self.owners), "primary_population")
        else:
            require(self.primary_complete and len(self.events) == 1
                    and set(ids) == self.failed, "fallback_not_exact_failed_population")
        require(self.remaining() > BUDGET["cleanup_reserve_seconds"] + 45, "campaign_deadline")
        index = len(self.events)
        intent = {"adapter": adapter, "attempts": len(ids), "owner_ids_sha256":
                  hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                  "reserved_generation_context_tokens": len(ids)*2048,
                  "reserved_generated_tokens": len(ids)*NATIVE[adapter][1],
                  "state": "intent_unknown_until_settled"}
        write(self.root / f"batch-{index}-intent.json", intent)
        self.in_flight = index
        for uid in ids:
            self.seen[adapter, uid] = True
        self.events.append(intent)
        return index

    def settle(self, adapter, items, rows, batch):
        from nvidia_transcribe.specialist_translation import FAILED, batch_receipt, validate_native_row
        require(self.in_flight is not None, "missing_intent")
        ids = [i["id"] for i in items]
        require([r["id"] for r in rows] == ids, "native_row_coverage")
        batch_receipt(adapter, batch)  # includes actual GPU restoration and admitted settings
        for item, row in zip(items, rows, strict=True):
            validate_native_row(adapter, item, row)
        generated = [r for r in rows if r["state"] != "context_overflow"]
        counts = Counter(r["state"] for r in rows)
        output = sum(r["output_tokens"] or 0 for r in generated)
        context = sum(r["input_tokens"]+(r["output_tokens"] or 0) for r in generated)
        require(context <= len(ids)*2048 and output <= len(ids)*NATIVE[adapter][1], "token_ceiling")
        result = {"adapter": adapter, "attempts": len(ids), "generation_rows": len(generated),
                  "states": dict(counts), "generated_tokens": output,
                  "generation_input_tokens": sum(r["input_tokens"] for r in generated),
                  "generation_context_tokens": context,
                  "overflow_tokenizer_only_input_tokens": sum(r["input_tokens"] for r in rows
                                                           if r["state"] == "context_overflow"),
                  "gpu_restored": True,
                  "worker_wall_s": batch["wall_s"], "load_s": batch["batch_load_s"],
                  "infer_s": batch["batch_infer_s"], "sampled_owned_peak_mib": batch["sampled_owned_peak_mib"],
                  "sample_count": batch["sample_count"], "state": "settled"}
        from nvidia_transcribe.selected_models import digest
        result["batch_sha256"] = digest(batch)
        write(self.root / f"batch-{self.in_flight}-settled.json", result)
        self.in_flight = None
        if adapter == "hy_mt3_worker":
            self.primary_complete = True
            self.failed = {r["id"] for r in rows if r["state"] in FAILED}
        return result


@contextmanager
def enforce(guard):
    from nvidia_transcribe import specialist_translation as st, specialist_runtime as rt
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle
    original_run, original_unit = st.run_mt, rt.OwnedUnit
    original_worker, original_endpoint = ModelLifecycle.worker, ModelLifecycle.endpoint
    active = None

    class BoundedUnit(original_unit):
        def __init__(self, root, kind, argv, cwd, **kwargs):
            require(active in NATIVE and kind == ("hy" if active == "hy_mt3_worker" else "plamo"),
                    "unapproved_owned_unit")
            seconds = min(BUDGET["worker_seconds"], guard.remaining()-BUDGET["cleanup_reserve_seconds"])
            require(seconds > 45, "worker_admission_deadline")
            require("runtime_max_s" not in kwargs, "unexpected_runtime_override")
            super().__init__(root, kind, argv, cwd, runtime_max_s=seconds, **kwargs)

        def wait_worker(self, timeout=18000, guard=lambda: None):
            remaining = self_runtime.remaining()-BUDGET["cleanup_reserve_seconds"]
            require(remaining > 0, "worker_wait_deadline")
            return super().wait_worker(timeout=min(timeout, self.runtime_max_s, remaining), guard=guard)

    self_runtime = guard

    @contextmanager
    def worker(self, *, resource_name, min_free_vram_mb=8500, lock_timeout_s=None):
        require(active in NATIVE and resource_name == NATIVE[active][0], "other_worker_forbidden")
        remaining = guard.remaining()-BUDGET["cleanup_reserve_seconds"]-45
        require(remaining > 0, "lease_deadline")
        bound = min(BUDGET["lease_seconds"], remaining)
        if lock_timeout_s is not None:
            bound = min(bound, lock_timeout_s)
        with original_worker(self, resource_name=resource_name, min_free_vram_mb=min_free_vram_mb,
                             lock_timeout_s=bound):
            yield

    def endpoint(*args, **kwargs):
        raise RuntimeError("endpoint_acquisition_forbidden")

    def run(resource, items, lifecycle):
        nonlocal active
        guard.reserve(resource, items)
        active = resource.adapter
        try:
            rows, batch = original_run(resource, items, lifecycle)
            guard.settle(active, items, rows, batch)
            return rows, batch
        except BaseException:
            guard.blocked = True
            raise
        finally:
            active = None

    st.run_mt, rt.OwnedUnit = run, BoundedUnit
    ModelLifecycle.worker, ModelLifecycle.endpoint = worker, endpoint
    try:
        yield
    finally:
        st.run_mt, rt.OwnedUnit = original_run, original_unit
        ModelLifecycle.worker, ModelLifecycle.endpoint = original_worker, original_endpoint


def child(plan_path, argv):
    from nvidia_transcribe import cli
    plan = read(plan_path)
    require(plan["approval"] == APPROVAL and plan["budget"] == BUDGET, "unapproved_plan")
    source_identity(plan["source"]["sha"])
    root = Path(plan_path).parent
    # Exclusive launch marker also prevents retry after an unknown outcome.
    write(root / "child-launch.json", {"state": "started", "case": plan["case"]})
    require(argv[:2] == ["-m", "nvidia_transcribe.cli"], "unexpected_studio_child")
    argv = argv[2:]
    args = cli.build_parser().parse_args(argv)
    output = Path(args.output_dir).resolve()
    if plan["case"] == "retained-family-29":
        require(output.parent.parent == root / "jobs" and output.name == "output"
                and re.fullmatch("[0-9a-f]{32}", output.parent.name), "studio_output_binding")
    else:
        require(output == root / "output", "cli_output_binding")
    require(args.command == "generate-subtitles" and Path(args.media).resolve() == Path(plan["media"])
            and args.source_route == "subtitle" and args.subtitle_stream == plan["stream"]
            and args.audio_stream == 0 and args.source_language == "zh" and args.target_language == "en"
            and args.translator == "specialist" and args.translation_review in (None, "off")
            and args.style == "natural" and set(args.formats.split(",")) == {"srt", "ass"}
            and args.source_quality in ("auto", "off")
            and not any((args.glossary, args.semantic_config, args.asr_resource, args.recording_contract,
                         args.re_render, args.fresh, args.fresh_translation, args.sidecar_dir,
                         args.validation_overlay, args.model_resources)), "unexpected_cli_scope")
    require(not output.exists() or not any(output.iterdir()), "nonfresh_output")
    receipt, owners = observe(Path(plan["media"]), plan["stream"])
    require(receipt["sha256"] == plan["receipt_sha256"]
            and len(owners) == CASE_COUNTS[plan["case"]], "prelaunch_source_drift")
    guard = Guard({r["id"]: r["source_text"] for r in owners}, plan["deadline"], root)
    with enforce(guard):
        rc = cli.main(argv)
    write(root / "child-terminal.json", {"exit": rc, "unknown_batch": guard.in_flight is not None,
          "primary_complete": guard.primary_complete, "fallback_required": len(guard.failed),
          "attempts": len(guard.seen), "blocked": guard.blocked})
    require(rc == 0 and guard.primary_complete and not guard.blocked and guard.in_flight is None
            and len(guard.seen) == len(owners)+len(guard.failed), "native_terminal_failure")
    return rc


def cli_args(media, stream, out):
    return ["generate-subtitles", str(media), "--output-dir", str(out),
            "--source-route", "subtitle", "--subtitle-stream", str(stream),
            "--source-language", "zh", "--target-language", "en", "--formats", "srt,ass"]


def launch(plan_path, plan):
    root = plan_path.parent
    if plan["case"] != "retained-family-29":
        out = root / "output"
        cmd = [sys.executable, str(Path(__file__).resolve()), "child", str(plan_path),
               "-m", "nvidia_transcribe.cli", *cli_args(plan["media"], plan["stream"], out)]
        with (root / "cli-private.log").open("x") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        require(rc == 0, "cli_failed")
        return out, "cli"
    from nvidia_transcribe.studio_api import JobRunner, JobRequest, StudioConfig
    # JobRunner retains its native subprocess, launch provenance and lifecycle.
    # Only the Python executable is an exact, private fail-closed budget shim.
    shim = root / "guarded-python"
    prefix = [sys.executable, str(Path(__file__).resolve()), "child", str(plan_path)]
    shim.write_text("#!/bin/sh\nexec " + shlex.join(prefix) + ' "$@"\n', encoding="utf-8")
    shim.chmod(0o700)
    media = Path(plan["media"])
    cfg = StudioConfig(job_root=root/"jobs", upload_root=root/"uploads",
                       media_roots=(media.parent,), python=str(shim), export_roots=())
    runner = JobRunner(cfg)
    try:
        request = JobRequest.model_validate({"source": {"kind": "path", "value": str(media)},
             "task": "subtitles", "options": {"source_route": "subtitle", "subtitle_stream": plan["stream"],
                                             "source_language": "zh"}})
        require(request.options.translation_review == "off", "studio_default_review")
        with runner.owned_job_root():
            record = runner.submit(request, media)
            job_id = record["id"]
            while True:
                state = runner.get(job_id)
                if state["state"] not in {"queued", "running"}:
                    break
                time.sleep(.5)
            require(state["state"] == "complete", "studio_job_failed")
            require(len(state.get("execution_launches", [])) == 1, "studio_child_count")
            job_root = cfg.job_root/job_id
            require(not (job_root/"asr").exists(), "studio_asr_output")
            return job_root/"output", "studio_jobrunner"
    finally:
        runner.executor.shutdown(wait=True)


def summarize_output(out, plan, source_rows, private):
    from nvidia_transcribe import embedded_source as route
    contract_path = out/"translated.contract.json"
    contract = read(contract_path)
    route.validate_contract(contract)
    require(contract["embedded_source"]["sha256"] == plan["receipt_sha256"], "delivery_source_drift")
    rows = contract["utterances"]
    require([r["id"] for r in rows] == [r["id"] for r in source_rows], "delivery_owner_drift")
    translation = contract["translation"]
    require(translation["cache_hits"] == 0 and translation["connected_candidate_count"] == 0
            and not translation.get("errors"), "unexpected_translation_work")
    meta = read(out/"subtitles.metadata.json")
    expected = {r["id"] for r in rows}
    files = {}
    lineage = {}
    for fmt, key in (("srt", "srt_cue_lineage"), ("ass", "cue_lineage")):
        file = Path(meta["files"][fmt]).resolve()
        require(file.parent == out.resolve() and file.is_file() and file.stat().st_size > 0,
                "delivery_artifact")
        items = meta[key]
        require({r["occurrence_id"] for r in items} == expected
                and all(r["disposition"] == "displayed" and r["display_interval"] for r in items),
                "delivery_coverage")
        lineage[fmt] = [{"owner": r["occurrence_id"], "interval": r["display_interval"],
                         "text": r["text"], "display_event": r["display_event_id"]} for r in items]
        target = private/f"delivery.{fmt}"
        target.write_bytes(file.read_bytes())
        files[fmt] = {"sha256": sha(target), "bytes": target.stat().st_size,
                      "owners": len(expected), "events": len({r["display_event_id"] for r in items})}
    require(not (out/"translation.incomplete.json").exists(), "incomplete_delivery")
    write(private/"selected.json", {"rows": [{"id": r["id"], "start": r["source_start"],
          "end": r["source_end"], "source": r["source_text"], "english": r["translated_text"]}
          for r in rows], "lineage": lineage, "sample_indices": sample_indices(len(rows))})
    return {"owners": len(rows), "contract_sha256": sha(contract_path), "files": files,
            "primary_failures": translation["primary_failures"],
            "fallback_occurrences": translation["fallback_occurrences"],
            "physical_reconciliation_check": meta.get("physical_reconciliation_check"),
            "sample_indices": sample_indices(len(rows))}


def offline(out, root, selected_sha):
    from nvidia_transcribe import cli
    # In the parent, block all acquisitions including MT. Do not run a new
    # candidate or alter native receipts; the actual CLI retained path is used.
    guard = Guard({}, time.monotonic(), root)
    with enforce(guard), (root/"rerender-private.log").open("x") as log:
        from contextlib import redirect_stdout, redirect_stderr
        with redirect_stdout(log), redirect_stderr(log):
            rc = cli.main(["generate-subtitles", "--re-render", "--output-dir", str(out),
                           "--translation-review", "off", "--formats", "srt,ass"])
    require(rc == 0 and not guard.events and sha(out/"translated.contract.json") == selected_sha,
            "offline_rerender_failed")
    return {"exit": rc, "selected_sha256_unchanged": True, "model_attempts": 0}


def campaign(args):
    import retained_admission as retained
    from nvidia_transcribe.model_resources import load_model_resources
    source = source_identity(args.head)
    require(args.authorize_budget == APPROVAL, "explicit_budget_authorization_required")
    require(args.root.is_absolute() and args.root.is_dir() and not args.root.is_symlink()
            and not args.root.stat().st_mode & 0o077 and not any(args.root.iterdir()), "private_fresh_root")
    root = args.root
    public, private = root/"public", root/"private"
    public.mkdir(); private.mkdir()
    inputs = read(args.inputs)
    require(set(inputs) == {r["family"] for r in retained.POSITIVE+retained.NEGATIVE}, "fixed_retained_inputs")
    rc = retained.run(inputs, public/"retained-admission.json")
    require(rc == 0, "retained_admission_failed")
    registry = load_model_resources(None)
    resources = {role: registry.resolve(role, require_local_paths=True)
                 for role in ("primary_translation", "fallback_translation")}
    require({r.adapter:r.name for r in resources.values()} == {a:v[0] for a,v in NATIVE.items()},
            "selected_resource_drift")
    control = make_controls(root)
    media = {"controls": (control, 1)}
    media.update({r["family"]: (Path(inputs[r["family"]]).resolve(strict=True), r["stream"])
                  for r in retained.POSITIVE})
    prepared = {}
    for case, (path, stream) in media.items():
        receipt, owners = observe(path, stream)
        require(len(owners) == CASE_COUNTS[case], "wrong_owner_count")
        if case == "controls":
            require([r["source_text"] for r in owners] == control_sources(), "authored_projection_drift")
        else:
            expected = next(r for r in retained.POSITIVE if r["family"] == case)
            require(receipt["sha256"] == expected["receipt_sha256"], "retained_projection_drift")
        prepared[case] = (path, stream, receipt, owners)
    # Source-only, full sampled source and exact IDs are preserved before output.
    # No semantic key for previously exposed private media is manufactured.
    freeze = {"source": source, "budget": BUDGET, "controls_sha256": sha(HERE/"native-controls.json"),
              "cases": {}, "natural_independence": "exposed_only",
              "natural_key_status": "source_first_private_review_required"}
    for case, (path, stream, receipt, owners) in prepared.items():
        p = private/case
        p.mkdir()
        write(p/"source-first.json", {"case": case, "rows": [{"id": r["id"],
              "start": r["source_start"], "end": r["source_end"], "source": r["source_text"]}
             for r in owners], "sample_indices": sample_indices(len(owners))})
        freeze["cases"][case] = {"owners": len(owners), "media_sha256": sha(path),
                                 "receipt_sha256": receipt["sha256"], "stream": stream,
                                 "sample_indices": sample_indices(len(owners)),
                                 "source_first_sha256": sha(p/"source-first.json")}
    # Optional already-frozen original diagnostic keys supplied by host as
    # private, source/time-bound evidence, never read by the translation child.
    if args.diagnostic_keys is not None:
        require(args.diagnostic_keys.is_file() and args.diagnostic_keys.stat().st_size <= 256*1024,
                "diagnostic_key_packet_limit")
        target = private/"prior-diagnostic-keys.json"
        target.write_bytes(args.diagnostic_keys.read_bytes())
        freeze["prior_diagnostic_keys_sha256"] = sha(target)
    else:
        freeze["prior_diagnostic_keys_status"] = "unavailable"
    write(public/"freeze.json", freeze)
    start = time.monotonic()
    deadline = start+BUDGET["campaign_admission_seconds"]
    reports = []
    try:
        for case, (path, stream, receipt, owners) in prepared.items():
            require(time.monotonic() < deadline-BUDGET["cleanup_reserve_seconds"]-45, "campaign_deadline")
            case_root = root/case
            case_root.mkdir()
            plan = {"case": case, "source": source, "media": str(path), "stream": stream,
                    "receipt_sha256": receipt["sha256"], "deadline": deadline,
                    "approval": APPROVAL, "budget": BUDGET}
            plan_path = case_root/"plan.json"
            write(plan_path, plan)
            out, surface = launch(plan_path, plan)
            term = read(case_root/"child-terminal.json")
            require(term["exit"] == 0 and not term["unknown_batch"] and not term["blocked"], "unsettled_child")
            report = summarize_output(out, plan, owners, private/case)
            report.update(case=case, surface=surface, child=term)
            report["offline"] = offline(out, case_root, report["contract_sha256"])
            # Verify rerendered delivery coverage and preserve original outputs.
            rerender = read(out/"subtitles.metadata.json")
            for key in ("cue_lineage", "srt_cue_lineage"):
                require({r["occurrence_id"] for r in rerender[key]} == {r["id"] for r in owners}
                        and all(r["disposition"] == "displayed" for r in rerender[key]),
                        "offline_delivery_coverage")
            write(public/(case+".json"), report)
            reports.append(case)
    finally:
        intents, settled = [], []
        for case in CASE_COUNTS:
            case_root = root/case
            for f in sorted(case_root.glob("batch-*-intent.json")):
                intents.append({"case":case, "batch":f.name, **read(f)})
            for f in sorted(case_root.glob("batch-*-settled.json")):
                settled.append({"case":case, "batch":f.name, **read(f)})
        totals = {"requests_reserved": sum(r["attempts"] for r in intents),
                  "context_reserved": sum(r["reserved_generation_context_tokens"] for r in intents),
                  "output_reserved": sum(r["reserved_generated_tokens"] for r in intents),
                  "generated_tokens": sum(r["generated_tokens"] for r in settled),
                  "generation_context_tokens": sum(r["generation_context_tokens"] for r in settled),
                  "overflow_tokenizer_only_input_tokens": sum(r["overflow_tokenizer_only_input_tokens"] for r in settled)}
        require(totals["requests_reserved"] <= BUDGET["requests"]
                and totals["context_reserved"] <= BUDGET["generation_context_tokens"]
                and totals["output_reserved"] <= BUDGET["generated_tokens"], "campaign_reservation_violation")
        preserved = {case: sha(path)==freeze["cases"][case]["media_sha256"]
                     for case,(path,_,_,_) in prepared.items()}
        write(public/"native-ledger.json", {"source":source, "budget":BUDGET, "intents":intents,
              "settled":settled, "unknown_batches":len(intents)-len(settled), "totals":totals,
              "elapsed_s":time.monotonic()-start, "completed_cases":reports,
              "media_unchanged":preserved, "semantic_status":"CENTRAL_ASSESSMENT_REQUIRED"})
        require(all(preserved.values()), "media_changed")
    require(len(reports)==len(CASE_COUNTS) and len(intents)==len(settled), "campaign_incomplete")
    return 0


def main():
    os.umask(0o077)
    if len(sys.argv)>2 and sys.argv[1]=="child":
        return child(Path(sys.argv[2]), sys.argv[3:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--diagnostic-keys", type=Path)
    p.add_argument("--authorize-budget", required=True)
    return campaign(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
