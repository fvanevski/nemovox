"""Issue 56 C/E: match v24 direct replay to actual fresh v25 native comparisons.

Diagnostic only: never replace production output, alter decisions or feed references.
Freeze one case at a time after the ordinary candidate job, then replay only the
original system message without the exact qualified suffix. No baseline ASR/MT.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re

from scripts.evaluate_issue56_inventory import decode, inventory, require, sha
from scripts.evaluate_issue56_contrast import call, encoded, git, put, CONFIG, CONTRAST
from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.translation_review import _NATIVE_PROMPT_VERSION
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.render_receipt import rendered_artifact_paths, sha as file_sha
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.subtitles import _srt_timestamp, _ass_timestamp, _ass_escape, wrap_subtitle_lines

VERSION = "mt_postedit_v25_material_contrast"
BASE = "9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc"
RESOURCE = "7c4ddcaf9e48cbcb1e675f1484eef3d9e08aadc9fc6b4a921c8f3f6c0a03cb2a"
POLICY = {"wire_protocol": "ninfer_messages", "thinking_budget": 2048,
          "reasoning_effort": "xhigh", "max_tokens": 8192, "temperature": 0.0,
          "context_before": 5, "context_after": 4, "target_language": "en"}
CEILING = 24


def control_request(req):
    """Identical actual request other than removing the single v25 suffix."""
    require(execution.CONTRAST_DIRECTION == CONTRAST and _NATIVE_PROMPT_VERSION == VERSION,
            "wrong candidate policy")
    require(req["stage"] in ("comparison", "comparison_recovery"), "not comparison")
    messages = deepcopy(req["messages"])
    require([m["role"] for m in messages] == ["system", "user"]
            and messages[0]["content"].endswith(CONTRAST)
            and messages[0]["content"].count(CONTRAST) == 1, "wrong comparison instruction")
    aliases, _, owners = execution.comparison_ownership(
        decode(messages[1]["content"]), req["schema"])
    messages[0]["content"] = messages[0]["content"][:-len(CONTRAST)]
    return {"messages": messages, "schema": deepcopy(req["schema"]), "budget": 1024}, aliases, owners


def physical_lineage(out, contract, meta):
    """Reconcile physical files against manifest lineage, including repeated members."""
    ids = {r.get("utterance_id") or r["id"] for r in contract["utterances"]}
    paths = rendered_artifact_paths(out, meta)
    stats = {}
    require({"srt", "ass"} <= set(paths), "both physical formats required")
    for fmt, key in (("srt", "srt_cue_lineage"), ("ass", "cue_lineage")):
        rows = meta[key]
        require({r["occurrence_id"] for r in rows} == ids, "physical occurrence coverage")
        events = {}
        for row in rows:
            if row["disposition"] != "displayed":
                continue
            event = row["display_event_id"]
            require(type(event) is int and row["display_interval"] is not None,
                    "invalid displayed event")
            identity = (row["display_interval"], row["text"], row["lane"], row["ass_position"])
            require(event not in events or events[event] == identity, "conflicting event lineage")
            events[event] = identity
        expected = []
        for event, (interval, text, lane, pos) in sorted(
                events.items(), key=lambda item: (item[1][0][0], item[0])):
            wrapped = "\n".join(wrap_subtitle_lines(text, max_chars=42, max_lines=2))
            if fmt == "srt":
                expected.append((_srt_timestamp(interval[0]) + " --> " +
                                 _srt_timestamp(interval[1]), wrapped))
            else:
                prefix = (r"{\an5\pos(" + f"{pos[0]},{pos[1]}" + ")}") if pos else ""
                expected.append((str(lane), _ass_timestamp(interval[0]), _ass_timestamp(interval[1]),
                                 prefix + _ass_escape(wrapped)))
        text = paths[fmt].read_text(encoding="utf-8")
        if fmt == "srt":
            actual = []
            for index, block in enumerate(re.split(r"\n\s*\n", text.strip()), 1):
                lines = block.splitlines()
                require(lines[0] == str(index), "SRT ordinal mismatch")
                actual.append((lines[1], "\n".join(lines[2:])))
        else:
            actual = []
            for line in text.splitlines():
                if line.startswith("Dialogue: "):
                    fields = line.removeprefix("Dialogue: ").split(",", 9)
                    require(len(fields) == 10, "invalid ASS event")
                    actual.append((fields[0], fields[1], fields[2], fields[9]))
        require(actual == expected, "physical text/time/order mismatch: " + fmt)
        stats[fmt] = {"events": len(actual), "occurrences": len(ids),
                      "sha256": file_sha(paths[fmt]),
                      "not_displayed_occurrences": len({r["occurrence_id"] for r in rows
                                                       if r["disposition"] != "displayed"})}
    return stats


def build_plan(case, out, cohort_path, cohort_sha, head):
    cohort = decode(cohort_path.read_bytes())
    require(file_sha(cohort_path) == cohort_sha and cohort["schema"] == "issue56-ce-cohort/v1"
            and cohort["candidate"] == head, "wrong sealed cohort")
    cases = cohort["cases"]
    require(set(cases) == {"cli", "studio"} and len({c["parent_sha256"] for c in cases.values()}) == 2,
            "distinct prospective cases required")
    spec = cases[case]
    require(spec["language"] in (("zh", "fr") if case == "cli" else ("ja",))
            and 180 <= spec["duration_s"] <= 300 and spec["audio_stream"] == 0,
            "outside prospectively admitted cohort")
    media = Path(spec["media_path"])
    require(file_sha(media) == spec["media_sha256"], "media identity changed")
    selected = out / "translated.contract.json"
    checkpoint = out / "translation-review.checkpoint.json"
    metadata = out / "subtitles.metadata.json"
    canonical = out / "canonical-source.contract.json"
    contract, progress, meta, source = [decode(p.read_bytes()) for p in
                                        (selected, checkpoint, metadata, canonical)]
    require(contract["source_language"] == source["source_language"] == spec["language"]
            and contract["source"]["content_sha256"] == source["source"]["content_sha256"] == spec["media_sha256"]
            and contract["target_language"] == "en", "candidate source identity mismatch")
    source_rows = {r.get("utterance_id") or r["id"]: r for r in source["utterances"]}
    selected_rows = {r.get("utterance_id") or r["id"]: r for r in contract["utterances"]}
    require(len(source_rows) == len(source["utterances"]) == len(selected_rows) == len(contract["utterances"])
            and list(source_rows) == list(selected_rows), "canonical occurrence partition changed")
    for uid, r in source_rows.items():
        require(all(selected_rows[uid].get(k) == r.get(k) for k in
                    ("source_text", "source_start", "source_end", "speaker_id", "timestamp_provenance")),
                "immutable canonical source changed")
    review = contract["translation_review"]
    require(review["profile"] == "balanced" and review["style"] == "natural"
            and review["review_policy"] == POLICY and review["resource_fingerprint"] == RESOURCE,
            "candidate runtime policy mismatch")
    require(review["status"] != "completed_with_errors", "candidate failed review")
    projected, worksheet = inventory(contract, progress)
    physical = physical_lineage(out, contract, meta)
    requests = []
    transport_only = []
    for batch, wrapped in progress["records"].items():
        require(digest(wrapped["record"]) == wrapped["sha256"], "bad checkpoint digest")
        for key, req in wrapped["record"]["requests"].items():
            require(digest(req) == key, "bad checkpoint request")
            if req["stage"] not in ("comparison", "comparison_recovery"):
                require(not any(CONTRAST in m.get("content", "") for m in req["messages"]
                                if m.get("role") == "system"), "contrast leaked into proposal")
                continue
            direct, aliases, owners = control_request(req)
            if req.get("transport_error"):
                transport_only.append({"batch": batch, "request_sha256": key})
                continue
            diag = req["diagnostics"]
            attempts = diag["completion_attempts"]
            require(diag["protocol"] == "ninfer_anthropic_messages"
                    and diag["thinking_budget_sent"] == 1024
                    and diag["reasoning_effort_sent"] == "xhigh"
                    and diag["strict_reasoning_effort"] is True
                    and diag["response_format_sent"] is True
                    and len(attempts) == 1 and attempts[0]["max_tokens"] == 8192,
                    "unmatched candidate comparison runtime policy")
            requests.append({"batch": batch, "request_sha256": key, "stage": req["stage"],
                             "control": direct, "candidate": req, "aliases": aliases, "owners": owners})
    # Fixed ordering and cap independent of decision quality. Preserve omitted
    # identities and never misrepresent a capped cohort as complete.
    return {"schema": "issue56-ce-plan/v1", "head": head, "case": case,
            "cohort_sha256": cohort_sha, "source_artifacts": {p.name: file_sha(p)
                for p in (selected, checkpoint, metadata, canonical)},
            "review_status": review["status"], "physical": physical,
            "statistics": projected["statistics"], "worksheet": worksheet,
            "comparisons": projected["comparisons"], "transport_only": transport_only,
            "requests": requests[:CEILING],
            "omitted": [r["request_sha256"] for r in requests[CEILING:]]}


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "run", "summarize"])
    ap.add_argument("--case", choices=["cli", "studio"], required=True)
    for name in ("candidate-output", "cohort", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--cohort-sha256", required=True)
    ap.add_argument("--expected-commit", required=True)
    ap.add_argument("--plan-sha256")
    ap.add_argument("--resources", type=Path)
    args = ap.parse_args()
    root = Path(git("rev-parse", "--show-toplevel")).resolve()
    require(git("rev-parse", "HEAD") == args.expected_commit
            and not git("status", "--porcelain", "--untracked-files=no")
            and not args.output.resolve().is_relative_to(root)
            and not args.candidate_output.resolve().is_relative_to(root), "wrong worktree or private path")
    plan = build_plan(args.case, args.candidate_output, args.cohort, args.cohort_sha256,
                      args.expected_commit)
    if args.mode == "prepare":
        args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
        put(args.output / "plan.private.json", plan)
        print(json.dumps({"plan_sha256": sha(encoded(plan)), "requests": len(plan["requests"]),
                          "omitted": len(plan["omitted"]), "transport_only": len(plan["transport_only"]),
                          "statistics": plan["statistics"], "physical": plan["physical"]}))
        return
    require(args.plan_sha256 == sha(encoded(plan))
            and (args.output / "plan.private.json").read_bytes() == encoded(plan)
            and not args.output.is_symlink() and args.output.stat().st_mode & 0o077 == 0,
            "plan or private directory changed")
    if args.mode == "summarize":
        rows = []
        for i, r in enumerate(plan["requests"]):
            stem = f"direct-{i+1:02d}"
            path = args.output / (stem + ".json")
            marker = args.output / (stem + ".started.json")
            identity = sha(encoded(r["control"]))
            if marker.exists():
                require(decode(marker.read_bytes()) == {"request_sha256": identity,
                        "request": r["control"]}, "marker mismatch")
            if not path.exists():
                rows.append({"request_sha256": r["request_sha256"],
                             "status": "ambiguous_started" if marker.exists() else "not_run"})
                continue
            receipt = decode(path.read_bytes())
            require(marker.exists() and receipt["request_sha256"] == identity
                    and receipt["request"] == r["control"], "control receipt mismatch")
            if receipt["status"] == "decoded":
                require(execution.keyed_decisions(receipt["response"], r["aliases"]) == receipt["decoded"],
                        "direct verdict projection mismatch")
            rows.append({"request_sha256": r["request_sha256"], "status": receipt["status"],
                         "direct_decoded": receipt.get("decoded"), "elapsed_s": receipt["elapsed_s"],
                         "direct_diagnostics": receipt.get("response", {}).get("_client_request_diagnostics"),
                         "candidate_diagnostics": r["candidate"]["diagnostics"]})
        put(args.output / "matched-summary.json", {"plan_sha256": args.plan_sha256, "requests": rows,
              "semantic_disposition": "not_evaluated", "omitted": plan["omitted"],
              "transport_only": plan["transport_only"]})
        return
    require(args.resources is not None and file_sha(args.resources) == CONFIG, "resource config changed")
    resource = load_model_resources(args.resources).resolve("translation_review")
    require(resource.fingerprint() == RESOURCE, "review resource identity changed")
    if not plan["requests"]:
        return  # no opportunity, not a successful semantic qualification
    manager = ModelLifecycle()
    service = manager.services.get(resource.name)
    require(service is not None and service.unit == "nemovox-text-review.service"
            and service.stop_after_stage and manager.inspect(resource)["state"] == "startable",
            "idle verified owned text service required")
    with managed_text_client(manager, resource, timeout_s=180., reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        for i, r in enumerate(plan["requests"]):
            call(client, args.output, f"direct-{i+1:02d}", r["control"],
                 lambda reply, aliases=r["aliases"]: execution.keyed_decisions(reply, aliases))


if __name__ == "__main__":
    main()
