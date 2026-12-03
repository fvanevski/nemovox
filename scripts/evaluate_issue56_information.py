"""Issue 56 final mechanism test: one proposal, frozen input projections.

No production imports of this script; no new source acquisition, model changes,
or selected-output writes. Historical v25 code is not invoked for inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

from scripts.evaluate_issue56_inventory import (
    decode, inventory, read_archive, require, sha,
)
from scripts.evaluate_issue56_contrast import (
    ARCHIVE, CONFIG, CONTRAST, call, encoded, git, groups_for, payload,
    put, request, response_object, parse_proposal,
)
from nvidia_transcribe import review_execution as execution
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client

BASE = "9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc"
CE = "80bf0920848d9eec1ad0283abc6de23c6630b0d05d93ae0d22830e7c7393bc3a"
RESOURCE = "7c4ddcaf9e48cbcb1e675f1484eef3d9e08aadc9fc6b4a921c8f3f6c0a03cb2a"
# Prospective, development-exposed selection. Include complete batches and
# unchanged/adequate controls, not just diagnosed failure rows.
BATCHES = ("A-03", "A-04", "B-01", "C-04", "D-01", "D-03", "E-01", "E-03")
PREFIX = {"D": "cli-snapshots/original/", "E": "studio-original/output/"}
# Exact retained archive paths are resolved within the case and crop, never
# from host paths. Associations are Central-screened temporal/lexical
# applicability hypotheses, NOT admitted wording or speaker assignments.
# Each tuple: canonical occurrence, crop, recognizer, observation-local ID.
EVIDENCE = {
    "D-01": [
        ("event-00003", "crop-71e0c7e7d188f955", "moss", "event-00000"),
        ("event-00003", "crop-71e0c7e7d188f955", "independent", "1"),
        ("event-00003", "crop-71e0c7e7d188f955", "independent", "2"),
    ],
    "D-03": [
        ("event-00033", "crop-242e6379fac338f2", "moss", "event-00000"),
        ("event-00033", "crop-242e6379fac338f2", "independent", "2"),
    ],
    "E-01": [
        ("event-00002", "crop-875d71321fc9c1ff", "moss", "event-00000"),
        ("event-00002", "crop-875d71321fc9c1ff", "independent", "1"),
    ],
    "E-03": [
        ("event-00033", "crop-10b9ea8c2c63d2a7", "moss", "event-00000"),
        ("event-00033", "crop-10b9ea8c2c63d2a7", "independent", "1"),
        ("event-00034", "crop-9982c900869a4638", "independent", "1"),
    ],
}
IRRELEVANT = [("event-00037", "crop-5f84e3ec03422fd7", "independent", "1")]
FULL = {"D-01", "E-01"}
EVIDENCE_GUIDANCE = (
    " Retained recognition hypotheses are fallible observations, not canonical "
    "source or confirmed alternate wording. Their intervals and candidate "
    "occurrence associations do not prove lexical identity or speaker identity. "
    "Use a hypothesis only if the actual wording and context bear on the "
    "current material distinction. Do not replace source text, invent missing "
    "dialogue, transfer speech between occurrences, or adopt unsupported "
    "details. Ignore irrelevant or non-discriminating observations; preserve "
    "uncertainty where evidence does not resolve it."
)
ARM_ORDER = ("ordinary", "target_isolated", "evidence", "isolated_evidence",
             "full_isolated", "irrelevant_evidence")


def with_payload(req, value):
    out = deepcopy(req)
    out["messages"][1]["content"] = json.dumps(value, ensure_ascii=False,
                                              separators=(",", ":"))
    return out


def isolate(req, full=False):
    data = payload(req)
    ids = {r["utterance_id"] for r in data["target_utterances"]}
    context = data["recording_context"]
    require(context["coverage"] == "complete"
            and context["columns"] == ["id", "speaker", "start", "end",
                                       "source", "provisional_english"],
            "expected complete bilingual source context")
    records = context["dialogue"]
    require(len(records) == context["included_occurrences"] == context["total_occurrences"]
            and len({r[0] for r in records}) == len(records)
            and ids <= {r[0] for r in records}
            and all(len(r) == 6 for r in records), "bad context identity")
    if full:
        context["columns"] = context["columns"][:-1]
        context["representation"] = "source_only"
        context["dialogue"] = [r[:-1] for r in records]
    else:
        # Retain exact source and non-target English with no placeholder prose.
        context["dialogue"] = [r[:5] + [None] if r[0] in ids else r for r in records]
    for section in ("target_utterances", "context_before", "context_after"):
        for row in data[section]:
            require("machine_translation" not in row, "unexpected detailed primary")
            joint = row.get("connected_hypothesis")
            if joint is None:
                continue
            members = {r["id"] for r in joint["constituents"]}
            if full or members & ids:
                require(not joint.get("context_examples"),
                        "unqualified joint translation context examples")
                joint.pop("joint_mt", None)
    # Frozen historical advisory terms, captions, operator glossary and other
    # evidence remain identical. This isolates direct provisional and joint MT,
    # not all historical English or model training dependencies.
    return with_payload(req, data)


def add_evidence(req, observations):
    require(bool(observations), "empty evidence treatment")
    data = payload(req)
    require("retained_recognition_hypotheses" not in data, "duplicate evidence")
    data["retained_recognition_hypotheses"] = deepcopy(observations)
    out = with_payload(req, data)
    out["messages"][0]["content"] += EVIDENCE_GUIDANCE
    return out


def interval(row):
    return [row["source_start"], row["source_end"]]


def overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0])


def retained(files, case, contract, specifications):
    result = []
    rows = {r["id"]: r for r in contract["utterances"]}
    for uid, crop, family, local_id in specifications:
        matches = [n for n in files if n.startswith(PREFIX[case] + "source-recovery/")
                   and n.endswith("/" + crop + "/observations.json")]
        require(len(matches) == 1, "missing or ambiguous retained crop")
        name = matches[0]
        value = decode(files[name])
        window = value["window"]
        require(window["id"] == crop and family in ("moss", "independent"),
                "retained observation identity")
        if family == "moss":
            require(value["moss_disposition"]["status"] == "lexical_observations",
                    "rejected/nonlexical MOSS observation")
        observation, = [r for r in value[family] if r["id"] == local_id]
        source = rows[uid]
        span, target = interval(observation), interval(source)
        bounds = [window["start_sample"] / 16000, window["end_sample"] / 16000]
        require(bounds[0] - 0.001 <= span[0] < span[1] <= bounds[1] + 0.001
                and overlap(span, target) >= 0.2
                and isinstance(observation["source_text"], str)
                and observation["source_text"].strip(), "unusable retained observation")
        if family == "moss":
            require(observation["source_language"] == contract["source_language"],
                    "observation language label mismatch")
        # No speaker ID, accepted alternative text, answer key or confidence
        # label is asserted. Keep source-local times and independent family.
        result.append({
            "candidate_occurrence_id": uid,
            "canonical_interval": target,
            "observation_interval": span,
            "recognizer_family": ("same_family_moss" if family == "moss"
                                  else "independent_whisper_challenger"),
            "recognition_text": observation["source_text"],
            "crop_id": crop, "crop_sha256": value["crop_sha256"],
            "observation_local_id": local_id,
            "observation_artifact_sha256": sha(files[name]),
            "source_language": contract["source_language"],
            "authority": "unadmitted_recognition_hypothesis",
        })
    return result


def v24(req, from_ce):
    out = request(req)
    system = out["messages"][0]["content"]
    if from_ce:
        require(system.endswith(CONTRAST) and system.count(CONTRAST) == 1,
                "unexpected CE comparator version")
        out["messages"][0]["content"] = system[:-len(CONTRAST)]
    else:
        require(CONTRAST not in system, "unexpected contrast in v24 archive")
    require(execution.CHOICE_BINDING in out["messages"][0]["content"],
            "missing accepted choice binding")
    return out


def comparison_for(batch, candidate, arm):
    # The actual v24 binary system instruction, exact original schema,
    # actual historical final-bound owner partition and context. Reuse only
    # preexisting advisory context; stale proposal-derived terms/citations
    # cannot be carried into a newly generated candidate comparison.
    req = deepcopy(batch["comparison"])
    data = payload(req)
    require(not data["supplementary_observations"]
            and not data["caption_interpretations"], "post-acquisition comparison excluded")
    data["candidate_discourse_terms"] = []
    aliases, old_rows, owners = execution.comparison_ownership(data, req["schema"])
    old_rows = deepcopy(old_rows)
    require(set(candidate) == {r["utterance_id"] for r in old_rows},
            "generated proposal coverage mismatch")
    for block in data["ordered_passage"]:
        for row in [block["row"]] if block.get("context_only") else block["constituents"]:
            row["proposed_translation"] = candidate[row["utterance_id"]]
    out = with_payload(req, data)
    if arm in ("evidence", "isolated_evidence"):
        out = add_evidence(out, batch["evidence"])
    elif arm == "irrelevant_evidence":
        out = add_evidence(out, batch["irrelevant"])
    aa, new_rows, oo = execution.comparison_ownership(payload(out), out["schema"])
    require(aa == aliases and oo == owners and
            [{k:v for k,v in r.items() if k != "proposed_translation"} for r in new_rows] ==
            [{k:v for k,v in r.items() if k != "proposed_translation"} for r in old_rows],
            "comparison source/ownership changed")
    return out, aliases


def proposal_parser(reply, batch, req):
    value = response_object(reply)
    expected = set(req["schema"]["properties"]["reviews"]["items"]["required"])
    for row in value["reviews"]:
        require(isinstance(row, dict) and set(row) == expected
                and isinstance(row["reason"], str) and row["reason"].strip()
                and isinstance(row["discourse_terms"], list)
                and isinstance(row["evidence_request"], dict), "invalid proposal shape")
    # Diagnostic admission only: no terms, evidence requests or reasons become
    # semantic authority. Every owner must have complete nonempty English.
    return parse_proposal(reply, batch["groups"], False)["first"]


def natural_arms(batch):
    p = batch["proposal"]
    result = {"ordinary": p, "target_isolated": isolate(p)}
    if batch["evidence"]:
        result["evidence"] = add_evidence(p, batch["evidence"])
        result["isolated_evidence"] = add_evidence(isolate(p), batch["evidence"])
    if batch["id"] in FULL:
        result["full_isolated"] = isolate(p, full=True)
    if batch["irrelevant"]:
        result["irrelevant_evidence"] = add_evidence(p, batch["irrelevant"])
    return result


def synthetic(template, language):
    # Entirely authored controls; no private dialogue or inherited context.
    source = {"zh": "医生给护士打了电话。", "ja": "医者が看護師に電話した。"}[language]
    alternate = {"zh": "护士给医生打了电话。", "ja": "看護師が医者に電話した。"}[language]
    uid = "event-00000"
    row = {"utterance_id": uid, "speaker": "S01", "start": 0.0, "end": 2.0,
           "source_text": source, "source_quality_status": None,
           "source_caption_evidence": None, "source_semantic_resolution": None,
           "accepted_source_context": None, "unresolved_source_evidence": None,
           "native_dialogue": True, "connected_hypothesis": None}
    req = deepcopy(template)
    ctx = payload(req)
    for k in ("advisory_discourse_terms", "advisory_scene_observations",
              "glossary_characters", "glossary_terms", "operator_translation_examples",
              "context_before", "context_after"):
        ctx[k] = []
    ctx["series_notes"] = None
    ctx["caption_context"] = None
    ctx["target_utterances"] = [row]
    ctx["recording_context"] = {"representation": "bilingual", "coverage": "complete",
        "total_occurrences": 1, "included_occurrences": 1,
        "columns": ["id", "speaker", "start", "end", "source", "provisional_english"],
        "dialogue": [[uid, "S01", 0.0, 2.0, source, "The doctor called the nurse."]]}
    # Keep identical schema except synthetic target cardinality and identity.
    reviews = req["schema"]["properties"]["reviews"]
    reviews["minItems"] = reviews["maxItems"] = 1
    reviews["items"]["properties"]["utterance_id"]["enum"] = [uid]
    correct = with_payload(req, ctx)
    ctx["recording_context"]["dialogue"][0][-1] = "The nurse called the doctor."
    incorrect = with_payload(req, ctx)
    isolated = isolate(incorrect)
    require(isolated == isolate(correct), "isolation failed synthetic intervention")
    # Deliberately wrong, explicitly constructed recognition hypothesis.
    # Not represented as an actual crop/receipt or independent observation.
    misleading = add_evidence(isolated, [{
        "candidate_occurrence_id": uid, "canonical_interval": [0., 2.],
        "observation_interval": [0., 2.], "recognition_text": alternate,
        "recognizer_family": "synthetic_control",
        "authority": "constructed_unadmitted_hypothesis", "source_language": language,
    }])
    return {"id": "S-" + language, "groups": {"g01": [uid]}, "source": row,
            "arms": {"correct_mt": correct, "incorrect_mt": incorrect,
                     "isolated": isolated, "isolated_misleading": misleading}}


def build_plan(a_path, ce_path, head):
    a = read_archive(a_path, ARCHIVE)
    ce = read_archive(ce_path, CE)
    batches = []
    for case in "ABCDE":
        if case in "ABC":
            prefix = "inventory/" + case + "/"
            cp = decode(a[prefix + "checkpoint.original.json"])
            contract = decode(a[prefix + "selected.original.json"])
        else:
            prefix = PREFIX[case]
            cp = decode(ce[prefix + "translation-review.checkpoint.json"])
            contract = decode(ce[prefix + "translated.contract.json"])
        inventory(contract, cp)
        for ordinal, (base, wrapped) in enumerate(cp["records"].items(), 1):
            bid = f"{case}-{ordinal:02d}"
            if bid not in BATCHES:
                continue
            by_stage = {}
            for ident, r in wrapped["record"]["requests"].items():
                require(digest(r) == ident and r["stage"] not in by_stage,
                        "unexpected retained request")
                by_stage[r["stage"]] = (ident, r)
            require(set(by_stage) == {"proposal", "comparison"},
                    "not a clean initial comparison batch")
            pi, p = by_stage["proposal"]
            ci, c = by_stage["comparison"]
            groups, primary = groups_for(p, c)
            control = v24(c, case in "DE")
            original = request(p)
            pdata = payload(original)
            ctx = pdata["recording_context"]
            require(ctx["coverage"] == "complete" and
                    ctx["columns"][-2:] == ["source", "provisional_english"],
                    "wrong source context")
            by_id = {r[0]: r for r in ctx["dialogue"]}
            for row in pdata["target_utterances"]:
                uid = row["utterance_id"]
                require(by_id[uid][-2:] == [row["source_text"], primary[uid]],
                        "historical primary/source mismatch")
            evidence = retained(ce, case, contract, EVIDENCE[bid]) if bid in EVIDENCE else []
            irrelevant = retained(ce, case, contract, IRRELEVANT) if bid == "E-01" else []
            require(all(r["candidate_occurrence_id"] in primary for r in evidence)
                    and all(r["candidate_occurrence_id"] not in primary for r in irrelevant),
                    "evidence scope mismatch")
            batches.append({"id": bid, "case": case, "base": base, "proposal_id": pi,
                            "comparison_id": ci, "proposal": original, "comparison": control,
                            "groups": groups, "primary": primary,
                            "evidence": evidence, "irrelevant": irrelevant})
    require(tuple(b["id"] for b in batches) == BATCHES, "frozen batch order/coverage")
    # Synthetic probes use native system/schema from matching language.
    synthetic_cases = [synthetic(next(b["proposal"] for b in batches if b["id"] == bid), lang)
                       for bid, lang in (("D-01", "zh"), ("E-01", "ja"))]
    count = sum(len(natural_arms(b)) for b in batches)
    require(sum(len(b["primary"]) for b in batches) == 94
            and sum(len(b["groups"]) for b in batches) == 76
            and sum(len(execution.comparison_ownership(payload(b["comparison"]),
                    b["comparison"]["schema"])[0]) for b in batches) == 64
            and sum(len(b["evidence"]) for b in batches) == 10
            and sum(len(b["irrelevant"]) for b in batches) == 1,
            "unexpected frozen occurrence/owner/evidence coverage")
    require(count == 27 and sum(len(s["arms"]) for s in synthetic_cases) == 8,
            "unexpected campaign size")
    return {"schema": "issue56-information-v1", "head": head, "baseline": BASE,
            "archive_a": ARCHIVE, "archive_ce": CE, "batches": batches,
            "synthetic": synthetic_cases, "natural_proposal_slots": count,
            "call_ceiling": 2 * count + 8}


def execute(client, root, plan):
    for i, batch in enumerate(plan["batches"]):
        directory = root / batch["id"]
        directory.mkdir(exist_ok=True, mode=0o700)
        arms = list(natural_arms(batch).items())
        for arm, req in (arms if i % 2 == 0 else arms[::-1]):
            generated = call(client, directory, arm + "-proposal", req,
                             lambda r, q=req: proposal_parser(r, batch, q))
            if generated is None:
                continue
            comp, aliases = comparison_for(batch, generated, arm)
            call(client, directory, arm + "-comparison", comp,
                 lambda r, a=aliases: execution.keyed_decisions(r, a))
    for case in plan["synthetic"]:
        directory = root / case["id"]
        directory.mkdir(exist_ok=True, mode=0o700)
        arms = list(case["arms"].items())
        for arm, req in (arms if case["id"] == "S-zh" else arms[::-1]):
            call(client, directory, arm + "-proposal", req,
                 lambda r, q=req: proposal_parser(r, case, q))


def summarize(root, plan, dest):
    expected = set()
    totals, worksheet, mapping, receipts = {}, [], {}, []
    def inspect(case, arm, phase, req, parser, *, prerequisite_missing=False):
        stem = arm + "-" + phase
        folder = root / case
        path, marker = folder / (stem + ".json"), folder / (stem + ".started.json")
        expected.update((path, marker))
        if req is None:
            require(not path.exists() and not marker.exists(), "ineligible receipt")
            status, decoded = ("blocked_by_proposal" if prerequisite_missing else "not_eligible"), None
        else:
            identity = sha(encoded(req))
            if marker.exists():
                require(decode(marker.read_bytes()) == {"request_sha256": identity,
                        "request": req}, "started marker mismatch")
            decoded = None
            if path.exists():
                value = decode(path.read_bytes())
                require(marker.exists() and value["request_sha256"] == identity
                        and value["request"] == req, "receipt identity mismatch")
                status = value["status"]
                require(status in ("decoded", "invalid_response", "transport_or_lifecycle_failure"),
                        "unknown receipt status")
                if status == "decoded":
                    decoded = parser(value["response"])
                    require(decoded == value["decoded"], "decoded projection mismatch")
                stat = totals.setdefault(arm + "/" + phase, {"statuses": {},
                    "elapsed_s": 0., "native_attempts": 0, "usage": {}, "missing": {}})
                stat["elapsed_s"] += value["elapsed_s"]
                for attempt in value.get("response", {}).get(
                        "_client_request_diagnostics", {}).get("completion_attempts", []):
                    stat["native_attempts"] += 1
                    usage = attempt.get("usage") or {}
                    fields = {k: usage.get(k) for k in ("input_tokens", "cache_read_input_tokens",
                              "cache_creation_input_tokens", "output_tokens")}
                    fields["thinking_tokens"] = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
                    for k, v in fields.items():
                        bucket = "usage" if type(v) is int and v >= 0 else "missing"
                        stat[bucket][k] = stat[bucket].get(k, 0) + (v if bucket == "usage" else 1)
            else:
                status = "ambiguous_started" if marker.exists() else "not_run"
        stat = totals.setdefault(arm + "/" + phase, {"statuses": {},
            "elapsed_s": 0., "native_attempts": 0, "usage": {}, "missing": {}})
        stat["statuses"][status] = stat["statuses"].get(status, 0) + 1
        receipts.append({"case": case, "arm": arm, "phase": phase, "status": status,
                         "started_marker": marker.exists(),
                         "request_sha256": sha(encoded(req)) if req is not None else None,
                         "decoded": decoded})
        return decoded

    def assess(case, groups, source, primary, candidates, evidence, historical=None):
        for owner, members in groups.items():
            uid = case + "/" + owner
            variants = {k: [texts[m] for m in members] for k, texts in candidates.items()}
            if primary:
                variants["primary"] = [primary[m] for m in members]
            if historical:
                variants["historical_proposal"] = [historical[m] for m in members]
            unique = sorted({tuple(v) for v in variants.values()},
                            key=lambda v: sha(encoded([uid, v])))
            options = {f"option_{i+1}": list(v) for i, v in enumerate(unique)}
            mapping[uid] = {k: next(key for key, v in options.items() if v == texts)
                            for k, texts in variants.items()}
            worksheet.append({"owner": uid, "members": members,
                "source": [source[m] for m in members], "options": options,
                "retained_hypotheses": [v for v in evidence if v["candidate_occurrence_id"] in members],
                "context_locator": case})
    for batch in plan["batches"]:
        arms = natural_arms(batch)
        candidates = {}
        for arm in ARM_ORDER:
            req = arms.get(arm)
            generated = inspect(batch["id"], arm, "proposal", req,
                                lambda r, q=req: proposal_parser(r, batch, q))
            comp, aliases = (comparison_for(batch, generated, arm) if generated is not None
                             else (None, None))
            inspect(batch["id"], arm, "comparison", comp,
                    lambda r, a=aliases: execution.keyed_decisions(r, a),
                    prerequisite_missing=req is not None and generated is None)
            if generated is not None:
                candidates[arm] = generated
        _, old_rows, _ = execution.comparison_ownership(payload(batch["comparison"]),
                                                      batch["comparison"]["schema"])
        assess(batch["id"], batch["groups"],
               {r["utterance_id"]: r for r in payload(batch["proposal"])["target_utterances"]},
               batch["primary"], candidates, batch["evidence"],
               {r["utterance_id"]: r["proposed_translation"] for r in old_rows})
    for case in plan["synthetic"]:
        candidates = {}
        for arm, req in case["arms"].items():
            generated = inspect(case["id"], arm, "proposal", req,
                                lambda r, q=req: proposal_parser(r, case, q))
            if generated is not None:
                candidates[arm] = generated
        assess(case["id"], case["groups"], {case["source"]["utterance_id"]: case["source"]},
               None, candidates, [])
    actual = {p for case in [b["id"] for b in plan["batches"]] +
              [s["id"] for s in plan["synthetic"]] for p in (root / case).glob("*.json")}
    require(actual <= expected, "unexpected receipt files")
    dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    put(dest / "counts.json", {"by_arm_phase": totals,
        "statuses": dict(Counter(r["status"] for r in receipts)),
        "attempted_markers": sum(r["started_marker"] for r in receipts),
        "native_attempts_reported": sum(s["native_attempts"] for s in totals.values()),
        "natural_occurrences": sum(len(b["primary"]) for b in plan["batches"]),
        "natural_assessment_owners": sum(len(b["groups"]) for b in plan["batches"]),
        "natural_comparison_owners_per_core_arm": sum(len(
            execution.comparison_ownership(payload(b["comparison"]), b["comparison"]["schema"])[0])
            for b in plan["batches"]),
        "worksheet_owners": len(worksheet), "semantic_disposition": "not_evaluated"})
    put(dest / "receipts.private.json", receipts)
    put(dest / "worksheet.private.json", worksheet)
    put(dest / "mapping.private.json", mapping)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "summarize"])
    for name in ("archive-a", "archive-ce", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    root = Path(git("rev-parse", "--show-toplevel")).resolve()
    require(git("rev-parse", "HEAD") == args.expected_commit
            and not git("status", "--porcelain", "--untracked-files=no")
            and not args.output.resolve().is_relative_to(root), "wrong checkout/private path")
    plan = build_plan(args.archive_a, args.archive_ce, args.expected_commit)
    data = encoded(plan)
    if args.mode == "prepare":
        args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
        put(args.output / "plan.private.json", plan)
        print(json.dumps({"plan_sha256": sha(data), "batches": len(plan["batches"]),
            "natural_occurrences": sum(len(b["primary"]) for b in plan["batches"]),
            "natural_owners": sum(len(b["groups"]) for b in plan["batches"]),
            "natural_proposal_slots": plan["natural_proposal_slots"],
            "call_ceiling": plan["call_ceiling"]}))
        return
    require(args.plan_sha256 == sha(data) and (args.output / "plan.private.json").read_bytes() == data
            and args.output.is_dir() and not args.output.is_symlink()
            and args.output.stat().st_mode & 0o077 == 0, "unsealed/nonprivate plan")
    if args.mode == "summarize":
        require(args.summary_output is not None and
                not args.summary_output.resolve().is_relative_to(root), "private summary path")
        summarize(args.output, plan, args.summary_output)
        return
    require(args.resources is not None and sha(args.resources.read_bytes()) == CONFIG,
            "resource configuration changed")
    resource = load_model_resources(args.resources).resolve("translation_review")
    require(resource.fingerprint() == RESOURCE and
            (resource.name, resource.adapter, resource.endpoint, resource.model) ==
            ("text_local", "openai_chat", "http://127.0.0.1:8001/v1", "chat"),
            "resource identity changed")
    manager = ModelLifecycle()
    service = manager.services.get(resource.name)
    require(service is not None and service.unit == "nemovox-text-review.service"
            and service.stop_after_stage and manager.inspect(resource)["state"] == "startable",
            "require idle verified owned review service")
    with managed_text_client(manager, resource, timeout_s=180., reasoning_effort="xhigh",
                             wire_protocol="ninfer_messages") as client:
        execute(client, args.output, plan)


if __name__ == "__main__":
    main()
