#!/usr/bin/env python3
"""Issue 60: interpretation-first, development-only matched evaluation."""
from __future__ import annotations

import argparse
from copy import copy, deepcopy
import json
import os
from pathlib import Path
import random

from scripts import issue60_capability_ceiling as c
from scripts import issue60_phase0_calibration as p
from scripts import issue60_policy_screen as s
from nvidia_transcribe import review_execution
from nvidia_transcribe.refinement import load_glossary

PRIOR = "f545f3986532e0781290bbb8f4c06b5caf239b0d"
ASSESSMENT_SHA = "2035cc0af4378bbaeb5144d96c458b98e34817e5f6261673148364c5cfc05bab"
MAPPING_SHA = "78b33743f38c5fadb8cf05fbeec0f0eecd694e35ae0f7a26a6f7d2cf68a03509"
SEED = 601205

# Newly authored source-text controls. Neither natural-media holdout nor evidence
# of generalization to ASR noise. Labels never enter a request.
NOVEL = (
    ("FR-IF-01", "fr", [
        ("Tu as enfin obtenu le poste ?", "Did you finally get the job?"),
        ("Oui, j'ai décroché le poste.", "Yes, I hung up the job.")],
     "Yes, I landed the job."),
    ("FR-IF-02", "fr", [
        ("Il viendra peut-être demain.", "He may come tomorrow."),
        ("On ne sait pas encore.", "We don't know yet.")],
     "He definitely won't come."),
    ("JA-IF-01", "ja", [
        ("昨日貸した本、返してくれる？", "Can you return the book I lent you yesterday?"),
        ("あれならもう机に置いたよ。", "If that, I already put it on the desk.")],
     "I already left it on the desk."),
    ("JA-IF-02", "ja", [
        ("どうする？", "What should we do?"),
        ("もういい。", "That's enough.")],
     "I've forgiven you."),
    ("ZH-IF-01", "zh", [
        ("你怎么没去参加会议？", "Why didn't you attend the meeting?"),
        ("路上堵车，我没赶上。", "There was traffic; I didn't catch up.")],
     "I got stuck in traffic and missed it."),
    ("ZH-IF-02", "zh", [
        ("钥匙在哪儿？", "Where is the key?"),
        ("他可能拿走了。", "He may have taken it.")],
     "He stole it."),
)

HYPOTHESIS_SYSTEM = (
    "Interpret the source-language dialogue, not an English subtitle. Use the complete "
    "supplied source dialogue, local source rows and their chronology. Resolve referents, "
    "speaker intent, discourse callbacks, polarity, factual relationships and idioms only "
    "where the source supports them. For each owned key give one concise plausible semantic "
    "reading h1 and a genuinely plausible competing reading h2 if one exists (otherwise "
    "empty string). Do not manufacture ambiguity. Describe consequential uncertainty "
    "concisely. Cite supplied source row IDs, not invented observations. Read-only rows "
    "provide context, not additional owners. Adjacent speakers are unknown. ASR and "
    "context are fallible; do not infer unheard words or new timing. Output meanings, "
    "not polished subtitle alternatives. Return exactly the requested keys."
)
ADJUDICATE_SYSTEM = (
    "Independently adjudicate the proposed semantic hypotheses against the original "
    "source dialogue and chronology. The hypotheses are fallible model interpretations, "
    "NOT source observations. Select h1 or h2 only if supported by the source; otherwise "
    "select unresolved. Do not force a choice when a material referent, action, polarity "
    "or causal relationship is underdetermined, or neither hypothesis is adequate. Cite "
    "actual source row IDs and a concise specific evidential reason. No new source words, "
    "speaker, timing or observation; do not generate English subtitle alternatives. "
    "Return exactly the requested keys."
)
COMPARE_APPEND = (
    " INTERPRETATION-FIRST ADVISORY: the supplied source_interpretation_advisory "
    "was produced without access to the English alternatives. It is fallible and does "
    "not add source facts or authorize an edit. Check the original source and actual "
    "observations yourself. Compare communicative meaning, including idiom, referents, "
    "polarity and narrative relations, not lexical resemblance. If the advisory is "
    "wrong, incomplete or unresolved, do not treat it as authority. Retain the exact "
    "existing choice, allocation and response contract."
)
REALIZE_APPEND = (
    " INTERPRETATION-FIRST REALIZATION: use the supplied source_interpretation_advisory "
    "only as a fallible interpretation of the original source. Express supported "
    "communicative meaning in natural concise English subtitles; avoid word-for-word "
    "calques. Do not invent specific meaning or facts to resolve ambiguity. Do not "
    "move content between occurrences, alter speakers/timing, or treat an advisory "
    "as an acoustic observation. Follow the existing proposal response contract. "
    "Unresolved owners will retain primary MT in this experimental policy."
)


def unit_id(unit):
    return unit["id"] if "id" in unit else unit["label"]["id"]


def aliases_for(case):
    if case["kind"] == "proposal":
        return review_execution.keyed_schema([u["owner"] for u in case["units"]])[0]
    aliases, _, members = review_execution.comparison_ownership(c.payload(case), case["schema"])
    p.check(aliases == case["aliases"] and all(len(x) == 1 for x in members.values()),
            "singleton_source_ownership")
    return aliases


def source_only(case):
    """Positive allowlist: no target/neighbor MT, proposal, glossary judgments or labels."""
    data = c.payload(case)
    aliases = aliases_for(case)
    rc = data.get("recording_context")
    dialogue = []
    if rc is not None:
        p.check(rc["columns"] == c.COLS, "source_only_bilingual_geometry")
        dialogue = [list(row[:5]) for row in rc["dialogue"]]
    raw = (data["target_utterances"] if case["kind"] == "proposal" else
           review_execution.comparison_ownership(data, case["schema"])[1])
    row_ids = set()
    rows = []
    for row in [*data.get("context_before", []), *raw, *data.get("context_after", [])]:
        uid = row["utterance_id"]
        if uid in row_ids:
            continue
        row_ids.add(uid)
        rows.append({"id": uid, "source": row["source_text"], "speaker": row.get("speaker"),
                     "start": row.get("start"), "end": row.get("end")})
    p.check(set(aliases.values()) <= row_ids, "source_only_owner_presence")
    p.check(len({row[0] for row in dialogue}) == len(dialogue), "source_dialogue_unique")
    return {"source_language": case["language"], "owned_keys": aliases,
            "recording_context": {"columns": c.COLS[:5], "dialogue": dialogue,
                                  "coverage": rc.get("coverage") if rc else "local_only"},
            "local_source_rows": rows}


def object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def stage_schema(aliases, stage):
    string = {"type": "string"}
    support = {"type": "array", "items": string}
    fields = ({"h1": string, "h2": string, "uncertainty": string, "support_ids": support}
              if stage == "hypotheses" else
              {"choice": {"type": "string", "enum": ["h1", "h2", "unresolved"]},
               "reason": string, "support_ids": support})
    return object_schema({stage: object_schema({key: object_schema(fields) for key in aliases})})


def source_case(case, stage, hypotheses=None):
    data = source_only(case)
    if stage == "adjudications":
        p.check(hypotheses is not None and set(hypotheses) == set(data["owned_keys"]),
                "exact_hypothesis_coverage")
        data["hypotheses"] = hypotheses
    else:
        p.check(stage == "hypotheses" and hypotheses is None, "source_stage")
    return {"id": case["id"], "kind": "source_interpretation", "language": case["language"],
            "messages": [{"role": "system", "content": HYPOTHESIS_SYSTEM if stage == "hypotheses"
                          else ADJUDICATE_SYSTEM},
                         {"role": "user", "content": json.dumps(data, ensure_ascii=False,
                                                               separators=(",", ":"))}],
            "schema": stage_schema(data["owned_keys"], stage), "source_stage": stage}


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_interpretation_key")
        result[key] = value
    return result


def interpretation_projection(case, response, v24, glossary):
    del v24, glossary
    stage = case["source_stage"]
    choice = (response.get("choices") or [{}])[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("incomplete_interpretation")
    parsed = json.loads(choice["message"]["content"], object_pairs_hook=unique_pairs)
    data = c.payload(case)
    if not isinstance(parsed, dict) or set(parsed) != {stage}:
        raise ValueError("interpretation_envelope")
    items = parsed[stage]
    if not isinstance(items, dict) or set(items) != set(data["owned_keys"]):
        raise ValueError("interpretation_owner_coverage")
    allowed = {row[0] for row in data["recording_context"]["dialogue"]}
    allowed.update(row["id"] for row in data["local_source_rows"])
    for key, item in items.items():
        fields = ({"h1", "h2", "uncertainty", "support_ids"} if stage == "hypotheses"
                  else {"choice", "reason", "support_ids"})
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("interpretation_fields")
        for field in fields - {"support_ids"}:
            if not isinstance(item[field], str) or len(item[field]) > 2000:
                raise ValueError("interpretation_text")
        ids = item["support_ids"]
        if (not isinstance(ids, list) or any(not isinstance(x, str) for x in ids)
                or len(ids) != len(set(ids)) or not set(ids) <= allowed):
            raise ValueError("interpretation_evidence_id")
        if stage == "hypotheses":
            if (not item["h1"].strip() or
                    item["h1"].strip() == item["h2"].strip()):
                raise ValueError("interpretation_hypotheses")
        else:
            selected = item["choice"]
            if (selected not in ("h1", "h2", "unresolved") or not item["reason"].strip()
                    or (selected != "unresolved" and
                        (not ids or not data["hypotheses"][key][selected].strip()))):
                raise ValueError("interpretation_adjudication")
    return items


def advisory(source_request, hypotheses, adjudications):
    return {owner: {"disposition": adjudications[key]["choice"],
                    "meaning": (None if adjudications[key]["choice"] == "unresolved" else
                                hypotheses[key][adjudications[key]["choice"]]),
                    "uncertainty": hypotheses[key]["uncertainty"],
                    "support_ids": adjudications[key]["support_ids"],
                    "reason": adjudications[key]["reason"]}
            for key, owner in c.payload(source_request)["owned_keys"].items()}


def augmented(case, interpretations, purpose):
    result = deepcopy(case)
    data = c.payload(result)
    owners = aliases_for(case).values()
    p.check(set(owners) <= set(interpretations), "advisory_owner_binding")
    p.check("source_interpretation_advisory" not in data, "single_advisory")
    data["source_interpretation_advisory"] = {owner: interpretations[owner] for owner in owners}
    result["messages"][-1]["content"] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    result["messages"][0]["content"] += COMPARE_APPEND if purpose == "compare" else REALIZE_APPEND
    return result


def normalize_frozen(case):
    result = deepcopy(case)
    for unit in result["units"]:
        unit["id"] = unit_id(unit)
    return result


def admitted(row):
    return (row is not None and row["result"].get("valid") is True
            and row["result"].get("native", {}).get("status") == "VERIFIED")


def json_value(value):
    """Compare the durable JSON representation, including tuple-to-list encoding."""
    return json.loads(json.dumps(value, ensure_ascii=False))


def retained_plan(args, v24):
    """Rebuild the previous freeze, then bind the already unblinded option mapping."""
    root = args.prior_root
    old_args = copy(args)
    old_args.expected_head = PRIOR
    old_freeze = root / "freeze/capability-freeze-private.json"
    old = p.read(old_freeze)
    old_args.high_budget = old["high_budget"]
    p.check(old["head"] == PRIOR and json_value(c.freeze(old_args, v24)) == old,
            "reconstructed_capability_freeze")
    result_dir = root / "results"
    execution = p.read(result_dir / "execution-plan.json")
    p.check(execution["head"] == PRIOR and execution["freeze_sha256"] == p.sha_file(old_freeze),
            "prior_execution_freeze")
    a_path = result_dir / "capability-assessment-private.json"
    m_path = result_dir / "capability-mapping-local-only.json"
    p.check(p.sha_file(a_path) == ASSESSMENT_SHA and p.sha_file(m_path) == MAPPING_SHA,
            "sealed_unblinding_identity")
    assessed, mapping = p.read(a_path), p.read(m_path)
    p.check(mapping["assessment_sha256"] == ASSESSMENT_SHA, "mapping_assessment_binding")
    texts = {}
    views = {}
    for view in assessed["rows"]:
        key = (view["track"], view["evidence_context"], view["id"])
        p.check(key not in views, "unique_assessment_view")
        views[key] = view
        for option in view["alternatives"]:
            k = (*key, option["option"])
            p.check(k not in texts, "unique_assessment_option")
            texts[k] = p.sha_text(option["english"])
    p.check(len(texts) == 458, "sealed_option_count")
    mapped = set()
    for row in mapping["mapping"]:
        if row["status"] == "present":
            key = (row["track"], row["evidence_context"], row["id"], row["option"])
            p.check(texts[key] == row["sha256"], "sealed_option_text_hash")
            mapped.add((row["track"], row["evidence_context"], row["id"], row["identity"],
                        row["role"], row["sha256"]))
    prior = p.read(result_dir / "capability-results-private.json")
    attempts = {row["call_dir"]: row for row in prior["attempts"]}
    p.check(len(attempts) == len(prior["attempts"]), "unique_prior_attempts")
    bank_index = {(row["request"], row["context_id"], row["level"]): row["call_dir"]
                  for row in prior["banks"]}
    p.check(len(bank_index) == len(prior["banks"]), "unique_prior_banks")
    groups = []
    for case in old["proposals"]:
        expanded, exercised = c.expand(case, old["adjacent"])
        actual, context = (expanded, "C1") if exercised else (case, "C0")
        bank_id = bank_index[(case["id"], context, "L")]
        row = attempts[bank_id]
        p.check(row["request"] == case["id"] and row["stage"] == "proposal"
                and row["context"] == context and row["level"] == "L"
                and not row["repeat"] and not row["escalated"], "retained_low_bank")
        p.check(p.read(result_dir / bank_id / "result-private.json") == row["result"],
                "retained_call_binding")
        bank = row["result"]
        if admitted(row):
            for decision in bank["decisions"]:
                k = ("generated", context, decision["id"], bank_id, "proposal",
                     decision["proposal_sha256"])
                p.check(k in mapped, "retained_bank_sealed_option")
            comp, units = c.make_integrated(actual, bank, old["comparator_system"],
                                            old["source_entries"][case["language"]], v24)
        else:
            comp, units = None, actual["units"]
        groups.append({"case": actual, "context": context, "bank": bank_id,
                       "bank_valid": admitted(row), "comparison": comp, "units": units})
    frozen = []
    for case in old["comparison"]["cases"]:
        expanded, exercised = c.expand(case, old["adjacent"])
        actual, context = (expanded, "C1") if exercised else (case, "C0")
        # Reauthenticate the expanded frozen alternatives against the prior sealed view.
        if exercised:
            for unit in actual["units"]:
                view = views[("frozen", "C1", unit_id(unit))]
                hashes = {p.sha_text(x["english"]) for x in view["alternatives"]}
                p.check({p.sha_text(unit["row"]["machine_translated_text"]),
                         p.sha_text(unit["proposal"].strip())} <= hashes,
                        "retained_frozen_pair")
        frozen.append({"case": normalize_frozen(actual), "context": context, "track": "frozen"})
    for spec in NOVEL:
        case = normalize_frozen(p.authored_case(v24, spec))
        # The reused authored-case helper installs a positive-control label.
        # New controls include negative/ambiguous cases; never inherit that grade.
        for unit in case["units"]:
            unit.pop("label", None)
        frozen.append({"case": case, "context": "C0", "track": "novel"})
    return {"schema": "issue60-interpretation-first-plan/v1", "head": args.expected_head,
            "prior": PRIOR, "prior_freeze_sha256": p.sha_file(old_freeze),
            "prior_results_sha256": p.sha_file(result_dir / "capability-results-private.json"),
            "prior_runtime": p.read(result_dir / "lifecycle.json")["runtime"],
            "high_budget": old["high_budget"], "frozen": frozen, "groups": groups,
            "source_entries": old["source_entries"], "comparator_system": old["comparator_system"],
            "assessment_sha256": ASSESSMENT_SHA, "mapping_sha256": MAPPING_SHA}


def select(case, response, v24, glossary):
    # Same glossary authority as the frozen Phase 0 projector.
    return c.selection(case, response, v24,
                       load_glossary(None) if case["kind"] == "authored" else glossary)


def unchanged(units):
    return [{"id": unit_id(u), "selected": "original", "raw_choice": "unchanged",
             "selected_sha256": p.sha_text(u["row"]["machine_translated_text"]),
             "guard_status": "unchanged"} for u in units]


def preserve_unresolved(decisions, units, interpretations):
    """Policy projection separate from raw model and existing guard receipts."""
    by_id = {unit_id(u): u for u in units}
    result = []
    for decision in decisions:
        unit = by_id[decision["id"]]
        if interpretations[unit["owner"]]["disposition"] == "unresolved":
            result.append({**decision, "policy_selected": "original",
                           "policy_selected_sha256": p.sha_text(unit["row"]["machine_translated_text"]),
                           "policy_disposition": "unresolved_preserve_primary"})
        else:
            result.append({**decision, "policy_selected": decision["selected"],
                           "policy_selected_sha256": decision["selected_sha256"],
                           "policy_disposition": "existing_guard"})
    return result


def assessment_context(case):
    """Independent assessment context, not a model input or admitted source fact."""
    data = c.payload(case)
    fields = ("utterance_id", "speaker", "start", "end", "source_text",
              "source_quality_status", "source_caption_evidence",
              "source_semantic_resolution", "accepted_source_context",
              "unresolved_source_evidence", "native_dialogue")

    def clean(row):
        return {k: v for k, v in row.items() if k in fields}

    targets = (data["target_utterances"] if case["kind"] == "proposal" else
               review_execution.comparison_ownership(data, case["schema"])[1])
    return {"target_rows": [clean(row) for row in targets],
            "context_before": [clean(row) for row in data.get("context_before", [])],
            "context_after": [clean(row) for row in data.get("context_after", [])],
            "advisory_scene_observations": data.get("advisory_scene_observations", []),
            "caption_context": data.get("caption_context"),
            "supplementary_observations": [
                {k: v for k, v in obs.items() if k not in
                 ("reason", "question", "provider", "model_receipt", "reasoning")}
                for obs in data.get("supplementary_observations", [])],
            "available_caption_literals": [
                {"id": item["id"], "alternatives": [
                    {k: v for k, v in cap.items() if k != "cited_by_proposal"}
                    for cap in item["alternatives"]]}
                for item in data.get("caption_alternatives", [])],
            "authority": "Fallible retained observations/advisories; not additional source truth."}


class Experiment:
    def __init__(self, campaign, plan, out):
        self.campaign, self.plan, self.out = campaign, plan, out
        self.records = []
        self.views = {}
        self.links = []

    def call(self, case, label, level, stage="integrated", projector=None):
        row = self.campaign.call(stage, case, label, level, projector=projector)
        return row

    def add(self, case, track, context, unit, kind, text, role, identity):
        if not isinstance(text, str) or not text.strip():
            return
        key = (track, context, unit_id(unit))
        if key not in self.views:
            self.views[key] = {"track": track, "context": context, "id": unit_id(unit),
                               "language": case["language"], "source": unit["row"]["source_text"],
                               "source_view": source_only(case),
                               "retained_assessment_context": assessment_context(case),
                               "english": {}, "meaning": {}}
        self.views[key][kind].setdefault(text, []).append({"role": role, "identity": identity})

    def interpret(self, case, track, context, level):
        hcase = source_case(case, "hypotheses")
        h = self.call(hcase, track + "-hypotheses-" + context, level, "proposal",
                      interpretation_projection)
        if not admitted(h):
            return None, h, None
        hypotheses = h["result"]["decisions"]
        for u in case["units"]:
            key = next(k for k, owner in c.payload(hcase)["owned_keys"].items() if owner == u["owner"])
            for field in ("h1", "h2"):
                self.add(case, track, context, u, "meaning", hypotheses[key][field],
                         level + "-" + field, h["call_dir"])
        acase = source_case(case, "adjudications", hypotheses)
        a = self.call(acase, track + "-adjudicate-" + context, level, "integrated",
                      interpretation_projection)
        if not admitted(a):
            return None, h, a
        result = advisory(hcase, hypotheses, a["result"]["decisions"])
        for u in case["units"]:
            self.add(case, track, context, u, "meaning", result[u["owner"]]["meaning"],
                     level + "-adjudicated", a["call_dir"])
        return result, h, a

    def fixed_pair(self, comp, source, units, track, context, level, interp):
        for u in units:
            self.add(source, track, context, u, "english", u["row"]["machine_translated_text"],
                     "primary", "retained")
            self.add(source, track, context, u, "english", u["proposal"], "fixed_proposal", "retained")
        if comp is None:
            return {"direct": None, "treated": None, "no_distinct_pair": True,
                    "unchanged": unchanged(units)}
        # Counterbalance direct and treated after source-only adjudication;
        # never feed direct decisions into source interpretation.
        order = ["direct", "treated"]
        random.Random(SEED + sum(comp["id"].encode()) + (level == "H")).shuffle(order)
        result = {"direct": None, "treated": None}
        for arm in order:
            if arm == "treated" and interp is None:
                continue
            request = comp if arm == "direct" else augmented(comp, interp, "compare")
            result[arm] = self.call(request, track + "-" + arm + "-" + context, level,
                                    projector=select)
        return result

    def frozen(self, item, level):
        case, track, ctx = item["case"], item["track"], item["context"]
        interp, h, a = self.interpret(case, track, ctx, level)
        pair = self.fixed_pair(case, case, case["units"], track, ctx, level, interp)
        self.records.append({"track": track, "request": case["id"], "context": ctx, "level": level,
                             "hypotheses": h, "adjudication": a, "fixed_pair": pair})

    def generated(self, item, level, realize):
        case, ctx = item["case"], item["context"]
        for unit in case["units"]:
            self.add(case, "generated", ctx, unit, "english",
                     unit["row"]["machine_translated_text"], "primary", "retained")
        interp, h, a = self.interpret(case, "generated", ctx, level)
        pair = (self.fixed_pair(item["comparison"], case, item["units"], "generated", ctx, level, interp)
                if item["bank_valid"] else {"invalid_retained_bank": True})
        record = {"track": "generated", "request": case["id"], "context": ctx, "level": level,
                  "retained_bank": item["bank"], "hypotheses": h, "adjudication": a, "fixed_pair": pair,
                  "realizations": {}}
        self.records.append(record)
        if not realize:
            return
        order = ["direct", "treated"]
        random.Random(SEED + sum(case["id"].encode())).shuffle(order)
        for arm in order:
            if arm == "treated" and interp is None:
                record["realizations"][arm] = {"disposition": "invalid_interpretation"}
                continue
            request = case if arm == "direct" else augmented(case, interp, "realize")
            proposal = self.call(request, "realization-" + arm + "-" + ctx, level, "proposal")
            out = {"proposal": proposal, "disposition": "invalid_proposal"}
            record["realizations"][arm] = out
            if not admitted(proposal):
                continue
            comp, units = c.make_integrated(case, proposal["result"], self.plan["comparator_system"],
                                            self.plan["source_entries"][case["language"]], self.campaign.v24)
            for u in units:
                self.add(case, "generated", ctx, u, "english", u["row"]["machine_translated_text"],
                         "primary", "retained")
                self.add(case, "generated", ctx, u, "english", u["proposal"],
                         "realization-" + arm, proposal["call_dir"])
            if comp is None:
                decisions = unchanged(units)
                out["disposition"] = "no_distinct_pair"
            else:
                req = comp if arm == "direct" else augmented(comp, interp, "compare")
                comparison = self.call(req, "realized-compare-" + arm + "-" + ctx, level,
                                       projector=select)
                out["comparison"] = comparison
                if not admitted(comparison):
                    out["disposition"] = "invalid_comparison"
                    continue
                decisions = comparison["result"]["decisions"]
                out["disposition"] = "valid"
            out["guarded_decisions"] = decisions
            if arm == "treated":
                out["policy_decisions"] = preserve_unresolved(decisions, units, interp)

    def save(self):
        rng = random.Random(SEED + 1)
        output = []
        for key, view in sorted(self.views.items()):
            result = {k: v for k, v in view.items() if k not in ("english", "meaning")}
            for kind in ("english", "meaning"):
                choices = list(view[kind].items())
                rng.shuffle(choices)
                result[kind + "_options"] = []
                for i, (text, links) in enumerate(choices):
                    option = f"{kind[0].upper()}{i+1:02d}"
                    result[kind + "_options"].append({"option": option, "text": text})
                    self.links.extend({"track": key[0], "context": key[1], "id": key[2],
                                       "kind": kind, "option": option, "sha256": p.sha_text(text),
                                       **link} for link in links)
            output.append(result)
        path = self.out / "interpretation-assessment-private.json"
        p.write(path, {"schema": "issue60-interpretation-assessment/v1", "rows": output,
                       "limitations": "Text-only semantic interpretation; original fallible context, "
                                      "exposed natural cases and separate newly authored controls."})
        p.write(self.out / "interpretation-mapping-local-only.json",
                {"assessment_sha256": p.sha_file(path), "mapping": self.links,
                 "records": self.records})
        p.write(self.out / "interpretation-results-private.json",
                {"records": self.records, "attempts": self.campaign.receipts,
                 "runtime": self.campaign.runtime, "production_admission": False})


def run(args, plan, v24):
    out = args.output_dir
    out.mkdir(mode=0o700, exist_ok=False)
    args.high_budget = plan["high_budget"]
    p.check(args.high_budget + 16384 < args.context_limit <= 262144
            and 0 <= args.input_overhead_bound <= 32768
            and 600 <= args.timeout_s <= c.QWEN4["runtime_max_s"] - 1200,
            "interpretation_capacity")
    campaign = c.Campaign(args, out, v24, load_glossary(args.glossary))
    exp = Experiment(campaign, plan, out)
    jobs = [("frozen", item) for item in plan["frozen"]]
    jobs.extend(("generated", item) for item in plan["groups"])
    random.Random(SEED).shuffle(jobs)
    p.write(out / "execution-plan.json", {"head": args.expected_head, "plan_sha256": args.plan_sha256,
            "jobs": [{"track": track, "request": item["case"]["id"], "context": item["context"]}
                     for track, item in jobs], "high_witnesses": c.REPEAT_WITNESSES,
            "production_admission": False})
    try:
        for track, item in jobs:
            if track == "frozen":
                exp.frozen(item, "L")
            else:
                exp.generated(item, "L", True)
        # Two fixed historical witnesses; diagnostic only, no result-selected sweep.
        for track, witness in (("frozen", c.REPEAT_WITNESSES["frozen"]),
                               ("generated", c.REPEAT_WITNESSES["proposal"])):
            matches = [item for kind, item in jobs if kind == track and
                       any(unit_id(u) == witness for u in item["case"]["units"])]
            p.check(len(matches) == 1, "fixed_high_witness")
            if track == "frozen":
                exp.frozen(matches[0], "H")
            else:
                exp.generated(matches[0], "H", False)
    finally:
        try:
            campaign.close()
        finally:
            p.write(out / "lifecycle.json", {"runtime": campaign.runtime,
                    "prior_runtime_equal": campaign.runtime == plan["prior_runtime"],
                    "selected_stages": campaign.lifecycle.selected_stages})
            exp.save()
    p.authenticate_source(args.expected_head)
    print(json.dumps({"attempts": campaign.count,
                      "capacity_admitted": sum(r["capacity_admitted"] for r in campaign.receipts),
                      "records": len(exp.records), "production_admission": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run"))
    parser.add_argument("--expected-head", required=True)
    for name in ("prior-root", "labels", "semantic-join", "ordinary-root", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adjacent-manifest", type=Path)
    parser.add_argument("--glossary")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--context-limit", type=int)
    parser.add_argument("--input-overhead-bound", type=int, default=8192)
    parser.add_argument("--timeout-s", type=float, default=7200.)
    args = parser.parse_args()
    os.umask(0o077)
    p.authenticate_source(args.expected_head)
    v24 = p.load_v24()
    plan = retained_plan(args, v24)
    if args.mode == "freeze":
        args.output_dir.mkdir(mode=0o700, exist_ok=False)
        path = args.output_dir / "interpretation-plan-private.json"
        p.write(path, plan)
        print(json.dumps({"path": str(path), "sha256": p.sha_file(path),
                          "frozen_requests": len(plan["frozen"]), "groups": len(plan["groups"])}))
    else:
        p.check(all((args.plan, args.plan_sha256, args.resources, args.lifecycle, args.context_limit)),
                "required_interpretation_run_inputs")
        p.check(p.sha_file(args.plan) == args.plan_sha256 and p.read(args.plan) == json_value(plan),
                "exact_interpretation_plan")
        run(args, plan, v24)


if __name__ == "__main__":
    main()
