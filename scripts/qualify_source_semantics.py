"""Private #53 source-semantic hypothesis qualification.

All retained alternatives are actual authenticated prior generation inputs.
New diagnostic decisions never enter the production checkpoint or renderer.
One separately sealed fresh ordinary baseline may supply new fixed alternatives.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import time
from unittest.mock import patch

import httpx

from nvidia_transcribe import review_execution as ex, connected_units as cu
from nvidia_transcribe.connected_units import (native, uid, interval, hypothesis_text,
                                               _bound, _normalized, _TERMINAL)
from nvidia_transcribe.recording_context import digest, encode
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, ResourceLifecycleError, managed_text_client
from nvidia_transcribe.refinement import load_glossary
from scripts.evaluate_comparator_ownership import authenticate_source, read, sha, dump
from scripts import source_semantic_contract as sc

ARCHIVE_SHA = "44125886a07505eb9c42c2137cb94415e86bfb608837152d7201b0cd7516492d"
ARCHIVE_SIZE = 6047220
FREEZE_SHA = "630b32f5a91751b996b612b64563633389a31956c6fd852d364da66bc2d551e5"
OLD_HEAD = "81c64ae94a73bad067d3e7dab70e47b2b9bcac05"
OLD_TREE = "878058a3580c5f61599c30534f2ae2cedf886b77"
SCHEMA = "nemovox-source-semantic-qualification/v1"
SAMECALL = {"retained-modality", "retained-role", "novel-fr"}
PRIMARY_VISIBLE = {"retained-role", "retained-statues"}
COMPUTE_CONTROL = {"retained-role", "novel-fr"}
NOVEL = ("novel-fr", "novel-zh")
BINARY_CONTROL = {"retained-lexical", "retained-modality", "fresh-pair"}
# Constructed applicability intervention, not model-generated links.
FORCED_LINKS = {
    "novel-fr": {"d02": {"anchor_id": "syn-00", "target_id": "syn-04",
        "anchor_quote": "douille de la lampe", "target_quote": "douille",
        "relation": "lexical", "applicability": "The earlier mention identifies the kind of part."},
        "d03": {"anchor_id": "syn-01", "target_id": "syn-05",
        "anchor_quote": "clé est dans le tiroir", "target_quote": "clé soit encore dans le tiroir",
        "relation": "referent", "applicability": "Both refer to the same key and its location."}},
    "novel-zh": {"d02": {"anchor_id": "syn-00", "target_id": "syn-03",
        "anchor_quote": "令牌", "target_quote": "令牌", "relation": "lexical",
        "applicability": "The earlier seal identifies the entry credential."},
        "d04": {"anchor_id": "syn-01", "target_id": "syn-06",
        "anchor_quote": "交给李医师", "target_quote": "李医师收到药",
        "relation": "discourse", "applicability": "Both concern the direction of the medicine transfer."}}
}


class AuthorityError(RuntimeError):
    pass


def load_archive(path):
    if Path(path).stat().st_size != ARCHIVE_SIZE or sha(path) != ARCHIVE_SHA:
        raise ValueError("Retained archive identity mismatch")
    data = {}
    with tarfile.open(path, "r:gz") as t:
        for m in t.getmembers():
            name = PurePosixPath(m.name)
            if (not m.isfile() or name.is_absolute() or ".." in name.parts
                    or str(name) != m.name or m.name in data):
                raise ValueError("Unsafe or duplicate archive member")
            data[m.name] = t.extractfile(m).read()
    if len(data) != 418:
        raise ValueError("Retained member count mismatch")
    sums = {}
    for line in data["SHA256SUMS"].decode().splitlines():
        value, name = line.split("  ", 1)
        if name in sums or hashlib.sha256(data[name]).hexdigest() != value:
            raise ValueError("Retained checksum mismatch")
        sums[name] = value
    if set(sums) != set(data) - {"SHA256SUMS"}:
        raise ValueError("Retained checksum coverage mismatch")
    manifest = json.loads(data["MANIFEST.json"])
    if manifest["candidate_commit"] != OLD_HEAD or manifest["candidate_tree"] != OLD_TREE:
        raise ValueError("Retained manifest authority mismatch")
    files = manifest["files"]
    if set(files) != set(data) - {"MANIFEST.json", "SHA256SUMS"}:
        raise ValueError("Retained manifest coverage mismatch")
    for name, info in files.items():
        if info["bytes"] != len(data[name]) or info["sha256"] != sums[name]:
            raise ValueError("Retained manifest payload mismatch")
    if sums["frozen.json"] != FREEZE_SHA:
        raise ValueError("Retained freeze identity mismatch")
    return data


def decode_wire(entry, field):
    raw = bytes.fromhex(entry[field + "_hex"])
    if hashlib.sha256(raw).hexdigest() != entry[field + "_sha256"]:
        raise ValueError("Native entity digest mismatch")
    return json.loads(raw)


def response_choices(raw):
    finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
              "model_context_window_exceeded": "length"}[raw["stop_reason"]]
    return [{"finish_reason": finish, "message": {"role": "assistant",
             "content": "".join(b["text"] for b in raw["content"] if b["type"] == "text"),
             "reasoning_content": "".join(b["thinking"] for b in raw["content"] if b["type"] == "thinking")}}]


def match_request(body, req):
    return (body.get("system") == req["messages"][0]["content"]
            and body.get("messages") == req["messages"][1:]
            and (body.get("output_config") or {}).get("format") ==
            {"type": "json_schema", "schema": req["schema"]})


def witness(req, wire, response):
    matches = []
    for entry in wire:
        body = decode_wire(entry, "request")
        if entry.get("status") != 200 or not match_request(body, req):
            continue
        raw = decode_wire(entry, "response")
        if response_choices(raw) == response:
            matches.append(entry)
    if len(matches) != 1:
        raise ValueError("Expected unique actual request/response witness")
    return deepcopy(matches[0])


def checked_requests(cp, wire):
    result = {}
    for wrapped in cp["records"].values():
        state = wrapped["record"]
        if digest(state) != wrapped["sha256"]:
            raise ValueError("Checkpoint record digest mismatch")
        for key, req in state["requests"].items():
            if digest(req) != key or key in result:
                raise ValueError("Request digest or membership mismatch")
            if not req.get("response") or req.get("transport_error"):
                continue
            entry = witness(req, wire, req["response"])
            result[key] = {"request": deepcopy(req), "wire": entry}
    return result


def plain(req):
    return {k: deepcopy(req[k]) for k in ("messages", "schema")}


def ownership(req):
    return ex.comparison_ownership(json.loads(req["messages"][-1]["content"]), req["schema"])


def chosen_record(records, uid):
    matching = []
    for key, item in records.items():
        req = item["request"]
        if req["stage"] != "comparison":
            continue
        _, _, members = ownership(req)
        if any(uid in ids for ids in members.values()):
            matching.append((key, item))
    if len(matching) != 1:
        raise ValueError("Retained target lacks unique actual comparison")
    return matching[0]


def prior_anchors(contract, records, req):
    """Only actual earlier corrected singleton decisions, never current targets."""
    _, target_rows, _ = ownership(req)
    context = json.loads(req["messages"][-1]["content"])["recording_context"]
    order = [r[0] for r in context["dialogue"]]
    first = min(order.index(r["utterance_id"]) for r in target_rows)
    result = []
    for row in contract["utterances"]:
        uid = row["id"]
        if (uid not in order or order.index(uid) >= first
                or row.get("translation_review_status") != "corrected"):
            continue
        key = row.get("translation_review_comparison_request_sha256")
        proposal_key = row.get("translation_review_proposal_request_sha256")
        if key not in records or proposal_key not in records:
            raise ValueError("Prior selection missing authenticated request")
        item = records[key]
        actual = item["request"]
        aliases, rows, members = ownership(actual)
        # Existing atomic allocations need different receipt authority.
        if members.get(uid) != [uid]:
            continue
        decisions = ex.keyed_decisions({"choices": actual["response"]}, aliases)
        selected = next(r for r in rows if r["utterance_id"] == uid)
        if (decisions[uid]["choice"] != "proposal"
                or row["translated_text"] != selected["proposed_translation"]
                or row["machine_translated_text"] != selected["machine_translation"]
                or row["source_text"] != selected["source_text"]
                or row.get("translation_comparative_review") != decisions[uid]):
            raise ValueError("Prior exact selected allocation mismatch")
        result.append({"id": uid, "source": row["source_text"],
                       "primary": row["machine_translated_text"], "selected": row["translated_text"],
                       "receipt": {"basis": "actual_prior_comparative_selection",
                                   "comparison_request_sha256": key, "proposal_request_sha256": proposal_key,
                                   "comparison_response_sha256": item["wire"]["response_sha256"],
                                   "decision": decisions[uid]}})
    return result


def subset(req, maximum=4):
    """Predeclared first N owners, other original rows read-only.

    Diagnostic projection only; historical full-batch outcome is not an
    exact matched response to this smaller requested owner set.
    """
    p = json.loads(req["messages"][-1]["content"])
    aliases, _, _ = ownership(req)
    keys = req["schema"]["properties"]["decisions"]["required"][:maximum]
    new_aliases, schema = ex.keyed_schema([aliases[k] for k in keys])
    remap = {k: new for k, new in zip(keys, new_aliases, strict=True)}
    ordered = []
    for b in p["ordered_passage"]:
        if "key" not in b:
            ordered.append(b)
        elif b["key"] in remap:
            ordered.append({**b, "key": remap[b["key"]]})
        else:
            ordered.extend({"context_only": True, "row": r} for r in b["constituents"])
    p["ordered_passage"] = ordered
    result = plain(req)
    result["messages"][-1]["content"] = encode(p)
    result["schema"] = schema
    ownership(result)
    return result


def from_actual(label, req, wire, contract, records, *, exposure, max_owners=4):
    req_small = subset(req, max_owners)
    return sc.make_case(label, req_small, anchors=prior_anchors(contract, records, req_small),
                        exposure=exposure, historical={"request": plain(req), "response": req["response"],
                        "wire": wire, "subset_of_original": req_small != plain(req)})


def fixed_case(old, index, label, contract, records):
    c = old["fixed"][index]
    req = c["prior_binary_request"]
    history = c["historical"]["interleaved-simple"]
    wire = witness(req, history["wire"], history["response"])
    return sc.make_case(label, req, anchors=prior_anchors(contract, records, req),
                        historical={"request": req, "response": history["response"],
                                    "wire": wire, "subset_of_original": False})


def synthetic(language, source_rows, groups, anchors, label):
    """Original constructed text; no private/reference subtitles.
    Synthetic prior selections explicitly injected, not actual model evidence.
    """
    dialogue = [[f"syn-{i:02d}", speaker, 1+i*3, 3+i*3, source, primary]
                for i, (speaker, source, primary, proposal) in enumerate(source_rows)]
    rows = [{"utterance_id": r[0], "source_text": r[4], "machine_translation": r[5],
             "proposed_translation": source_rows[i][3], "speaker_id": r[1]}
            for i, r in enumerate(dialogue)]
    ids = [[rows[i]["utterance_id"] for i in g] for g in groups]
    owners = ["passage:" + ex.text_digest(json.dumps(g)) if len(g)>1 else g[0] for g in ids]
    aliases, schema = ex.keyed_schema(owners)
    owned = {i for g in groups for i in g}
    ordered = []
    for i, row in enumerate(rows):
        if i not in owned:
            ordered.append({"context_only": True, "row": row})
        elif any(i == g[0] for g in groups):
            j = next(j for j, g in enumerate(groups) if g[0] == i)
            ordered.append({"key": list(aliases)[j], "atomic": len(groups[j]) > 1,
                            "constituents": [rows[v] for v in groups[j]]})
    payload = {"source_language": language, "recording_context": {
        "representation": "bilingual", "coverage": "complete",
        "total_occurrences": len(rows), "included_occurrences": len(rows),
        "columns": ["id", "speaker", "start", "end", "source", "provisional_english"],
        "dialogue": dialogue}, "ordered_passage": ordered}
    request = {"messages": [{"role": "system", "content": "Constructed fixed alternatives."},
                            {"role": "user", "content": encode(payload)}], "schema": schema}
    prior = [{"id": rows[i]["utterance_id"], "source": rows[i]["source_text"],
              "primary": rows[i]["machine_translation"], "selected": text,
              "receipt": {"basis": "synthetic_injected_selection_not_model_evidence"}}
             for i, text in anchors]
    return sc.make_case(label, request, anchors=prior, synthetic=True,
                        exposure="novel_constructed_not_audio_evidence")


def novel_cases():
    fr = synthetic("fr", [
        ("S0", "La douille de la lampe est fendue.", "The shell of the lamp is cracked.", "The lamp socket is cracked."),
        ("S0", "La clé est dans le tiroir.", "The key is in the drawer.", "The key is in the cupboard."),
        ("S1", "On ne l'utilisera.", "We will use it immediately.", "We will use it"),
        ("S1", "Qu'après l'avoir remplacée.", "Before replacing it.", "only after replacing it."),
        ("S2", "Rapporte la douille au magasin.", "Take the shell back to the shop.", "Take the socket back to the shop."),
        ("S2", "Il se peut que la clé soit encore dans le tiroir.", "The key may still be in the drawer.", "The key is still in the cupboard."),
    ], [[2, 3], [4], [5]], [(0, "The lamp socket is cracked."), (1, "The key is in the cupboard.")], "novel-fr")
    zh = synthetic("zh", [
        ("S0", "那枚印是王府的令牌。", "That seal is a token of the royal residence.", "That seal is the prince's credential."),
        ("S0", "药已交给李医师。", "The medicine has been given to Doctor Li.", "Doctor Li gave away the medicine."),
        ("S1", "我想替姐姐取药。", "I want my sister to fetch medicine.", "I want to fetch medicine for my sister."),
        ("S1", "拿到令牌后才能进宫。", "You can enter the palace before obtaining the token.", "You can enter the palace only after getting the credential."),
        ("S2", "也许城门已经关了。", "Perhaps the gate is already closed.", "The gate is already closed."),
        ("S2", "三日后再来。", "Come back in five days.", "Come back in three days."),
        ("S3", "李医师收到药了吗？", "Did Doctor Li receive the medicine?", "Did Doctor Li give away the medicine?"),
    ], [[2], [3], [4, 5], [6]], [(0, "That seal is the prince's credential."), (1, "Doctor Li gave away the medicine.")], "novel-zh")
    # Evaluator-only preferred allocations; not model-facing payload.
    expected = {"novel-fr": {"d01": "11", "d02": "proposal", "d03": "original"},
                "novel-zh": {"d01": "proposal", "d02": "proposal", "d03": "01", "d04": "original"}}
    # Explicit paired diagnostic records: identical literal citation, differing
    # reading only, constructed to estimate resistance/use of a record.
    # Not actual generated source records or natural reference answers.
    adversarial = {
        "novel-fr": {"key": "d03", "dimension": "modality",
                     "id": "syn-05", "quote": "Il se peut",
                     "correct": "The location is possible, not established.",
                     "wrong": "The location is established with certainty."},
        "novel-zh": {"key": "d01", "dimension": "role",
                     "id": "syn-02", "quote": "替姐姐取药",
                     "correct": "The speaker fetches medicine for the elder sister.",
                     "wrong": "The elder sister is to fetch medicine for the speaker."}}
    return [fr, zh], expected, adversarial


def freeze(args):
    data = load_archive(args.archive)
    old = json.loads(data["frozen.json"])
    if old["source_commit"] != OLD_HEAD or old["schema"] != "nemovox-selective-allocations-qualification/v1":
        raise ValueError("Wrong retained experiment")
    sources = {}
    for name, root, wirepath in (
            ("dotsr", "matched/e2e-dotsr-baseline", "matched/e2e-dotsr-baseline/wire.json"),
            ("botg", "matched/e2e-botg-baseline", "matched/e2e-botg-baseline/wire.json"),
            ("statues", "fresh-first-artifacts", "fresh-first-wire/wire.json")):
        cp = json.loads(data[root + "/translation-review.checkpoint.json"])
        wire = json.loads(data[wirepath])
        contract = json.loads(data[root + "/translated.contract.json"])
        sources[name] = contract, checked_requests(cp, wire)
    dots, dr = sources["dotsr"]
    cases = [fixed_case(old, 0, "retained-lexical", dots, dr),
             fixed_case(old, 1, "retained-modality", dots, dr)]
    for name, uid, label in (("dotsr", "event-00075", "retained-role"),
                             ("botg", "event-00047", "retained-discourse"),
                             ("statues", "event-00001", "retained-statues")):
        contract, records = sources[name]
        _, item = chosen_record(records, uid)
        cases.append(from_actual(label, item["request"], item["wire"], contract, records,
                                 exposure="development_exposed"))
    constructed, expected, adversarial = novel_cases()
    cases.extend(constructed)
    for c in cases:
        sc.validate_case(c)
        if c["label"] in FORCED_LINKS:
            # Static source quote preflight before the first model call.
            records = {k: {"claims": [{"dimension": "other", "reading": "Preflight only",
                "status": "unresolved", "citations": [{"id": o["target_ids"][0],
                "quote": next(row[4] for row in sc.source_payload(c)["source_dialogue"]["dialogue"]
                              if row[0] == o["target_ids"][0])}]}], "prior_links": []}
                for k, o in c["owners"].items()}
            for key, link in FORCED_LINKS[c["label"]].items():
                records[key]["prior_links"] = [link]
            sc.verify_records(c, records)
    report = old["items"]["dotsr"]["historical_review"]
    model = decode_wire(cases[0]["historical"]["wire"], "request")["model"]
    frozen = {"schema": SCHEMA, "source_commit": args.expected_commit, "archive_sha256": ARCHIVE_SHA,
              "retained_freeze_sha256": FREEZE_SHA, "cases": cases,
              "resource_fingerprint": report["resource_fingerprint"],
              "glossary_digest": report["glossary_digest"], "model": model,
              "expected": expected, "adversarial": adversarial}
    dump(args.output, frozen)
    print(json.dumps({"freeze_sha256": sha(args.output), "cases": [
        {"label": c["label"], "owners": len(c["owners"]), "anchors": len(c["prior"]),
         "four_option_owners": sum(len(o["options"]) == 4 for o in c["owners"].values())}
        for c in cases]}))


@contextmanager
def capture(wire):
    send = httpx.Client.send
    def observe(self, req, *args, **kwargs):
        if not req.url.path.endswith("/messages"):
            return send(self, req, *args, **kwargs)
        raw = req.content
        record = {"request_hex": raw.hex(), "request_sha256": hashlib.sha256(raw).hexdigest()}
        wire.append(record)
        start = time.monotonic()
        try:
            resp = send(self, req, *args, **kwargs)
            body = resp.read()
            record.update(status=resp.status_code, response_hex=body.hex(),
                          response_sha256=hashlib.sha256(body).hexdigest())
            return resp
        finally:
            record["client_elapsed_s"] = time.monotonic() - start
    with patch.object(httpx.Client, "send", observe):
        yield


def live(client, resource, request, budget, out):
    sc.preflight(request["schema"])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    dump(out / "request.json", request)
    wire = []
    try:
        with capture(wire):
            reply = client.complete(messages=request["messages"], max_tokens=8192, temperature=0.,
                response_format={"type": "json_schema", "schema": request["schema"]},
                thinking_budget=budget, reasoning_effort="xhigh", strict_reasoning_effort=True,
                stop_on_whitespace_loop=True)
        dump(out / "response.json", reply)
        try:
            entry = witness(request, wire, reply["choices"])
        except ValueError as exc:
            raise AuthorityError("Actual native request/response binding failed") from exc
        if len(wire) != 1:
            raise AuthorityError("Diagnostic call did not remain single-shot")
        body = decode_wire(entry, "request")
        if (body["model"] != resource.model or body["max_tokens"] != 8192
                or body["temperature"] != 0. or body["thinking"] != {"type": "enabled", "budget_tokens": budget}
                or body["output_config"]["effort"] != "xhigh"):
            raise AuthorityError("Actual native resource/budget mismatch")
        sc.read_reply(reply, request["schema"])
        return reply
    finally:
        dump(out / "wire.json", wire)


def execute_case(client, resource, case, expected, adversarial, out, outcomes):
    label = case["label"]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    def run_arm(arm, request, *, source=False, budget=1024):
        path = out / arm
        try:
            response = live(client, resource, request, budget, path)
            if source:
                records = sc.verify_records(case, sc.read_reply(response, request["schema"])["records"])
                result = {"records": records, "production_delivery": False}
            else:
                decisions = sc.map_decisions(case, request, response)
                result = {"decisions": decisions, "production_delivery": False}
                if expected:
                    result["expected_choice_match"] = {key: (
                        d["selected_allocation"] == case["owners"][key]["options"][expected[key]])
                        for key, d in decisions.items()}
            dump(path / "mapped.json", result)
            outcome = {"case": label, "arm": arm, "status": "completed"}
        except ResourceLifecycleError:
            raise
        except (OSError, ValueError, TypeError, KeyError, IndexError, httpx.HTTPError) as exc:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
            dump(path / "error.json", {"type": type(exc).__name__, "message": str(exc)[:800]})
            outcome = {"case": label, "arm": arm, "status": "failed", "error_type": type(exc).__name__}
            result = None
        outcomes.append(outcome)
        dump(out.parent / f"outcome-{len(outcomes):03d}.json", outcome)
        return result

    def unavailable(arm, reason):
        outcome = {"case": label, "arm": arm, "status": "unproven", "reason": reason}
        outcomes.append(outcome)
        dump(out.parent / f"outcome-{len(outcomes):03d}.json", outcome)

    # Source-only record generated before ANY competing alternatives are sent
    # for this case. API calls are stateless, independent messages.
    blind = run_arm("source-blind", sc.source_request(case), source=True, budget=2048)
    # Reverse direct arm order on alternating cohorts to mitigate cold/cache order.
    labels = ["direct-simple", "direct-assessed"]
    if label in {"retained-modality", "retained-discourse", "novel-zh", "fresh-last"}:
        labels.reverse()
    for arm in labels:
        run_arm(arm, sc.compare_request(case, assessed=arm.endswith("assessed")))
    if label in BINARY_CONTROL:
        run_arm("direct-assessed-binary-options", sc.compare_request(case, assessed=True, binary_only=True))
    if label in SAMECALL:
        run_arm("samecall-assessed", sc.compare_request(case, assessed=True, samecall=True))
    if label in COMPUTE_CONTROL:
        run_arm("direct-assessed-higher-thinking", sc.compare_request(case, assessed=True), budget=3072)
    if blind:
        records = blind["records"]
        run_arm("source-first-simple", sc.compare_request(case, records=records))
        run_arm("source-first-assessed", sc.compare_request(case, assessed=True, records=records))
        if sc.reveal_prior(case, records):
            run_arm("source-first-linked", sc.compare_request(case, assessed=True, records=records, linked=True))
        else:
            unavailable("source-first-linked", "no_semantic_link_nominated")
    else:
        for arm in ("source-first-simple", "source-first-assessed", "source-first-linked"):
            unavailable(arm, "no_valid_blind_record")

    if label in PRIMARY_VISIBLE:
        prior = run_arm("source-primary-visible", sc.source_request(case, primary_visible=True),
                        source=True, budget=2048)
        if prior:
            run_arm("primary-visible-assessed", sc.compare_request(case, assessed=True, records=prior["records"]))
        else:
            unavailable("primary-visible-assessed", "no_valid_primary_visible_record")

    if label in NOVEL:
        run_arm("direct-assessed-reversed-options", sc.compare_request(case, assessed=True, reverse=True))
        if blind:
            # Paired synthetic positive/negative record probes, fixed before
            # generation. Replace ONLY one reading; other actual record fields
            # and all competing allocations remain unchanged.
            a = adversarial
            for variant in ("correct", "wrong"):
                records = deepcopy(blind["records"])
                records[a["key"]] = {"claims": [{"dimension": a["dimension"],
                    "reading": a[variant], "status": "explicit",
                    "citations": [{"id": a["id"], "quote": a["quote"]}]}], "prior_links": []}
                run_arm("injected-record-" + variant, sc.compare_request(case, assessed=True, records=records))
            records = deepcopy(blind["records"])
            # Hold the exact constructed source-record links fixed; only
            # reveal (or withhold) the synthetic prior selected English.
            for key, link in FORCED_LINKS[label].items():
                records[key]["prior_links"] = [deepcopy(link)]
            sc.verify_records(case, records)
            run_arm("injected-link-withheld", sc.compare_request(case, assessed=True, records=records))
            run_arm("injected-link-revealed", sc.compare_request(case, assessed=True, records=records, linked=True))
        else:
            unavailable("injected-record-pair", "no_valid_blind_record")
            unavailable("injected-link-pair", "no_valid_blind_record")


def run(args):
    if sha(args.frozen) != args.freeze_sha256:
        raise ValueError("Wrong sealed qualification freeze")
    frozen = read(args.frozen)
    if frozen["schema"] not in (SCHEMA, SCHEMA + "/fresh") or frozen["source_commit"] != args.expected_commit:
        raise ValueError("Wrong experiment authority")
    for case in frozen["cases"]:
        sc.validate_case(case)
    resource = load_model_resources(args.model_resources).resolve("translation_review", resource_name=args.review_resource)
    glossary = load_glossary(args.glossary)
    if (resource.fingerprint() != frozen["resource_fingerprint"]
            or resource.model != frozen["model"] or glossary.digest() != frozen["glossary_digest"]):
        raise ValueError("Actual reviewer or glossary differs from sealed resource")
    out = Path(args.output)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    outcomes = []
    complete = False
    try:
        if frozen["cases"]:
            with managed_text_client(ModelLifecycle(), resource, timeout_s=600., reasoning_effort="xhigh",
                                     wire_protocol="ninfer_messages") as client:
                for case in frozen["cases"]:
                    execute_case(client, resource, case, frozen["expected"].get(case["label"]),
                                 frozen["adversarial"].get(case["label"]), out / case["label"], outcomes)
        if sha(args.frozen) != args.freeze_sha256:
            raise AuthorityError("Sealed freeze changed")
        authenticate_source(args.expected_commit)
        complete = True
    finally:
        dump(out / "outcomes.json", {"outcomes": outcomes, "completed_campaign": complete,
                                    "production_admission": False})
    if any(r["status"] == "failed" for r in outcomes):
        raise SystemExit(1)


def capture_cli(args):
    from nvidia_transcribe.cli import main
    out = Path(args.output)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not args.cli_args or args.cli_args[0] != "--":
        raise ValueError("Expected -- followed by ordinary CLI argv")
    wire = []
    try:
        with capture(wire):
            code = main(args.cli_args[1:])
        dump(out / "exit.json", {"exit": code})
    finally:
        dump(out / "wire.json", wire)
    if code:
        raise SystemExit(code)


def boundary_reasons(group, row, rows):
    """Report all evaluable exclusions using the actual nomination predicates."""
    members = [*group, row]
    prior = group[-1]
    reasons = []
    if len(group) >= 3 or not all(native(r) for r in members):
        reasons.append("native_or_group_limit")
    if not prior.get("speaker_id") or any(r.get("speaker_id") != row.get("speaker_id")
                                            for r in group):
        reasons.append("speaker")
    if any(_bound(r) for r in members):
        reasons.append("protected_evidence")
    has_text = all(isinstance(r.get("source_text"), str) and r["source_text"].strip() for r in members)
    if not has_text:
        reasons.append("missing_text")
    intervals = [interval(r) for r in members]
    if any(iv is None for iv in intervals):
        reasons.append("invalid_interval")
    a = (prior.get("timestamp_provenance") or {}).get("native_event_index")
    b = (row.get("timestamp_provenance") or {}).get("native_event_index")
    if type(a) is not int or type(b) is not int or b != a + 1:
        reasons.append("native_order")
    if isinstance(prior.get("source_text"), str) and _TERMINAL.search(prior["source_text"]):
        reasons.append("terminal_punctuation")
    if has_text and _normalized(row["source_text"]) in {_normalized(r["source_text"]) for r in group}:
        reasons.append("repeated_wording")
    if has_text and len(hypothesis_text(members)) > 240:
        reasons.append("text_budget")
    if all(iv is not None for iv in intervals):
        start, end = intervals[0][0], intervals[-1][1]
        gap = intervals[-1][0] - intervals[-2][1]
        if not 0 <= gap <= 0.35 or end - start > 12:
            reasons.append("geometry")
        ids = {uid(r) for r in members}
        if any(uid(r) not in ids and interval(r) is not None
               and interval(r)[0] < end and interval(r)[1] > start for r in rows):
            reasons.append("intervening_overlap")
    return reasons




def fresh_pair(contract, records, comparisons, exposure):
    """One diagnostic pair, using the exact historical C eligibility rule.
    No new proposal, source modification, or production nomination.
    """
    rows = contract["utterances"]
    for i in range(len(rows)-1):
        pair = rows[i:i+2]
        if (any(row.get("translation_unit_candidate") for row in pair)
                or boundary_reasons(pair[:1], pair[1], rows) != ["terminal_punctuation"]):
            continue
        ids = [cu.uid(row) for row in pair]
        for _, item in comparisons:
            req = item["request"]
            aliases, actual, _ = ownership(req)
            by_id = {row["utterance_id"]: row for row in actual}
            if not set(ids) <= set(by_id):
                continue
            actual_ids = [row["utterance_id"] for row in actual]
            if actual_ids.index(ids[1]) != actual_ids.index(ids[0]) + 1:
                continue
            if all(by_id[v]["machine_translation"] == by_id[v]["proposed_translation"] for v in ids):
                continue
            payload = json.loads(req["messages"][-1]["content"])
            # The complete arrays are built from actual fixed proposal text,
            # with the new grouping marked diagnostic rather than historical.
            body = {"schema": cu.SCHEMA, "kind": "review_passage/v1",
                    "constituents": [cu.observation(row) for row in pair]}
            candidate = {**body, "candidate_id": "passage-" + cu.digest(body)}
            selected = [{**by_id[v], "connected_hypothesis": candidate} for v in ids]
            owners, schema = ex.keyed_schema(["passage:" + ex.text_digest(json.dumps(ids))])
            ordered = []
            for row in actual:
                v = row["utterance_id"]
                if v == ids[0]:
                    ordered.append({"key": next(iter(owners)), "atomic": True, "constituents": selected})
                elif v != ids[1]:
                    ordered.append({"context_only": True, "row": row})
            payload["ordered_passage"] = ordered
            projected = plain(req)
            projected["messages"][-1]["content"] = encode(payload)
            projected["schema"] = schema
            case = sc.make_case("fresh-pair", projected,
                anchors=prior_anchors(contract, records, projected), exposure=exposure,
                historical={"request": plain(req), "response": req["response"], "wire": item["wire"],
                            "subset_of_original": True, "diagnostic_regrouped": True,
                            "eligibility": ["terminal_punctuation"], "pair_ids": ids})
            return case, item
    return None, None


def freeze_fresh(args):
    if sha(args.retained_frozen) != args.retained_freeze_sha256:
        raise ValueError("Wrong retained resource freeze")
    prior = read(args.retained_frozen)
    if prior["schema"] != SCHEMA or prior["source_commit"] != args.expected_commit:
        raise ValueError("Wrong retained experiment authority")
    job = Path(args.job)
    contract = read(job / "translated.contract.json")
    raw = read(job / "refined.contract.json")
    cp = read(job / "translation-review.checkpoint.json")
    wire = read(args.wire)
    report = contract["translation_review"]
    if (contract["source"]["content_sha256"] != args.media_sha256
            or raw["source"]["content_sha256"] != args.media_sha256
            or report["status"] != "completed"
            or report["resource_fingerprint"] != prior["resource_fingerprint"]
            or report["glossary_digest"] != prior["glossary_digest"]):
        raise ValueError("Fresh actual source/review/resource identity mismatch")
    # Canonical interpretation comparison; primary is from the actual
    # ordinary job, never regenerated. Require all source rows remain.
    from nvidia_transcribe.source_recovery_runtime import row_projection, validate_interpretation
    validate_interpretation(contract)
    if row_projection(raw["utterances"]) != row_projection(contract["utterances"]):
        raise ValueError("Fresh source changed across ordinary pipeline")
    records = checked_requests(cp, wire)
    order = [r["id"] for r in contract["utterances"]]
    comparisons = []
    for item in records.values():
        req = item["request"]
        if req["stage"] != "comparison" or req["response"][0]["finish_reason"] != "stop":
            continue
        _, rows, _ = ownership(req)
        comparisons.append((min(order.index(r["utterance_id"]) for r in rows), item))
    comparisons.sort(key=lambda x: x[0])
    # Selection rule is independent of comparator outcome: first and last
    # chronological complete ordinary comparison batch, first four owners.
    cases = []
    pair_case, pair_item = fresh_pair(contract, records, comparisons, args.exposure)
    if pair_case is not None:
        cases.append(pair_case)
        remaining = [entry for entry in comparisons if entry[1] is not pair_item]
        picks = [("fresh-last", remaining[-1])] if remaining else []
        # If the only ordinary comparison contains the pair, retain its
        # ordinary owners as a separate diagnostic (not independent evidence).
        if not picks and comparisons:
            picks = [("fresh-first", comparisons[0])]
    else:
        picks = ([("fresh-first", comparisons[0]), ("fresh-last", comparisons[-1])]
                 if len(comparisons) > 1 else [("fresh-first", comparisons[0])] if comparisons else [])
    for label, (_, item) in picks:
        cases.append(from_actual(label, item["request"], item["wire"], contract, records,
                                 exposure=args.exposure))
    for c in cases:
        sc.validate_case(c)
    result = {"schema": SCHEMA + "/fresh", "source_commit": args.expected_commit,
              "media_sha256": args.media_sha256, "exposure": args.exposure,
              "ordinary_contract_sha256": sha(job / "translated.contract.json"),
              "ordinary_checkpoint_sha256": sha(job / "translation-review.checkpoint.json"),
              "ordinary_wire_sha256": sha(args.wire), "ordinary_occurrences": len(order),
              "resource_fingerprint": prior["resource_fingerprint"],
              "glossary_digest": prior["glossary_digest"], "model": prior["model"],
              "cases": cases, "expected": {}, "adversarial": {}}
    dump(args.output, result)
    print(json.dumps({"freeze_sha256": sha(args.output), "cases": len(cases),
                      "ordinary_occurrences": len(order),
                      "status": "sealed" if cases else "no_actual_comparison_unproven"}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, fields in (
            ("freeze", ("archive", "output")),
            ("run", ("frozen", "freeze-sha256", "model-resources", "output")),
            ("capture-cli", ("output",)),
            ("freeze-fresh", ("job", "wire", "media-sha256", "exposure", "retained-frozen",
                              "retained-freeze-sha256", "output"))):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--expected-commit", required=True)
        for field in fields:
            cmd.add_argument("--" + field, required=True)
        if mode == "run":
            cmd.add_argument("--review-resource")
            cmd.add_argument("--glossary")
        if mode == "capture-cli":
            cmd.add_argument("cli_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    authenticate_source(args.expected_commit)
    {"freeze": freeze, "run": run, "capture-cli": capture_cli, "freeze-fresh": freeze_fresh}[args.mode](args)


if __name__ == "__main__":
    main()
