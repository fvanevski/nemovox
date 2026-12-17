"""E1: reconstruct retained initial/supplement allocations, never infer or render."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

from nvidia_transcribe import connected_units as cu, execution_provenance as ep
from nvidia_transcribe import review_execution as re, translation_review as tr
from nvidia_transcribe.delivery_validation import render_inventory
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_projection import replay_comparisons
from scripts.evaluate_semantic_review import admit_baseline_contract

HASHES = {
    "contract": "3839c83b0d87fe0103106c8ea6429aad14e53eb5bc4a228829b7525862cf1b57",
    "checkpoint": "d7fad9a8c1e0dacf9f0c969f9f4524914e1785aac21b7f2275bca9cba01c51aa",
    "audit": "7985e2b17ee57a5e7bee7771dd99bed236f18d1cede783da80c014e27d250abc",
    "metadata": "c7a40db3fe2e4f885c122b9456710b78890f2f7a2adafa37234ca2fdc676b52e",
    "srt": "4f90da636312c8d3b71ccdcbfa4d6a70d0b43fb9d39122ec9a5d9e1ea3be7133",
    "ass": "da5052083f0d3c137683bef4bbfde831b09b86100f6fff7eced40e2db88283ad",
}
MEDIA = "40405e22a6ec5227f5ae0fe03bd53daa6319ce24dd6d542e16c0e77c3cd857c8"
AUDIT_MEMBERS = {
    "manifest.json": "e1b89f02b72374d732762887e153a55b539192e54ad2aa1798a24dcef32010da",
    "audit-report.md": "47c3e798b236ad1a1954d90f675bf4dc72439850b13131d9ecbe6bc11693d8d8",
    "findings.jsonl": "bc1d5d412a1e1effca5e6e47461355d3ea08c58ed119bdbddbeeb606a4b78f5f",
}
LABELS = ("F09", "F01")
STRATA = ("caption_cited", "other_text_observed", "uncertain_written",
          "uncited_written", "connected", "supplement_recovery", "no_observation",
          "unavailable_or_failed", "no_need")
MAX = 64 * 1024 * 1024


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_bound(path, expected):
    with Path(path).open("rb") as f:
        raw = f.read(MAX + 1)
    require(len(raw) <= MAX and sha(raw) == expected, "input_identity_mismatch")
    return raw


def audit_members(raw):
    require(len(raw) == 846304 and sha(raw) == HASHES["audit"], "audit_identity")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        require(len(names) == len(set(names)) == 39 and
                sum(m.size for m in members) <= 128 * 1024 * 1024 and
                all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                    and ".." not in PurePosixPath(m.name).parts and "\\" not in m.name
                    and str(PurePosixPath(m.name)) == m.name for m in members),
                "audit_inventory")
        result = {}
        for basename, expected in AUDIT_MEMBERS.items():
            selected = [m for m in members if PurePosixPath(m.name).name == basename]
            require(len(selected) == 1, "audit_member_missing_or_ambiguous")
            result[basename] = tar.extractfile(selected[0]).read()
            require(sha(result[basename]) == expected, "audit_member_identity")
    return result


def request(record, ref, stages):
    q = record["requests"].get(ref)
    require(isinstance(q, dict) and digest(q) == ref and q["stage"] in stages,
            "request_binding")
    require(not q.get("transport_error") and (q.get("response") or [{}])[0].get("finish_reason") == "stop",
            "unsettled_request")
    return q, json.loads(q["messages"][-1]["content"])


def fields(row, keys):
    return {k: row[k] for k in keys if k in row}


def source_row(row):
    return {"id": cu.uid(row), "source_text": row["source_text"],
            "speaker": row.get("speaker_id") or row.get("global_speaker_id"),
            "start": row.get("source_start"), "end": row.get("source_end")}


def observation(obs):
    """Bounded literal/scene projection, never raw frames or provider material."""
    if not obs:
        return None
    result = fields(obs, ("kind", "status", "target_id", "request", "observation_sha256",
                          "caption_absent_frame_ids", "crop_offset_s", "requested_crop_end_s", "crop_sha256"))
    result["frames"] = [fields(x, ("id", "sha256", "requested_seek_s")) for x in obs.get("frames", [])]
    result["visible_text"] = [fields(x, ("caption_id", "literal_text", "text_kind", "language",
        "uncertainty", "source_language_match", "frame_ids", "frame_sha256",
        "related_occurrence_ids", "reference_occurrence_id", "association_basis",
        "independently_confirmed")) for x in obs.get("visible_text", [])]
    result["scene_observations"] = [fields(x, ("observation_id", "category", "description",
        "interpretation", "uncertainty", "frame_ids", "frame_sha256", "related_occurrence_ids",
        "reference_occurrence_id", "requested_seek_interval", "association_basis",
        "independently_confirmed")) for x in obs.get("observations", []) if isinstance(x, dict)]
    # Acoustic text cannot be inferred from a crop digest. Preserve the
    # limitation rather than transporting raw native model output.
    if obs.get("kind") == "acoustic":
        result["acoustic_lexical_projection"] = "not_included_unqualified"
    return result


def check_source_targets(payload, ids, rows):
    targets = payload["target_utterances"]
    require([x["utterance_id"] for x in targets] == ids, "source_target_order")
    for target in targets:
        actual = tr._entry(rows[target["utterance_id"]], 0)
        require(all(k in target and target[k] == actual[k]
                    for k in ("utterance_id", "source_text", "speaker", "start", "end")),
                "wire_source_identity")


def context_projection(payload):
    # The actual supplied context may be source-only or primary English, not
    # the same as the final delivered preceding English. Keep both distinct.
    return {
        "preceding_wire": [fields(x, ("utterance_id", "source_text", "speaker", "start", "end",
            "machine_translation")) for x in payload.get("context_before", [])[-3:]],
        "following_wire": [fields(x, ("utterance_id", "source_text", "speaker", "start", "end",
            "machine_translation")) for x in payload.get("context_after", [])[:3]],
        "recording_context_sha256": digest(payload.get("recording_context")),
        "other_proposals_sha256": digest(payload.get("read_only_other_proposals")),
        "full_payload_sha256": digest(payload),
        "scope": "bounded_wire_projection_not_full_context",
    }


def group_trace(members, rows, bound, comparators):
    """Authenticate exact initial and supplementary complete owner, not its meaning."""
    require(all(uid in bound for uid in members), "missing_final_proposal_binding")
    records = [bound[uid] for uid in members]
    require(len({key for key, _ in records}) == 1, "split_initial_batch")
    batch_key, record = records[0]
    entries = record["entries"]
    initial_ref = record["proposal_request_sha256"]
    q, payload = request(record, initial_ref, ("proposal", "proposal_recovery"))
    ids = [x["utterance_id"] for x in payload["target_utterances"]]
    require(len(ids) == len(set(ids)) and set(members) <= set(ids) <= set(rows),
            "initial_target_identity")
    check_source_targets(payload, ids, rows)
    initial = tr._native_proposals({"choices": q["response"]}, [tr._entry(rows[uid], 0) for uid in ids],
        payload.get("response_keys"), require_advisory=True, allow_evidence=True,
        reference_ids=set(rows), allow_visual=tr._visual_nomination_allowed(record["snapshot"]["caption_context"]))
    receipts = []
    for uid in members:
        item = entries[uid]
        require(item["evidence_request"] == initial[uid]["evidence_request"], "nomination_binding")
        obs = item.get("supplementary_observation")
        if obs:
            require(obs["target_id"] == uid and obs["request"] == tr._evidence_request(item),
                    "observation_owner_binding")
            require(rows[uid].get("translation_review_evidence") == obs, "final_observation_binding")
            tr._check_acquisition_outcome(obs)
            if obs.get("kind") == "visual" and obs["status"] == "observed":
                require(re.visual_digest(obs) == obs["observation_sha256"], "visual_digest")
            elif obs.get("kind") == "acoustic" and obs["status"] == "observed":
                require(digest({k:obs.get(k) for k in ("crop_offset_s", "requested_crop_end_s",
                    "crop_sha256", "observations", "native_dialogue", "model_receipt")})
                    == obs["observation_sha256"], "acoustic_digest")
            receipts.append(obs)
    refs = {entries[uid].get("supplement_request_sha256") for uid in members}
    require(len(refs) == 1, "partial_supplement_admission")
    supplement_ref = next(iter(refs))
    revised = None
    supp_payload = None
    stage = None
    cited = {}
    available = {}
    if supplement_ref:
        s, supp_payload = request(record, supplement_ref, ("evidence_proposal", "evidence_proposal_recovery"))
        stage = s["stage"]
        require([x["utterance_id"] for x in supp_payload["target_utterances"]] == members,
                "supplement_complete_owner_mismatch")
        check_source_targets(supp_payload, members, rows)
        require(supp_payload["initial_affected_proposals"] ==
                [{"id":uid, "english":initial[uid]["corrected_text"], "reason":initial[uid]["reason"]}
                 for uid in members], "initial_exposure_mismatch")
        require(supp_payload["supplementary_observations"] ==
                [{k:v for k,v in x.items() if k not in ("model_receipt", "provider")} for x in receipts],
                "supplement_observation_projection")
        revised = tr._native_proposals({"choices":s["response"]}, [tr._entry(rows[uid], 0) for uid in members],
            supp_payload.get("response_keys"), supplemented=True)
        for uid in members:
            item, target = entries[uid], tr._entry(rows[uid], 0)
            require(item.get("supplement_done") is True and not item.get("supplement_error")
                    and all(item.get(k) == v for k,v in revised[uid].items())
                    and item["initial_proposal"] == fields(initial[uid], ("corrected_text", "reason"))
                    and rows[uid].get("translation_review_supplement_request_sha256") == supplement_ref
                    and rows[uid].get("translation_review_initial_proposal") == item["initial_proposal"],
                    "admitted_supplement_binding")
            choices = tr._available_captions(target, receipts)
            available[uid] = sorted(choices)
            cited[uid] = revised[uid]["caption_evidence_ids"]
            require(tr._caption_references(item, target, receipts) == item["caption_observations_used"],
                    "citation_binding")
            require(supp_payload["admissible_caption_ids"][uid] == available[uid] and
                    supp_payload["caption_literal_alternatives"][uid] ==
                    [{"caption_id":cap["caption_id"], "literal_text":cap["literal_text"],
                      "uncertainty":cap.get("uncertainty", "")} for cap in choices.values()],
                    "available_caption_projection")
    else:
        for uid in members:
            require(all(entries[uid].get(k) == v for k,v in initial[uid].items()),
                    "unsupplemented_initial_binding")
    decisions = {d["owner"]:d for uid in members if (d := comparators.get(uid)) is not None}
    require(all({x["id"] for x in d["allocation"]} <= set(members) for d in decisions.values()),
            "comparison_crosses_acquisition_owner")
    for d in decisions.values():
        require(all(x["proposal"] == entries[x["id"]]["corrected_text"] for x in d["allocation"]),
                "active_proposal_not_final_wire")
    attempts = []
    for ref, candidate in record["requests"].items():
        if candidate["stage"] not in ("evidence_proposal", "evidence_proposal_recovery"):
            continue
        body = json.loads(candidate["messages"][-1]["content"])
        target_ids = [x["utterance_id"] for x in body.get("target_utterances", [])]
        if set(target_ids).intersection(members):
            attempts.append({"request_sha256":ref,"stage":candidate["stage"],
                "target_ids":target_ids,"owner_exact":target_ids == members,
                "finish_reason":(candidate.get("response") or [{}])[0].get("finish_reason"),
                "transport_error_present":bool(candidate.get("transport_error")),
                "response_sha256":digest(candidate.get("response")),
                "admitted":ref == supplement_ref})
    trace = {"members": members, "batch_key":batch_key, "initial_ref":initial_ref,
             "initial_context":context_projection(payload),
             "supplement_context":context_projection(supp_payload) if supp_payload is not None else None,
             "supplement_attempts":attempts,
             "initial_stage":q["stage"], "supplement_ref":supplement_ref, "supplement_stage":stage,
             "observation_receipts":[observation(x) for x in receipts],
             "available_caption_ids":available, "cited_caption_ids":cited,
             "initial":[initial[uid]["corrected_text"] for uid in members],
             "initial_reasons":[initial[uid]["reason"] for uid in members],
             "supplement":[revised[uid]["corrected_text"] for uid in members] if revised else None,
             "supplement_reasons":[revised[uid]["reason"] for uid in members] if revised else None,
             "primary":[rows[uid]["machine_translated_text"] for uid in members],
             "active":[entries[uid]["corrected_text"] for uid in members],
             "selected":[rows[uid]["translated_text"] for uid in members],
             "statuses":[rows[uid].get("translation_review_status") for uid in members],
             "decisions":[fields(d, ("owner", "request_sha256", "response_sha256", "replayed_choice",
                  "findings", "reason", "allocation", "selection_authority")) for d in decisions.values()],
             "initial_superseded":bool(revised and any(initial[uid]["corrected_text"] !=
                   revised[uid]["corrected_text"] for uid in members)),
             "supplement_error":any(bool(entries[uid].get("supplement_error")) for uid in members),
             "no_final_comparison":not decisions,
             "semantic_truth_assessed":False}
    return trace


def strata(trace):
    obs = trace["observation_receipts"]
    visible = [v for o in obs for v in o["visible_text"]]
    cited = {cap for values in trace["cited_caption_ids"].values() for cap in values}
    return {k for k,v in {
        "caption_cited":bool(cited), "other_text_observed":any(v.get("text_kind") == "other_text" for v in visible),
        "uncertain_written":any(bool(v.get("uncertainty", "").strip()) for v in visible),
        "uncited_written":any(v.get("caption_id") not in cited for v in visible),
        "connected":len(trace["members"]) > 1,
        "supplement_recovery":trace["supplement_stage"] == "evidence_proposal_recovery",
        "no_observation":not obs,
        "unavailable_or_failed":trace["supplement_error"] or any(o["status"] != "observed" for o in obs),
        "no_need":trace["no_final_comparison"] and not trace["supplement_error"] and all(
            a.strip() == b.strip() for a,b in zip(trace["primary"],trace["active"],strict=True)),
    }.items() if v}


def collect(spec, mapping):
    require(set(spec) == set(HASHES), "input_inventory")
    raw = {k:read_bound(spec[k], v) for k,v in HASHES.items()}
    archive = audit_members(raw["audit"])
    require(set(mapping) == set(LABELS) and all(isinstance(v,list) and len(v) == len(set(v))
            and all(isinstance(uid,str) for uid in v) for v in mapping.values()), "case_map_shape")
    contract, cp = json.loads(raw["contract"]), json.loads(raw["checkpoint"])
    require(contract["source"]["content_sha256"] == MEDIA and contract["source_language"] == "zh",
            "source_binding")
    admit_baseline_contract(contract)
    ordered = contract["utterances"]
    cu.validate_selected_units(ordered)
    groups = [[cu.uid(ordered[i]) for i in g] for g in cu.groups(ordered)]
    rows = {cu.uid(x):x for x in ordered}
    require(all(set(v) <= set(rows) for v in mapping.values()), "case_map_occurrence")
    replay = replay_comparisons(contract, cp)
    comparators = {}
    for d in replay["decisions"]:
        for r in d["allocation"]:
            require(r["id"] not in comparators, "ambiguous_final_owner")
            comparators[r["id"]] = d
    bound = {}
    for key, wrapped in cp["records"].items():
        record = wrapped["record"]
        for uid, item in (record["entries"] or {}).items():
            row = rows.get(uid)
            if (row and record.get("proposal_request_sha256") and
                    row.get("translation_review_proposal_request_sha256") == record["proposal_request_sha256"]
                    and row.get("translation_review_batch_sha256") in (None, record["context_sha256"])):
                require(uid not in bound, "ambiguous_final_proposal")
                bound[uid] = (key, record)
    # Select only by pre-existing request/evidence geometry, not quality or
    # favorable selected outcome. Unqualified groups are retained in census.
    traces, failures = {}, {}
    for i, members in enumerate(groups):
        try:
            traces[i] = group_trace(members, rows, bound, comparators)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            failures[i] = {"members":members, "error_type":type(exc).__name__}
    selected = {}
    for label in LABELS:
        for i,g in enumerate(groups):
            if set(g) & set(mapping[label]):
                selected.setdefault(i, []).append(label)
    require(len(selected) <= 4, "named_owner_cap")
    coverage = Counter(k for t in traces.values() for k in strata(t))
    absent = []
    for tag in STRATA:
        choices = [i for i,t in traces.items() if tag in strata(t)]
        if not choices:
            absent.append(tag)
            continue
        # Earliest owner in stratum, even if a named/other control already
        # occupies it. Do not replace based on observed semantic result.
        selected.setdefault(choices[0], []).append(tag)
    require(len(selected) <= 13, "bounded_control_cap")
    render = render_inventory(contract, json.loads(raw["metadata"]),
        {k:raw[k] for k in ("srt", "ass")}, contract_sha256=HASHES["contract"])
    root = Path(spec["contract"]).resolve().parent
    provenance = {}
    for k, kind in (("metadata","render_metadata"), ("srt","srt"), ("ass","ass")):
        r = ep.resolve(root, Path(spec[k]), kind)
        provenance[k] = {"state":r["state"], "bound_to_exact_selected":r["state"] == "verified" and
            any(v.get("state") == "verified" and v.get("artifact_sha256") == HASHES["contract"]
                for v in r.get("inputs", []))}
    source, alternatives, verdicts, public = [], [], [], []
    for i, labels in selected.items():
        members = groups[i]
        case = digest({"checkpoint":HASHES["checkpoint"], "members":members})
        if i not in traces:
            public.append({"case_id":case,"labels":labels,"state":"unqualified",**failures[i]})
            continue
        t = traces[i]
        preceding = [uid for g in groups[max(0,i-2):i] for uid in g]
        following = [uid for g in groups[i+1:i+3] for uid in g]
        source.append({"case_id":case, "members":members, "source":[source_row(rows[u]) for u in members],
            "preceding_source":[source_row(rows[u]) for u in preceding],
            "following_source":[source_row(rows[u]) for u in following],
            "observations":t["observation_receipts"],
            "initial_source_context":{k:v for k,v in t["initial_context"].items() if k != "other_proposals_sha256"},
            "supplement_source_context":({k:v for k,v in t["supplement_context"].items() if k != "other_proposals_sha256"} if t["supplement_context"] else None),
            "scope":"recognized_source_and_model_observations_not_independent_acoustic_truth"})
        choices = [(k,t[k]) for k in ("primary","initial","supplement") if t[k] is not None]
        shift = int(case[-2:], 16) % len(choices)
        choices = choices[shift:] + choices[:shift]
        alternatives.append({"case_id":case, "preceding_selected_english":[rows[u]["translated_text"] for u in preceding],
            "alternatives":{chr(65+j):value for j,(_,value) in enumerate(choices)}})
        verdicts.append({"case_id":case, "labels":labels, "roles":{chr(65+j):k for j,(k,_) in enumerate(choices)},
                         **{k:v for k,v in t.items() if k != "observation_receipts"}})
        public.append({"case_id":case,"labels":labels,"members":members,"state":"reconstructed",
            "initial_ref":t["initial_ref"],"supplement_ref":t["supplement_ref"],
            "supplement_stage":t["supplement_stage"],"initial_superseded":t["initial_superseded"],
            "no_final_comparison":t["no_final_comparison"],
            "comparison_refs":[d["request_sha256"] for d in t["decisions"]],
            "supplement_attempts":t["supplement_attempts"],
            "observed_caption_count":sum(len(x["visible_text"]) for x in t["observation_receipts"]),
            "available_caption_counts":{u:len(v) for u,v in t["available_caption_ids"].items()},
            "cited_caption_counts":{u:len(v) for u,v in t["cited_caption_ids"].items()},
            "delivery":{fmt:[fields(x, ("occurrence_id","display_event_id","disposition","display_interval"))
                 for x in render["formats"][fmt]["lineage"] if x["occurrence_id"] in members] for fmt in ("srt","ass")},
            "private_projection_sha256":digest(verdicts[-1])})
    # Preserve all population failures; never turn missing cases into negatives.
    trace = {"source_contract":HASHES["contract"],"checkpoint":HASHES["checkpoint"],
        "audit_member_commitments":AUDIT_MEMBERS, "occurrences":len(rows),"acquisition_groups":len(groups),
        "reconstructed_groups":len(traces),"unqualified_groups":list(failures.values()),
        "final_comparison_owners":replay["decision_count"],"cases":public,
        "render_provenance":provenance,
        "render_event_counts":{fmt:render["formats"][fmt]["event_count"] for fmt in ("srt","ass")},
        "scope":"structural_reconstruction_not_semantic_relevance"}
    cohort = {"exposure":"development_only", "mapping_sha256":digest(mapping),
        "strata_counts":dict(coverage),"missing_strata":absent,"selected_count":len(selected),
        "independent_owners_admitted":0,"independent_families_admitted":0,
        "new_inference_authorized":0,"case_ids":[x["case_id"] for x in public]}
    for k,v in HASHES.items():
        require(sha(read_bound(spec[k], v)) == sha(raw[k]), "original_changed")
    return trace,cohort,source,alternatives,verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--case-map", type=Path)
    parser.add_argument("--case-map-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        assert sha(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        assert observation({"kind":"visual","status":"observed","visible_text":[
            {"caption_id":"c","literal_text":"literal","text_kind":"other_text","raw_payload":"omit"}]})["visible_text"] == [
            {"caption_id":"c","literal_text":"literal","text_kind":"other_text"}]
        print("E1 primitive self-test passed")
        return
    require(all((args.inputs,args.case_map,args.case_map_sha256,args.output)), "required_inputs")
    mapping_raw = read_bound(args.case_map,args.case_map_sha256)
    trace, cohort, source, alternatives, verdicts = collect(json.loads(args.inputs.read_bytes()),json.loads(mapping_raw))
    trace["case_map_file_sha256"] = args.case_map_sha256
    files = {"trace.json":trace,"cohort.json":cohort,"source-first.json":source,
             "alternatives.json":alternatives,"verdicts.json":verdicts}
    encoded = {k:(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode() for k,v in files.items()}
    require(sum(len(encoded[k]) for k in ("source-first.json","alternatives.json","verdicts.json")) <= 480*1024,
            "private_projection_size_cap")
    require(args.output.parent.is_dir() and not args.output.parent.stat().st_mode & 0o077,
            "private_parent_required")
    args.output.mkdir(mode=0o700)
    import os
    for k,data in encoded.items():
        fd = os.open(args.output/k,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"wb") as f:
            f.write(data)
    print(json.dumps({"selected":cohort["selected_count"],"reconstructed":len(source),
        "unqualified_groups":len(trace["unqualified_groups"]),"new_inference":0}))


if __name__ == "__main__":
    main()
