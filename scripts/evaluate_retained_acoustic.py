"""Issue #53 A+B: authenticated retained recovery intake and matched native review.

The experiment changes only the advisory evidence projection. No source
generation, media acquisition, reference input or alternate production mode.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from unittest.mock import patch

import httpx

from nvidia_transcribe import connected_units as cu, retained_acoustic as advisory
from nvidia_transcribe import source_recovery as p, source_recovery_runtime as rt
from nvidia_transcribe.moss_recording import validate_moss_contract, build_native_recording
from nvidia_transcribe.source_assessment import assess_native_dialogue, _source_identity
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.refinement import load_glossary
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client, ResourceLifecycleError
from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
from scripts.evaluate_comparator_ownership import authenticate_source, dump, read, sha

DOT_ARCHIVE = "4e3a198eb5649988fc97d00b51fb80e313682bbf2352f2496bfee78180805920"
DOT_MEMBER = "generation_evidence/retained-contracts/output/translated.contract.json"
DOT_TRANSLATED = "9d5bf0a5c1893dd870967ff26d86de234e839ed67938efb7a045ff3787719900"
INTAKE_SCHEMA = "nemovox-issue53-acoustic-intake/v1"
PLAN_SCHEMA = "nemovox-issue53-acoustic-plan/v1"


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError("Frozen file digest mismatch: " + str(Path(path).name))


def archived_contract(path, expected, member):
    verify(path, expected)
    if expected == DOT_ARCHIVE and member != DOT_MEMBER:
        raise ValueError("Wrong original DotSR generation member")
    name = PurePosixPath(member)
    if name.is_absolute() or ".." in name.parts or name.name != "translated.contract.json":
        raise ValueError("Expected a generation-side translated contract")
    with tarfile.open(path, "r:gz") as archive:
        entries = [m for m in archive.getmembers() if m.name == member]
        if len(entries) != 1 or not entries[0].isfile():
            raise ValueError("Missing or ambiguous archived generation contract")
        raw = archive.extractfile(entries[0]).read()
    checksum = hashlib.sha256(raw).hexdigest()
    if expected == DOT_ARCHIVE and checksum != DOT_TRANSLATED:
        raise ValueError("Wrong DotSR translated contract")
    return json.loads(raw), checksum


def raw_worker(path, identity):
    value = read(path)
    if (value["key"]["identity"] != identity or value["raw"]["device"] != "cpu"
            or p.digest(value["raw"]) != value["digest"]):
        raise ValueError("Retained CPU worker identity mismatch")
    return value["key"], value["raw"]["result"]


def authenticate_cases(root, recording, acquisition, activity):
    binding = read(root / "inputs.json")
    if (p.digest(binding) != acquisition["binding_sha256"]
            or binding["source_identity"] != _source_identity(recording)
            or binding["activity_identity"] != p.digest(activity)):
        raise ValueError("Retained recovery binding mismatch")
    identities = binding["resources"]
    windows = acquisition["windows"]
    duration = recording["native_dialogue"]["decoded_duration_s"]
    key, raw_overlap = raw_worker(root / "overlap.json", identities["source_overlap"])
    if (key["audio_sha256"] != recording["native_dialogue"]["audio_sha256"]
            or raw_overlap["duration_s"] != duration):
        raise ValueError("Retained overlap audio mismatch")
    overlaps = p.union([[max(0., s), min(duration, e)] for s,e in raw_overlap["intervals"]], duration)
    if overlaps != acquisition["overlap_intervals"]:
        raise ValueError("Retained overlap projection mismatch")
    if windows:
        key, independent = raw_worker(root / "independent.json", identities["source_challenger"])
        if (key["item_ids"] != [w["id"] for w in windows]
                or key["inputs"]["language"] != recording["source_language"]
                or set(independent) != {w["id"] for w in windows}):
            raise ValueError("Retained independent inventory mismatch")
    else:
        key, independent = {"pcm_sha256": {}}, {}
    cases = []
    for w in windows:
        case = read(root / w["id"] / "observations.json")
        other = independent[w["id"]]
        expected_duration = round((w["end_sample"] - w["start_sample"]) / p.RATE, 6)
        if (case["window"] != w or key["pcm_sha256"][w["id"]] != case["crop_sha256"]
                or other["language"] != recording["source_language"]
                or other["duration_s"] != expected_duration
                or rt.project(other["segments"], w, independent=True) !=
                   (case["independent"], case["invalid_independent"])):
            raise ValueError("Retained independent segment/crop mismatch")
        recog = root / w["id"] / "recognition"
        m = read(recog / "manifest.json")
        native = read(recog / "recording.contract.json")
        raw = read(recog / "native-dialogue.raw.json")
        verify(recog / "recording.contract.json", m["recording_sha256"])
        verify(recog / "native-dialogue.raw.json", m["generation_file_sha256"])
        validate_moss_contract(native, supplementary=True)
        regenerated = build_native_recording(native["source"], native["source_language"],
            identities["asr"], raw, m["decoded_duration_s"], m["audio_sha256"], supplementary=True)
        if (regenerated != native or m["key"]["resource"] != identities["asr"]
                or m["key"]["media_sha256"] != case["crop_sha256"]
                or m["key"]["language"] != recording["source_language"]
                or native["native_dialogue"]["generation_sha256"] != case["moss_generation_sha256"]
                or native["native_dialogue"]["supplementary_observation"] != case["moss_disposition"]
                or rt.project(native["utterances"], w) != (case["moss"], case["invalid_moss"])):
            raise ValueError("Retained MOSS crop replay mismatch")
        cases.append(case)
    if p.digest(cases) != acquisition["case_observations_sha256"]:
        raise ValueError("Complete recovery case digest mismatch")
    return cases, binding, overlaps


def primary_rows(translated):
    rows = []
    for old in translated["utterances"]:
        if not isinstance(old.get("machine_translated_text"), str):
            raise ValueError("Retained dedicated MT missing")
        row = {k: deepcopy(v) for k,v in old.items() if not (
            k.startswith("translation_review") or k.startswith("translation_comparison")
            or k in ("translation_comparative_review", "translation_unit"))}
        row["translated_text"] = row["machine_translated_text"]
        row["translation_unit"] = cu.selected_unit([row], jointly_adjudicated=False)
        rows.append(row)
    cu.groups(rows)
    return rows


def gap_diagnostics(catalog, cases, language, selected_rows):
    by_case = {c["window"]["id"]: c for c in cases}
    admitted = {}
    for row in selected_rows:
        evidence = (row.get("source_lineage") or {}).get("evidence") or {}
        if evidence.get("case_id") and evidence.get("independent_id"):
            admitted.setdefault((evidence["case_id"],evidence["independent_id"]), []).append(row["id"])
    result = []
    # Preserve all unowned hypotheses, including rejected/ambiguous geometry,
    # and actual existing lexical pairing outcomes, not a new admission gate.
    for record in catalog["records"]:
        if record["row_id"] is not None:
            continue
        case = by_case[record["case_id"]]
        w = case["window"]
        span = [w["start_sample"]/p.RATE, w["end_sample"]/p.RATE]
        matching = []
        for m in case["moss"]:
            if p.overlap(p.interval(m), record["interval"]) <= 0:
                continue
            pair = p.paired(m, case["independent"], span, language)
            matching.append({"moss":m, "ordinary_pair_id":pair["id"] if pair else None})
        admitted_ids=admitted.get((record["case_id"],record["segment_id"]),[])
        result.append({"observation":record, "competing_moss":matching,
                       "moss_disposition":case["moss_disposition"],
                       "canonical_admission":bool(admitted_ids),
                       "admitted_source_ids":admitted_ids})
    return result


def intake(args):
    translated, translated_sha = archived_contract(args.archive, args.archive_sha256, args.translated_member)
    rt.validate_interpretation(translated)
    ledger = translated["source_interpretation"]
    acquisition = deepcopy(ledger["acquisition"])
    if advisory.FIELD in acquisition:
        raise ValueError("Expected pre-advisory retained acquisition")
    recording = {k:deepcopy(v) for k,v in translated.items()
                 if k not in ("source_interpretation","source_quality","translation","translation_review","refinement")}
    recording["utterances"] = deepcopy(ledger["native_utterances"])
    validate_moss_contract(recording)
    activity = read(args.activity)["activity"]
    assess_native_dialogue(recording, activity)
    cases, binding, overlaps = authenticate_cases(Path(args.recovery_dir), recording, acquisition, activity)
    tracks = activity["event_intervals"]
    rows, decisions = p.reconcile(recording, cases, tracks["speech"], overlaps)
    rows, voice = p.apply_voice_advice(recording, rows, acquisition["voice_advice"])
    decisions.extend(voice)
    if (decisions != ledger["decisions"] or rt.row_projection(rows) != rt.row_projection(translated["utterances"])):
        raise ValueError("Current canonical admission does not replay retained source")
    acquisition[advisory.FIELD] = advisory.build_catalog(recording, rows, cases,
        speech=tracks["speech"], overlaps=overlaps, singing=tracks["singing"],
        acquisition=acquisition, challenger_identity=binding["resources"]["source_challenger"])
    candidate = rt.build_interpretation(recording, rows, decisions, acquisition=acquisition)
    candidate["source_quality"] = deepcopy(translated["source_quality"])
    candidate["source_quality"]["source_recovery"][advisory.FIELD] = advisory.catalog_summary(acquisition[advisory.FIELD])
    rt.validate_interpretation(candidate)
    primary = primary_rows(translated)
    index, catalog = advisory.review_index(candidate, primary)
    groups = [[cu.uid(primary[i]) for i in g] for g in cu.groups(primary)]
    report = translated["translation_review"]
    if report["review_policy"]["wire_protocol"] != "ninfer_messages":
        raise ValueError("Expected managed native review history")
    result = {"schema":INTAKE_SCHEMA, "archive_sha256":args.archive_sha256,
        "translated_member":args.translated_member,"translated_sha256":translated_sha,
        "recording_sha256":recording["source"]["content_sha256"],
        "candidate_contract":candidate,"primary_rows":primary,"historical_review":report,
        "eligible_groups":[g for g in groups if any(uid in index for uid in g)],
        "unowned_diagnostics":gap_diagnostics(catalog,cases,recording["source_language"],rows),
        "admitted_source_decisions":decisions,
        "acquisition_binding":binding,"activity_sha256":p.digest(activity),
        "case_sha256":p.digest(cases),"production_admission":False}
    dump(args.output,result)
    print(json.dumps({"intake_sha256":sha(args.output),"dispositions":catalog["counts"],
        "eligible_groups":result["eligible_groups"],"canonical_replay":True},ensure_ascii=False))


def load_case(spec):
    verify(spec["intake"],spec["intake_sha256"])
    item = read(spec["intake"])
    if item["schema"] != INTAKE_SCHEMA:
        raise ValueError("Wrong intake schema")
    rows = item["primary_rows"]
    index, _ = advisory.review_index(item["candidate_contract"], rows)
    ids = set(spec["target_ids"])
    if not ids or len(ids)!=len(spec["target_ids"]) or len(ids)>12:
        raise ValueError("Expected a bounded unique target cohort")
    actual = {cu.uid(r) for r in rows}
    if not ids <= actual:
        raise ValueError("Unknown target")
    for group in cu.groups(rows):
        members = {cu.uid(rows[i]) for i in group}
        if ids & members and not members <= ids:
            raise ValueError("Incomplete atomic selection")
    positions = [i for i,r in enumerate(rows) if cu.uid(r) in ids]
    if positions != list(range(positions[0],positions[-1]+1)) or len(ids)>item["historical_review"]["batch_size"]:
        raise ValueError("Expected one contiguous review batch")
    projection = advisory.project_targets([{"utterance_id":cu.uid(rows[i])} for i in positions],index)
    if (spec["role"] not in ("disagreement","control") or
            (spec["role"]=="disagreement") != bool(projection["included_observation_ids"])
            or spec["exposure"] not in ("development_exposed","independent","unverified")
            or not spec["cohort_reason"].strip()):
        raise ValueError("Invalid predeclared cohort classification")
    return item, ids


def freeze(args):
    plan=read(args.plan)
    if plan["schema"]!=PLAN_SCHEMA or not 1<=len(plan["cases"])<=6:
        raise ValueError("Expected one to six bounded matched cohorts")
    seen=set()
    outcomes=[]
    for spec in plan["cases"]:
        item,ids=load_case(spec)
        identity=item["recording_sha256"]
        owned={(identity,uid) for uid in ids}
        if seen & owned:
            raise ValueError("Repeated selected occurrence")
        seen.update(owned)
        outcomes.append({"recording_sha256":identity,"role":spec["role"],"target_ids":sorted(ids)})
    if not any(x["role"]=="disagreement" for x in outcomes):
        raise ValueError("No material advisory path to exercise; return deterministic intake instead")
    frozen={"schema":PLAN_SCHEMA,"source_commit":args.expected_commit,
            "plan_sha256":sha(args.plan),"plan":plan,"cohorts":outcomes}
    dump(args.output,frozen)
    print(json.dumps({"freeze_sha256":sha(args.output),"cohorts":outcomes}))


def settings(item, resource, glossary):
    report=item["historical_review"]
    policy=report["review_policy"]
    if resource.fingerprint()!=report["resource_fingerprint"] or glossary.digest()!=report["glossary_digest"]:
        raise ValueError("Review resource or glossary differs from authenticated retained history")
    return TranslationReviewConfig(profile=report["profile"],style=report["style"],
        target_language=policy["target_language"],context_utterances_before=policy["context_before"],
        context_utterances_after=policy["context_after"],batch_size=report["batch_size"],
        base_url=resource.endpoint,model=resource.model,resource_fingerprint=resource.fingerprint(),
        api_key=resource.credential(),timeout_s=600.,max_tokens=policy["max_tokens"],
        temperature=policy["temperature"],reasoning_effort=policy["reasoning_effort"],
        wire_protocol=policy["wire_protocol"],thinking_budget=policy["thinking_budget"],
        context_mode=report["recording_context_receipts"][0]["representation"],
        context_max_bytes=160000,max_evidence_requests_per_batch=0)


def arm(client, item, ids, config, glossary, out, candidate):
    out.mkdir(mode=0o700,exist_ok=False)
    source=deepcopy(item["candidate_contract"])
    if not candidate:
        del source["source_interpretation"]["acquisition"][advisory.FIELD]
        del source["source_quality"]["source_recovery"][advisory.FIELD]
    rows=deepcopy(item["primary_rows"])
    wire=[]
    original=httpx.Client.send
    def observe(self, request, *args, **kwargs):
        if not request.url.path.endswith("/messages"):
            return original(self,request,*args,**kwargs)
        body=request.content
        entry={"request_hex":body.hex(),"request_sha256":hashlib.sha256(body).hexdigest()}
        wire.append(entry)
        response=original(self,request,*args,**kwargs)
        raw=response.read()
        entry.update(status=response.status_code,response_hex=raw.hex(),
                     response_sha256=hashlib.sha256(raw).hexdigest())
        return response
    kwargs={"source_language":source["source_language"],"config":config,"glossary":glossary,
        "text_client":client,"target_utterance_ids":ids,
        "checkpoint_path":out/"translation-review.checkpoint.json",
        "source_contract":source}
    try:
        with patch.object(httpx.Client,"send",observe):
            result, report=review_translated_utterances(rows,**kwargs)
        dump(out/"report.json",report)
        if rt.row_projection(result)!=rt.row_projection(rows) or [r["machine_translated_text"] for r in result]!=[r["machine_translated_text"] for r in rows]:
            raise ValueError("Source or primary MT mutated")
        if any(r!=old for old,r in zip(rows,result) if cu.uid(old) not in ids):
            raise ValueError("Read-only occurrence mutated")
        contract={**source,"utterances":result,"translation_review":report}
        rt.validate_interpretation(contract)
        dump(out/"translated.contract.json",contract)
        if report.get("resource_blocked_reason"):
            raise ResourceLifecycleError(report["resource_blocked_reason"],"Review resource unavailable")
        if report["status"]!="completed":
            return False
        checkpoint_sha=sha(kwargs["checkpoint_path"])
        class NoCalls:
            def complete(self,**kw):
                raise AssertionError("Completed continuation attempted inference")
        again,resume=review_translated_utterances(rows,**{**kwargs,"text_client":NoCalls()})
        if again!=result or resume["api_calls"] or sha(kwargs["checkpoint_path"])!=checkpoint_sha:
            raise ValueError("Current review continuation changed")
        dump(out/"resume.json",resume)
        render=render_subtitles(contract,output_dir=out,episode_stem="qualification",
            config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
        if render["no_renderable_dialogue"]:
            raise ValueError("No physical output")
        files={fmt:sha(path) for fmt,path in render["outputs"].items()}
        repeated=render_subtitles(contract,output_dir=out,episode_stem="qualification",
            config=SubtitleConfig(ass_layout="standard"),formats=("srt","ass"))
        if (files!={fmt:sha(path) for fmt,path in repeated["outputs"].items()}
                or any(render[k]!=repeated[k] for k in ("cue_lineage","srt_cue_lineage"))):
            raise ValueError("Frozen selected output did not reproduce")
        dump(out/"render.json",{"file_sha256":files,"render":render,"scope":"selected cohort plus unchanged primary context"})
        return bool(wire) and all(w.get("status")==200 for w in wire)
    finally:
        dump(out/"wire.json",wire)


def first_proposal(path):
    checkpoint = read(path)
    for wrapped in checkpoint["records"].values():
        record = wrapped["record"]
        if digest(record) != wrapped["sha256"]:
            raise ValueError("Invalid matched checkpoint record")
        for key, request in record["requests"].items():
            if digest(request) != key:
                raise ValueError("Invalid matched request digest")
            if request["stage"] == "proposal":
                return key, request
    raise ValueError("Missing actual initial proposal request")


def verify_initial_pair(baseline_dir, candidate_dir, item, ids):
    """Compare actual first normalized request/schema, not projected estimates."""
    bkey, baseline = first_proposal(baseline_dir/"translation-review.checkpoint.json")
    ckey, candidate = first_proposal(candidate_dir/"translation-review.checkpoint.json")
    expected = deepcopy(baseline["messages"])
    payload = json.loads(expected[-1]["content"])
    targets = payload["target_utterances"]
    if {r["utterance_id"] for r in targets} != ids:
        raise ValueError("Unexpected initial matched cohort")
    index, _ = advisory.review_index(item["candidate_contract"], item["primary_rows"])
    projection = advisory.project_targets(targets, index)
    if projection["included_observation_ids"]:
        marker = "For EACH target return evidence_request"
        if expected[0]["content"].count(marker) != 1:
            raise ValueError("Unexpected baseline proposal prompt")
        expected[0]["content"] = expected[0]["content"].replace(marker, advisory.GUIDANCE+" "+marker)
        expected[-1]["content"] = json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    if candidate["messages"] != expected or candidate["schema"] != baseline["schema"]:
        raise ValueError("Initial proposal differs beyond declared advisory projection")
    return {"baseline_request_sha256":bkey,"candidate_request_sha256":ckey,
            "projection":projection,"exact_declared_delta":True,
            "scope":"initial proposal; later comparisons depend on actual proposals"}


def run(args):
    verify(args.frozen,args.freeze_sha256)
    frozen=read(args.frozen)
    if frozen["schema"]!=PLAN_SCHEMA or frozen["source_commit"]!=args.expected_commit:
        raise ValueError("Wrong sealed experiment identity")
    specs=frozen["plan"]["cases"]
    cases=[load_case(spec) for spec in specs]
    resource=load_model_resources(args.model_resources).resolve("translation_review",resource_name=args.review_resource)
    glossary=load_glossary(args.glossary)
    configs=[settings(item,resource,glossary) for item,_ in cases]
    if len({c.reasoning_effort for c in configs})!=1:
        raise ValueError("Mixed managed reasoning configuration")
    out=Path(args.output)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    outcomes=[]
    with managed_text_client(ModelLifecycle(),resource,timeout_s=600.,
        reasoning_effort=configs[0].reasoning_effort,wire_protocol="ninfer_messages") as client:
        for i,((item,ids),cfg) in enumerate(zip(cases,configs)):
            for label in (("baseline","candidate") if i%2==0 else ("candidate","baseline")):
                arm_out = out/f"{i:02d}-{label}"
                try:
                    ok=arm(client,item,ids,cfg,glossary,arm_out,label=="candidate")
                except ResourceLifecycleError as exc:
                    outcomes.append({"case":i,"arm":label,"structural_pass":False,
                                     "error_type":type(exc).__name__,"resource_blocked":True})
                    dump(out/"outcomes.json",{"outcomes":outcomes,"production_admission":False})
                    raise
                except (ValueError,TypeError,KeyError,IndexError,AssertionError,httpx.HTTPError) as exc:
                    # Preserve actual wire and checkpoint; don't replay a
                    # completed inference solely because evidence checks fail.
                    dump(arm_out/"error.json",{"type":type(exc).__name__,"message":str(exc)[:500]})
                    ok=False
                outcomes.append({"case":i,"arm":label,"structural_pass":ok})
            try:
                proof=verify_initial_pair(out/f"{i:02d}-baseline",out/f"{i:02d}-candidate",item,ids)
                dump(out/f"{i:02d}-initial-pair.json",proof)
                pair_ok=True
            except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
                dump(out/f"{i:02d}-initial-pair-error.json",{"type":type(exc).__name__,"message":str(exc)[:500]})
                pair_ok=False
            outcomes.append({"case":i,"arm":"initial_pair","structural_pass":pair_ok})
    verify(args.frozen,args.freeze_sha256)
    for spec in specs:
        verify(spec["intake"],spec["intake_sha256"])
    authenticate_source(args.expected_commit)
    dump(out/"outcomes.json",{"outcomes":outcomes,"production_admission":False})
    if not all(x["structural_pass"] for x in outcomes):
        raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="mode",required=True)
    for name, fields in (
        ("intake",("archive","archive-sha256","translated-member","recovery-dir","activity","output")),
        ("freeze",("plan","output")),
        ("run",("frozen","freeze-sha256","model-resources","output"))):
        command=sub.add_parser(name)
        command.add_argument("--expected-commit",required=True)
        for field in fields:
            command.add_argument("--"+field,required=True)
        if name=="run":
            command.add_argument("--review-resource")
            command.add_argument("--glossary")
    args=parser.parse_args()
    authenticate_source(args.expected_commit)
    {"intake":intake,"freeze":freeze,"run":run}[args.mode](args)


if __name__=="__main__":
    main()
