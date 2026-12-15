"""Issue #97 refinement: physical admission before any native plan.

Offline counterfactuals are explicitly fixture-only, not ordinary semantic
selection, native evidence, or qualification of a new source interpretation.
The sole native runner and cost/lifecycle controls remain qualify_issue97.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import subprocess

from nvidia_transcribe import connected_units
from nvidia_transcribe.pressure_delivery import physical_snapshot
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.review_execution import comparison_ownership
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.subtitles import SubtitleConfig
from nvidia_transcribe.translation_review import review_translated_utterances
from scripts.evaluate_semantic_review import admit_baseline_contract
from scripts.issue97_physical import allocation_gain, seconds
from scripts.qualify_practical_review import (private_dir, stable_read, primary_rows,
                                               immutable, observe_runtime)
from scripts.reference_qc import require, read, sha_file, write_new, is_sha
from scripts.semantic_evidence import mt_inventory
from nvidia_transcribe.model_resources import load_model_resources

SCHEMA = "nemovox-97-physical-first/v1"
SLICE2_SHA = "5b4f0c629b8bb5d71742d4cd5f6af3f84386b5982a9168f56b2e66b059fdc119"
SLICE2_MANIFEST = "b035f823498f202da47422935ec636a441c3e7c3c54b02637b7f7d7e4e090894"
SLICE2_PLAN = "0283a376ec3f2865e19bf76260ebb832f871410702f70ff398d60d01ff0d1832"
PRIVATE_CASES_SHA = "256e9d869c2592d8f232fe6aab315ecbf7be48d2173813e07767f950a6912e14"
RETAINED = {
    "translated.contract.json":"1ad3db8595648a269b49c1b9f2e93c2a5b0312f9f315fc551f5bd86fb788baa8",
    "translation-review.checkpoint.json":"e3f36b89ebdf18f70d64a8f8134f5437218385784d3dc55fac72f0409edee607",
    "translation.checkpoint.json":"b9de771122668dbcecf5f9f33c0b66759da8d327a5335b5f6274bb875a35a633",
    "subtitles.metadata.json":"6c44b8077e84646ac8f20e3d8b03910083883d9d18f4224256197a0d11360316",
    "presentation.observations.json":"9a6c402511ba6c3ca43e8e58a3865632d31bf66ac9b5d98008a8695e1190787d",
    "emitted.en.srt":"40b7c10401b5e1350c51715cd2ed40c4b25db0b871e4473df2b12e2c24b0c0be",
    "emitted.en.ass":"5d1963974b19b6d9bffdf5ac720862cfd42c8a45b67e3d989691b5ea5fbdc4ad"}
EXPOSED_PAIRS = ("A11+A12+A13","A15+A17+A18","F01","F02","F06_a")

# Central-adjudicated offline evidence from Slice 3. The exact reviewed
# runtime-only commit below changes no fixed-text/render/semantic producer.
# This is scoped evidence reuse, not a general cross-version preflight waiver.
ACCEPTED_PREFLIGHT_COMMIT = "fb46ba5f993c4b5d63597a3a0be70594e72372e0"
ACCEPTED_PREFLIGHT_SHA = "86b86fa5fb8545251c411736a03a33dacc9b6510aad4d7d10af528ac8ffc1fe6"
RUNTIME_REFINEMENT_COMMIT = "5adaf0af32366f01f2a5127037f1982b83292a57"
REUSE_WRAPPER_PATHS = frozenset({
    "scripts/issue97_preflight.py", "scripts/qualify_issue97.py",
    "tests/test_issue97_physical_first.py", "docs/ISSUE_97_QUALIFICATION.md",
    ".handoff/issue-97/slice-3-runtime.md",
})


def accepted_slice2_plan(path):
    require(sha_file(path)==SLICE2_SHA,"Wrong accepted Slice 2 archive")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        names=[m.name for m in members]
        require(len(names)==len(set(names))==126 and
                all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                    and ".." not in PurePosixPath(m.name).parts
                    and str(PurePosixPath(m.name))==m.name for m in members),
                "Unsafe Slice 2 archive inventory")
        raw=t.extractfile("manifest.json").read()
        require(hashlib.sha256(raw).hexdigest()==SLICE2_MANIFEST,"Slice 2 manifest")
        items=json.loads(raw)["items"]
        require(set(items)==set(names)-{"manifest.json"},"Incomplete Slice 2 commitments")
        for name,item in items.items():
            raw=t.extractfile(name).read()
            require(len(raw)==item["size"] and hashlib.sha256(raw).hexdigest()==item["sha256"],
                    "Slice 2 member mismatch")
        raw=t.extractfile("plan/plan.json").read()
        require(hashlib.sha256(raw).hexdigest()==SLICE2_PLAN,"Slice 2 frozen plan")
        plan=json.loads(raw)
    require(sha_file(path)==SLICE2_SHA,"Slice 2 archive drift")
    return plan


def synthetic_scene(spec):
    """Authored dialogue structure only; synthetic MT is not specialist evidence."""
    rows=[]
    alternatives={}
    if "cases" in spec:
        specs=[{**c,"speaker":c["id"],"start":1.+10*i,"end":3.+10*i}
               for i,c in enumerate(spec["cases"])]
        duration=10.*len(specs)+2.
    else:
        specs=spec["rows"]
        duration=spec["duration"]
    for i,c in enumerate(specs):
        row={"id":c["id"],"source_text":c["source"],"speaker_id":c["speaker"],
             "source_start":c["start"],"source_end":c["end"],
             "machine_translated_text":c["primary"],"translated_text":c["primary"],
             "timestamp_provenance":{"backend":"moss_events","native_event_index":i,
                                     "timing_status":"observed_segment"}}
        rows.append(row)
        if c["proposal"] is not None:
            alternatives[c["id"]]=c["proposal"]
    for group in connected_units.nominate(rows):
        record={**connected_units.request_record(group,[]),
                "joint_mt":" ".join(r["machine_translated_text"] for r in group),
                "joint_input_tokens":1}
        for row in group:
            row["translation_unit_candidate"]=deepcopy(record)
    contract={"source":{"path":"authored.wav","duration_s":duration},
              "source_language":spec["language"],"utterances":rows}
    rows=primary_rows(contract)
    cohort={"label":spec["id"],"contract":contract,"rows":rows,
            "targets":list(alternatives),"language":spec["language"],"media_sha256":None,
            "render_config":{"ass_layout":"standard"},"observations":None,
            "scope":"authored synthetic; no real ASR or MT receipt"}
    return cohort,alternatives


def complete_groups(cohort):
    rows=cohort["rows"]
    targets=set(cohort["targets"])
    groups=[[connected_units.uid(rows[i]) for i in g] for g in connected_units.groups(rows)]
    require(all(not targets.intersection(g) or set(g)<=targets for g in groups),
            "Partial owned allocation")
    return [g for g in groups if set(g)<=targets]


def fixed_trial(cohort, alternatives, members):
    """Exercise canonical allocation binding using a labelled offline fixture.
    This artificial supported finding is ONLY a render counterfactual, never
    evidence that an alternative is semantically adequate or native-selected.
    Actual canonical downstream guards still apply.
    """
    from scripts.qualify_issue97 import Capture, config
    require(set(members)<=set(alternatives),"Missing fixed alternative")
    class Fixture(Capture):
        def complete(self, **wire):
            reply=super().complete(**wire)
            payload=json.loads(wire["messages"][-1]["content"])
            if "ordered_passage" in payload:
                aliases,_,_=comparison_ownership(payload,wire["response_format"]["schema"])
                body={"decisions":{key:{"findings":[{
                    "dimension":"meaning","criterion":"offline_counterfactual_only",
                    "source_basis":"Authored render fixture, not semantic adjudication.",
                    "materiality":"consequential","original":"deficient","proposal":"supported"}],
                    "reason":"Offline physical counterfactual only."} for key in aliases}}
                reply={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body)}}]}
            return reply
    model=Fixture(alternatives)
    rows,report=review_translated_utterances(deepcopy(cohort["rows"]),
        source_language=cohort["language"],config=config(),text_client=model,
        resume=False,target_utterance_ids=set(members),
        recording_media_sha256=cohort["media_sha256"],adaptive_semantics=False)
    require(report["status"]=="completed" and len(rows)==len(cohort["rows"]),
            "Offline counterfactual incomplete")
    for a,b in zip(cohort["rows"],rows,strict=True):
        require(immutable(a)==immutable(b),"Offline counterfactual changed source/MT")
        if connected_units.uid(a) not in members:
            require(a==b,"Offline counterfactual changed unowned row")
    connected_units.validate_selected_units(rows,require_complete=True)
    actual={connected_units.uid(r):r["translated_text"] for r in rows}
    admitted=all(actual[uid]==alternatives[uid] for uid in members)
    return rows,report,admitted,model.wires


def severe(snapshot,members):
    owners=set(members)
    return any(e["cps"]>25 and owners.intersection(e["ids"])
               for fmt in ("ass","srt") for e in snapshot[fmt]["events"])


def topology(snapshot,members):
    owners=set(members)
    return {"connected":len(members)>1,
            "split":any(sum(uid in e["ids"] for e in snapshot[fmt]["events"])>1
                        for fmt in ("ass","srt") for uid in owners),
            "merged":any(len(e["ids"])>1 and owners.intersection(e["ids"])
                         for fmt in ("ass","srt") for e in snapshot[fmt]["events"]),
            "overlap":any(owners.intersection(e["ids"]) and not owners.intersection(n["ids"])
                         and seconds(e["event"][0])<seconds(n["event"][1])
                         and seconds(n["event"][0])<seconds(e["event"][1])
                         for fmt in ("ass","srt") for e in snapshot[fmt]["events"]
                         for n in snapshot[fmt]["events"])}


def physical_trials(directory,cohort,alternatives,baseline=None):
    from scripts.qualify_issue97 import render_snapshot
    if baseline is None:
        baseline=render_snapshot(directory/"baseline",cohort,cohort["rows"],
                                 {"status":"disabled","translation_unit_schema":connected_units.SCHEMA})
    write_new(directory/"baseline-physical.json",baseline)
    records=[]
    for i,members in enumerate(complete_groups(cohort)):
        dest=private_dir(directory/f"trial-{i:02d}")
        is_severe=severe(baseline,members)
        shape=topology(baseline,members)
        record={"members":members,"baseline_severe":is_severe,"topology":shape,
                "scope":"hypothetical fixed text; no native or semantic acceptance"}
        if not is_severe:
            record["status"]="not_severe"
        else:
            rows,report,admitted,wires=fixed_trial(cohort,alternatives,members)
            write_new(dest/"fixture-selection.json",{"rows":rows,"report":report,
                "actual_wire":wires,"scope":"offline artificial assessment only"})
            if not admitted:
                record["status"]="canonical_guard_preserved"
            else:
                after=render_snapshot(dest/"render",cohort,rows,report)
                write_new(dest/"physical.json",after)
                record["gain"]=allocation_gain(baseline,after,members)
                record["status"]="physical_gain" if record["gain"]["physical_gain"] else "no_protected_gain"
        write_new(dest/"result.json",record)
        records.append(record)
    return records


def retained_trials(directory,root,private_cases):
    """Exact original job geometry, not reconstructed or guessed from CPS."""
    from scripts.qualify_issue97 import render_snapshot
    root=Path(root)
    for name,sha in RETAINED.items():
        require(sha_file(root/name)==sha,"Retained original mismatch")
    contract=stable_read(root/"translated.contract.json",RETAINED["translated.contract.json"])
    admit_baseline_contract(contract)
    mt=mt_inventory(contract,stable_read(root/"translation.checkpoint.json",RETAINED["translation.checkpoint.json"]))
    require(mt["state"]=="validated_with_checkpoint","Original MT authority")
    replay=replay_comparisons(contract,stable_read(root/"translation-review.checkpoint.json",
                                                 RETAINED["translation-review.checkpoint.json"]))
    metadata=stable_read(root/"subtitles.metadata.json",RETAINED["subtitles.metadata.json"])
    obs=stable_read(root/"presentation.observations.json",RETAINED["presentation.observations.json"])
    files={fmt:(root/f"emitted.en.{fmt}").read_bytes() for fmt in ("ass","srt")}
    actual=physical_snapshot(contract,metadata,files)
    doc=stable_read(private_cases,PRIVATE_CASES_SHA)
    require(doc["source_contract_sha256"]==RETAINED["translated.contract.json"],
            "Counterfactual contract binding")
    episode=metadata["episode_stem"]
    require(Path(metadata["files"]["ass"]).name==episode+".en.ass",
            "Retained episode/title binding")
    cohort={"label":"retained-exposed","contract":contract,"rows":contract["utterances"],
            "targets":[],"language":contract["source_language"],
            "media_sha256":contract["source"]["content_sha256"],
            "render_config":metadata["render_config"],"observations":obs,"episode_stem":episode}
    rerender=render_snapshot(directory/"retained-replay",cohort,cohort["rows"],contract["translation_review"])
    require(all(rerender[f]["sha256"]==actual[f]["sha256"] for f in ("ass","srt")),
            "Retained geometry not byte-reproduced; do not claim counterfactual equivalence")
    by_owner={d["owner"]:d for d in replay["decisions"]}
    by_id={connected_units.uid(r):r for r in cohort["rows"]}
    trials=[]
    for case in doc["cases"]:
        owner=by_owner[case["owner"]]
        members=case["members"]
        require([a["id"] for a in owner["allocation"]]==members
                and [by_id[uid]["source_text"] for uid in members]==case["source"]
                and [by_id[uid]["translated_text"] for uid in members]==case["selected"],
                "Private counterfactual source/selection drift")
        trial={**cohort,"targets":members}
        dest=private_dir(directory/f"exposed-{len(trials):02d}")
        results=physical_trials(dest,trial,dict(zip(members,case["compact"],strict=True)),baseline=actual)
        trials.extend(results)
    require(all(sha_file(root/name)==sha for name,sha in RETAINED.items()),"Retained original changed")
    return trials


def capture_pairs(cohort,alternatives):
    from scripts.qualify_issue97 import Capture, config, matched_pair
    capture=Capture(alternatives)
    _,report=review_translated_utterances(deepcopy(cohort["rows"]),
        source_language=cohort["language"],config=config(),text_client=capture,
        resume=False,target_utterance_ids=set(cohort["targets"]),adaptive_semantics=True)
    require(report["status"]=="completed" and len(capture.wires)==1,
            "Frozen fixed-alternative canonical capture")
    return matched_pair(cohort["label"],capture.wires[0],candidate_present=True)


def artifact_inventory(root):
    """Bind actual offline rendered bytes and diagnostic records, not just summary."""
    root=Path(root)
    items={}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(),"Symlink in private preflight")
        if path.is_dir():
            continue
        require(path.is_file(),"Nonregular preflight artifact")
        name=path.relative_to(root).as_posix()
        if name in ("preflight.json","preflight-manifest.json"):
            continue
        items[name]={"size":path.stat().st_size,"sha256":sha_file(path)}
    return items


def verify_artifacts(path,document):
    root=Path(path).parent
    manifest=stable_read(root/"preflight-manifest.json",document["artifact_manifest_sha256"])
    require(manifest["items"]==artifact_inventory(root),"Offline preflight artifact drift")


def preflight(args):
    from scripts.qualify_issue97 import source, safe_root, retained_excerpts, matched_pair
    identity=source(args.root,args.commit)
    root=safe_root(args.output)
    retained_excerpts(args.slice1_archive)
    old=accepted_slice2_plan(args.slice2_archive)
    fixture=Path(args.root)/".handoff/issue-97/slice-3-synthetic.json"
    suite=read(fixture)
    require(suite["schema"]=="nemovox-97-refinement-synthetic/v1","Synthetic fixture schema")
    pairs=[]
    for spec in suite["packs"]:
        cohort,alternatives=synthetic_scene(spec)
        pairs.append(capture_pairs(cohort,alternatives))
    prior={p["label"]:p for p in old["pairs"]}
    for label in EXPOSED_PAIRS:
        pair=matched_pair(label,prior[label]["control"],candidate_present=False)
        pair["exposed"]=True
        pair["prior_plan_sha256"]=SLICE2_PLAN
        pairs.append(pair)
    qualified=[]
    records=[]
    for spec in suite["physical"]:
        cohort,alternatives=synthetic_scene(spec)
        # Exact fixed alternatives, not new native generation, precede render admission.
        dest=private_dir(root/spec["id"])
        results=physical_trials(dest,cohort,alternatives)
        records.append({"label":spec["id"],"results":results})
        good=[x for x in results if x["status"]=="physical_gain"]
        if good:
            qualified.append((cohort,alternatives,good))
    # Predeclared preference: complete mixed pack first, then connected,
    # then split boundary. No post-inference specimen substitution.
    preference={"compact-pack":0,"connected-boundary":1,"split-boundary":2}
    qualified.sort(key=lambda x:preference[x[0]["label"]])
    independent_shapes={k for _,_,good in qualified for x in good
                        for k,v in x["topology"].items() if v}
    controls=[]
    for spec in suite["controls"]:
        cohort,alternatives=synthetic_scene(spec)
        dest=private_dir(root/spec["id"])
        controls.append({"label":spec["id"],"results":physical_trials(dest,cohort,alternatives)})
    # Never promote a protected control into the positive cohort.
    retained=[]
    retained_status="authenticated"
    try:
        retained=retained_trials(private_dir(root/"retained"),args.retained_root,args.private_cases)
    except (ValueError,OSError,KeyError,TypeError) as exc:
        retained_status="blocked"
        write_new(root/"retained-blocker.json",{"error_type":type(exc).__name__,"error":str(exc)})
    # Preserve independently obtained synthetic evidence even if the original
    # retained-input/renderer gate is blocked. No native spend in that case.
    gate=(retained_status=="authenticated" and bool(qualified)
          and bool(independent_shapes & {"split","connected","merged"}))
    cohorts=[]
    if gate:
        cohort,alternatives,good=qualified[0]
        # A single contiguous canonical realization batch. All predeclared
        # targets remain; unadmitted severe or no-op cases are protected controls.
        pairs.append(capture_pairs(cohort,alternatives))
        cohorts=[cohort]
    manifest={"schema":"nemovox-97-preflight-artifacts/v1","items":artifact_inventory(root)}
    write_new(root/"preflight-manifest.json",manifest)
    result={"schema":SCHEMA,"source":identity,"source_commit":args.commit,
            "artifact_manifest_sha256":sha_file(root/"preflight-manifest.json"),
            "fixture_sha256":sha_file(fixture),"slice2_plan_sha256":SLICE2_PLAN,
            "private_cases_sha256":PRIVATE_CASES_SHA,"synthetic_trials":records,
            "retained_trials":retained,"retained_status":retained_status,
            "protected_controls":controls,"physical_gate":gate,"pairs":pairs,"cohorts":cohorts,
            "scope":"offline actual emitted geometry; fixture selection is not native or independent semantics"}
    write_new(root/"preflight.json",result)
    print(json.dumps({"physical_gate":gate,"synthetic_admitted":len(qualified),
                      "retained_gains":sum(x["status"]=="physical_gain" for x in retained),
                      "preflight_sha256":sha_file(root/"preflight.json")}))
    require(gate,"No qualified actual severe-pressure control; no native plan")


def natural_admission(spec,directory):
    """Admit a single previously unseen family, before any candidate output.
    Select first chronological severe complete allocation with an adjacent
    independent group; no candidate English, answer key or outcome selection.
    """
    from scripts.qualify_issue97 import natural_input,render_snapshot
    inventory=stable_read(spec["exposure_inventory"],spec["exposure_inventory_sha256"])
    exposed=inventory["parent_sha256"]
    require(inventory.get("complete_for_prior_evaluation") is True
            and isinstance(exposed,list) and all(is_sha(x) for x in exposed)
            and len(exposed)==len(set(exposed))
            and "be7038164f4280e2fcd355f17d9ebad8195afdaffd891998c462e309d53bf766" in exposed
            and is_sha(spec.get("parent_media_sha256")) and spec["parent_media_sha256"] not in exposed
            and is_sha(spec.get("media_sha256")) and spec["media_sha256"] not in exposed
            and isinstance(spec.get("exposure_basis"),str) and spec["exposure_basis"].strip()
            and spec.get("exposure_status")=="unseen_independently_screened",
            "Natural parent/exposure commitment missing or exposed")
    require(sha_file(spec["parent_media"])==spec["parent_media_sha256"]
            and sha_file(spec["media"])==spec["media_sha256"],"Natural parent/clip digest mismatch")
    c=stable_read(spec["contract"],spec["contract_sha256"])
    require(type(spec["clip_start_s"]) in (int,float) and 0<=spec["clip_start_s"]
            and type(spec["clip_duration_s"]) in (int,float) and 0<spec["clip_duration_s"]<=180
            and 0<c["source"]["duration_s"]<=180.5
            and abs(c["source"]["duration_s"]-spec["clip_duration_s"])<=0.5
            and c["source_language"]==spec["source_language"]
            and c["source"]["content_sha256"]==spec["media_sha256"],
            "Natural acquisition bound or source identity")
    if spec["media_sha256"]==spec["parent_media_sha256"]:
        require(spec["clip_start_s"]==0,"Uncropped media must start at zero")
    meta=stable_read(spec["metadata"],spec["metadata_sha256"])
    emitted={}
    for fmt in ("ass","srt"):
        path=Path(spec[fmt])
        require(path.resolve().is_relative_to(Path(spec["contract"]).resolve().parent)
                and sha_file(path)==spec[fmt+"_sha256"],"Natural emitted file binding")
        emitted[fmt]=path.read_bytes()
    actual=physical_snapshot(c,meta,emitted)
    write_new(directory/"acquired-physical.json",actual)
    rows=primary_rows(c)
    groups=[[connected_units.uid(rows[i]) for i in g] for g in connected_units.groups(rows)]
    require(len(groups)>=2,"No two complete natural allocations")
    # Reuse canonical admission/MT/metadata validation with a temporary pair
    # of actual adjacent groups; no inference or score is produced here.
    cohort=natural_input({**spec,"target_ids":groups[0]+groups[1]})
    cohort["episode_stem"]=meta["episode_stem"]
    snapshot=render_snapshot(directory/"primary-render",cohort,rows,
                             {"status":"disabled","translation_unit_schema":connected_units.SCHEMA})
    write_new(directory/"primary-physical.json",snapshot)
    for i,g in enumerate(groups):
        if not severe(snapshot,g) or not severe(actual,g):
            continue
        pair=groups[i:i+2] if i+1<len(groups) else groups[i-1:i+1]
        targets=[uid for block in pair for uid in block]
        owned=set(targets)
        if len(targets)>6 or any(owned.intersection(e["ids"]) and not set(e["ids"])<=owned
                for f in ("ass","srt") for e in snapshot[f]["events"]):
            continue
        if any({uid for e in snapshot[f]["events"] for uid in e["ids"] if uid in owned}!=owned
               or any(owned.intersection(e["ids"]) for e in snapshot[f]["nondisplay"])
               for f in ("ass","srt")):
            continue
        cohort["targets"]=targets
        cohort["input_commitments"]["parent_media_sha256"]=spec["parent_media_sha256"]
        cohort["input_commitments"]["exposure_inventory_sha256"]=spec["exposure_inventory_sha256"]
        cohort["input_commitments"]["media_sha256"]=spec["media_sha256"]
        cohort["natural_exposure_scope"]="host-attested screen against frozen prior parent inventory"
        cohort["preflight_severe_members"]=g
        write_new(directory/"admission.json",{"status":"admitted","targets":targets,
                  "severe_members":g,"parent_media_sha256":spec["parent_media_sha256"],
                  "scope":"primary geometry only; compact adequacy remains unassessed"})
        return cohort
    write_new(directory/"admission.json",{"status":"no_complete_severe_opportunity"})
    return None


def preflight_source_binding(args, document):
    """Retain the actual producing SHA; admit only the reviewed runtime delta."""
    producer = document["source_commit"]
    require(document["source"]["commit"] == producer, "Physical preflight producer identity")
    if producer == args.commit:
        return {"producer_commit": producer, "execution_commit": args.commit, "mode": "exact"}
    require(producer == ACCEPTED_PREFLIGHT_COMMIT and args.preflight_sha256 == ACCEPTED_PREFLIGHT_SHA,
            "Unadmitted cross-source physical preflight")
    root = Path(args.root).resolve(strict=True)
    require(Path(__file__).resolve().is_relative_to(root/"scripts"), "Preflight import drift")
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor",
                    RUNTIME_REFINEMENT_COMMIT, args.commit], check=True)
    raw = subprocess.check_output(["git", "-C", str(root), "diff", "--no-renames",
        "--name-only", "-z", RUNTIME_REFINEMENT_COMMIT, args.commit, "--"])
    changed = set(x.decode("utf-8") for x in raw.split(b"\0") if x)
    require(all(p in REUSE_WRAPPER_PATHS or p.startswith(".handoff/issue-97/evidence/")
                for p in changed), "Physical producer changed beyond reviewed runtime refinement")
    return {"producer_commit": producer, "execution_commit": args.commit,
            "mode": "accepted_runtime_only_reuse", "reviewed_runtime_commit": RUNTIME_REFINEMENT_COMMIT}


def validate_preflight_binding(args,plan):
    p=stable_read(args.preflight,args.preflight_sha256)
    require(p["schema"]==SCHEMA and p["physical_gate"] is True
            and plan.get("preflight_sha256")==args.preflight_sha256
            and plan["pairs"]==p["pairs"] and plan["cohorts"][:1]==p["cohorts"]
            and len(p["cohorts"])==1,"Physical-first plan/preflight identity mismatch")
    require(plan.get("preflight_source")==preflight_source_binding(args,p),
            "Physical-first producer binding mismatch")
    verify_artifacts(args.preflight,p)


def prepare_refinement(args):
    from scripts.qualify_issue97 import source,safe_root,SCHEMA as PLAN_SCHEMA,LIMITS,ARMS
    execution=source(args.root,args.commit)
    frozen=stable_read(args.preflight,args.preflight_sha256)
    require(frozen["schema"]==SCHEMA
            and frozen["physical_gate"] is True and len(frozen["cohorts"])==1,
            "Physical preflight required")
    producer_binding=preflight_source_binding(args,frozen)
    verify_artifacts(args.preflight,frozen)
    root=safe_root(args.output)
    cohorts=deepcopy(frozen["cohorts"])
    natural_status="not_available"
    if args.natural_spec:
        require(args.natural_spec_sha256 is not None,"Natural spec commitment")
        spec=stable_read(args.natural_spec,args.natural_spec_sha256)
        write_new(root/"natural-spec.json",spec)
        natural=natural_admission(spec,private_dir(root/"natural"))
        if natural is not None:
            cohorts.append(natural)
            natural_status="admitted"
        else:
            natural_status="no_complete_severe_opportunity"
    else:
        require(args.natural_spec_sha256 is None,"Natural spec missing")
    registry_sha=sha_file(args.registry)
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    runtime=observe_runtime(resource,root/"runtime-observation.json")
    require(sha_file(args.registry)==registry_sha,"Registry drift")
    pairs=frozen["pairs"]
    require(2*len(pairs)<=LIMITS["matched"],"Matched comparator ceiling")
    plan={"schema":PLAN_SCHEMA,"source":execution,"source_commit":args.commit,
          "registry_sha256":registry_sha,"runtime":runtime,"limits":LIMITS,
          "preflight_sha256":args.preflight_sha256,"preflight_source":producer_binding,
          "pairs":pairs,"cohorts":cohorts,
          "arms":list(ARMS),"native_natural_status":natural_status,
          "scope":"physical-first frozen before candidate inference; no answer keys"}
    write_new(root/"plan.json",plan)
    print(json.dumps({"plan_sha256":sha_file(root/"plan.json"),"matched_pairs":len(pairs),
                      "cohorts":len(cohorts),"native_natural_status":natural_status}))


def paired_owner_delivery(directory,cohort,arms):
    """Diagnostic one-owner substitutions from actual selected rows.
    No synthetic semantic decision or production promotion is made here.
    Whole combined delivered output remains separate authoritative evidence.
    """
    from scripts.qualify_issue97 import render_snapshot
    a=arms["control"]["selected"]
    b={connected_units.uid(r):r for r in arms["integrated"]["selected"]}
    dest=private_dir(directory/"owner-counterfactuals")
    results=[]
    for i,members in enumerate(complete_groups(cohort)):
        own=set(members)
        rows=[deepcopy(b[connected_units.uid(r)] if connected_units.uid(r) in own else r) for r in a]
        require(all(immutable(x)==immutable(y) for x,y in zip(a,rows,strict=True)),
                "Mixed diagnostic changed immutable inputs")
        connected_units.validate_selected_units(rows,require_complete=True)
        snap=render_snapshot(dest/f"owner-{i:02d}",cohort,rows,{})
        write_new(dest/f"owner-{i:02d}.json",snap)
        results.append({"members":members,
                        "gain":allocation_gain(arms["control"]["physical"],snap,members),
                        "scope":"mixed actual selections; physical-only diagnostic, not ordinary integrated delivery"})
    return results
