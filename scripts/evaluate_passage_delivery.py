"""A4 matched passage/disposition experiment, reusing authenticated A3 inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import os
import subprocess
import tarfile
from copy import deepcopy
from nvidia_transcribe import subtitles
from scripts import qualify_reference_modality as a3
from scripts import evaluate_delivery_disposition as a
from scripts import passage_delivery as p

A3_HEAD="ec8807899420262ddec2cd904d05d52a3dfea154"
ARCHIVE="208a84168334286f72c0fdfdb7251f6d7a04c4f2d14bd7d54727e3701829ba71"
MANIFEST="accc7540c851160f3c93dcd22ec4bc41d9c71b5773c7341542e1036b364dcbbf"
COHORT="a16978e662f1de7ae55719540999328a6f33b24c277718ca7fc92c6a80e92ad2"
SCHEMA="nemovox-passage-delivery/v1"
sha=a3.sha
read=a3.read
write=a3.write


def identity(expected):
    return {**a3.identity(expected),"a4_runner_sha256":sha(__file__),
            "a4_policy_sha256":sha(p.__file__),
            "a4_reference_sha256":sha(Path(__file__).with_name("passage_reference.py")),
            "a4_audio_sha256":sha(Path(__file__).with_name("passage_audio.py"))}


def authenticate(root):
    root=Path(root)
    if sha(root/"MANIFEST.json")!=MANIFEST or sha(root/"cohort.json")!=COHORT:
        raise ValueError("A3 manifest/cohort digest mismatch")
    manifest=read(root/"MANIFEST.json")["members"]
    expected=set(manifest)|{"MANIFEST.json","SHA256SUMS"}
    paths=list(root.rglob("*"))
    if any(x.is_symlink() for x in paths) or {x.relative_to(root).as_posix() for x in paths if x.is_file()}!=expected:
        raise ValueError("Unexpected A3 inventory")
    for name,item in manifest.items():
        path=root/name
        if path.stat().st_size!=item["bytes"] or sha(path)!=item["sha256"]:
            raise ValueError("A3 payload mismatch: "+name)
    checks={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split("  ",1)
        if name in checks or name not in expected-{"SHA256SUMS"} or sha(root/name)!=digest:
            raise ValueError("A3 checksum mismatch")
        checks[name]=digest
    if len(expected)!=669 or len(manifest)!=667 or set(checks)!=expected-{"SHA256SUMS"}:
        raise ValueError("A3 incomplete checksum inventory")
    return read(root/"cohort.json")


def unpack(path,out):
    if Path(path).stat().st_size!=7283632 or sha(path)!=ARCHIVE:
        raise ValueError("Wrong A3 predecessor archive")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        names=set()
        for x in members:
            name=PurePosixPath(x.name)
            if not x.isfile() or name.is_absolute() or ".." in name.parts or str(name)!=x.name or x.name in names:
                raise ValueError("Unsafe A3 archive member")
            names.add(x.name)
        if len(names)!=669:
            raise ValueError("Unexpected A3 archive count")
        Path(out).mkdir(mode=0o700)
        t.extractall(out,filter="data")
    authenticate(out)


def historical_source(old,now):
    keys=("renderer_sha256","runner_sha256","policy_sha256","a3_runner_sha256","a3_alignment_sha256")
    if old["head"]!=A3_HEAD or any(old[k]!=now[k] for k in keys):
        raise ValueError("Prior evaluated source identity mismatch")


def prior_case(root,case,expected):
    root=Path(root)
    cohort=authenticate(root)
    source=identity(expected)
    historical_source(cohort["source"],source)
    item=next(x for x in cohort["cases"] if x["case_id"]==case)
    seal=a3.checked(root/case/"reference-seal.json",item["reference_seal_sha256"])
    cand=a3.checked(root/case/"candidate/candidate.json",item["candidate_sha256"])
    if seal["candidate_sha256"]!=item["candidate_sha256"] or cand["parent_media_sha256"]!=item["parent_media_sha256"]:
        raise ValueError("A3 case binding mismatch")
    return item,seal,cand


def rehydrate(root,case,out,expected,media=None):
    root,out=Path(root),Path(out)
    item,seal,cand=prior_case(root,case,expected)
    source=root/case/"reference"
    rec=read(source/"isolation-receipt.json")
    doc=read(source/"inspection.json")
    parent=Path(media or doc["media"]).resolve(strict=True)
    if sha(parent)!=cand["parent_media_sha256"] or rec["audio_sha256"]!=cand["audio_sha256"]:
        raise ValueError("Original media or isolated digest mismatch")
    out.mkdir(mode=0o700)
    dest=out/"candidate"
    dest.mkdir(mode=0o700)
    # Same original extraction command, only authenticated relocated input
    # and fresh output path changed. No reference stream enters this command.
    command=list(rec["command"])
    command[command.index("-i")+1]=str(parent)
    command[-1]=str(dest/"input.wav")
    subprocess.run(command,check=True,capture_output=True)
    wav=dest/"input.wav"
    if sha(wav)!=cand["audio_sha256"] or a3.pcm(wav)!=rec["pcm"] or sha(parent)!=cand["parent_media_sha256"]:
        raise ValueError("Rehydration changed isolated audio or original media")
    rebound={**cand,"source":a3.identity(expected)}
    write(dest/"candidate.json",rebound)
    # New candidate metadata explicitly bound to prior immutable source, not
    # silently substituting a fresh A3 freeze. References remain in prior root.
    write(out/"rehydration.json",{"schema":SCHEMA,"source":identity(expected),"case_id":case,
          "prior_candidate_sha256":item["candidate_sha256"],"candidate_sha256":sha(dest/"candidate.json"),
          "parent_media_sha256":cand["parent_media_sha256"],"audio_sha256":sha(wav),
          "pcm":a3.pcm(wav),"command":command})


def load_capture(path,cand,source,case,expected_candidate):
    path=Path(path)
    cap=read(path/"capture.json")
    if cap["case_id"]!=case or cap["candidate_sha256"]!=expected_candidate:
        raise ValueError("Capture candidate binding mismatch")
    if cap["source"]["head"]==A3_HEAD:
        historical_source(cap["source"],source)
    elif cap["source"]!={k:v for k,v in source.items() if not k.startswith("a4_")}:
        raise ValueError("New capture source identity mismatch")
    for name,h in cap["files"].items():
        if sha(path/name)!=h:
            raise ValueError("Captured artifact changed: "+name)
    rec=read(path/"recording.contract.json")
    raw=read(path/"speech-activity.raw.json") if cap["detector_admitted"] else None
    if (rec["source"]["content_sha256"]!=cand["audio_sha256"] or
            rec["native_dialogue"]["decoded_duration_s"]!=cand["duration"]):
        raise ValueError("Recording does not bind isolated audio")
    native,tracks,duration=a.admit(rec,rec,raw)
    manifest=read(path/"native-manifest.json")
    from nvidia_transcribe.moss_recording import build_native_recording
    if (manifest["recording_sha256"]!=sha(path/"recording.contract.json")
            or manifest["generation_file_sha256"]!=sha(path/"native-dialogue.raw.json")
            or build_native_recording(rec["source"],rec["source_language"],manifest["key"]["resource"],
                                     read(path/"native-dialogue.raw.json"),duration,
                                     rec["native_dialogue"]["audio_sha256"])!=rec):
        raise ValueError("Native generation reconstruction failed")
    return cap,rec,raw,native,tracks,duration


def same_render(first,second):
    # Live tuples and archived JSON arrays are identical serialized evidence.
    def normalized(r):
        return json.dumps({"output_sha256":r["output_sha256"],"physical":r["physical"],
                           "accounting":r["accounting"],
                           "lineage":{k:r["result"][k] for k in ("cue_lineage","srt_cue_lineage")}},
                          ensure_ascii=False,sort_keys=True,allow_nan=False)
    return normalized(first)==normalized(second)


def render_experiment(path,contract,proposals,out):
    path,out=Path(path),Path(out)
    cfg=subtitles.SubtitleConfig(**read(path/"subtitle-config.json"))
    obs=read(path/"presentation.observations.json") if (path/"presentation.observations.json").is_file() else None
    historical=read(path/"render/report.json")["cases"][0]["arms"]["retain"]["first"]
    # Same stem is required for byte equality (ASS title includes stem).
    baseline=a.render_arm(contract,cfg,obs,set(),out/"retain/first","a3")
    repeat=a.render_arm(contract,cfg,obs,set(),out/"retain/repeat","a3")
    control_match=(same_render(baseline,historical) and same_render(baseline,repeat)
                  and all(sha(path/("public."+fmt))==baseline["output_sha256"][fmt] for fmt in ("srt","ass")))
    result={"baseline_match":control_match,"retain":baseline,"retain_repeat":repeat,"arms":{}}
    if not control_match:
        return result
    for name in ("unit_mark","passage_mark"):
        ids=proposals["marks"][name]
        # Preserve distinct contrasts but avoid rerendering identical decisions.
        match=next((r for r in result["arms"].values() if r["proposed"]==ids),None)
        if match is not None:
            result["arms"][name]={**match,"reused_identical_mark_set":True}
            continue
        if not ids:
            result["arms"][name]={"proposed":ids,"first":baseline,"repeat":repeat,"deterministic":True,
                                  "comparison":p.compare_mark(baseline,baseline,ids,cfg)}
            continue
        try:
            first=p.render_mark(contract,cfg,obs,ids,out/name/"first")
            again=p.render_mark(contract,cfg,obs,ids,out/name/"repeat")
            result["arms"][name]={"proposed":ids,"first":first,"repeat":again,
                                 "deterministic":same_render(first,again),
                                 "comparison":p.compare_mark(baseline,first,ids,cfg)}
        except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
            result["arms"][name]={"proposed":ids,"error":repr(exc),"deterministic":False}
    return result


def candidate(root,case,out,expected,*,fresh_capture=None,rebound=None,selected_capture=None):
    root,out=Path(root),Path(out)
    item,seal,cand=prior_case(root,case,expected)
    source=identity(expected)
    if case=="c03":
        if not fresh_capture or not rebound:
            raise ValueError("Reserved c03 requires fresh reference-isolated capture")
        re=read(Path(rebound)/"rehydration.json")
        new=read(Path(rebound)/"candidate/candidate.json")
        if (re["source"]!=source or re["prior_candidate_sha256"]!=item["candidate_sha256"]
                or re["candidate_sha256"]!=sha(Path(rebound)/"candidate/candidate.json")
                or new["audio_sha256"]!=cand["audio_sha256"] or new["duration"]!=cand["duration"]
                or new["source"]!=a3.identity(expected)):
            raise ValueError("Reserve rehydration identity mismatch")
        cap_path=Path(fresh_capture)
        cand_sha=re["candidate_sha256"]
    else:
        if fresh_capture or rebound:
            raise ValueError("Exposed native cases reuse exact A3 capture")
        cap_path=root/(case+"-capture")
        cand_sha=item["candidate_sha256"]
    cap,rec,raw,native,tracks,duration=load_capture(cap_path,cand,source,case,cand_sha)
    native_proposals=p.proposals(rec,native,tracks,duration)
    if native_proposals["legacy_decisions"]!=cap["decision_ledger"]:
        raise ValueError("Legacy native decision replay mismatch")
    out.mkdir(mode=0o700)
    files={}
    def copy(name,path):
        target=out/name
        target.write_bytes(Path(path).read_bytes())
        files[name]=sha(target)
    copy("recording.contract.json",cap_path/"recording.contract.json")
    copy("native-manifest.json",cap_path/"native-manifest.json")
    copy("native-dialogue.raw.json",cap_path/"native-dialogue.raw.json")
    if raw:
        copy("speech-activity.raw.json",cap_path/"speech-activity.raw.json")
    result={"schema":SCHEMA,"source":source,"case_id":case,"prior_cohort_sha256":COHORT,
            "prior_reference_seal_sha256":item["reference_seal_sha256"],"prior_candidate_sha256":item["candidate_sha256"],
            "input_capture_sha256":sha(cap_path/"capture.json"),"native":native_proposals,"files":files,
            "suppression":"unexercised; no qualified independent editorial disposition supplied"}
    spath=Path(selected_capture) if selected_capture else (root/"c01-selected-capture" if case=="c01" else None)
    if spath:
        sc,srec,sraw,snative,stracks,sduration=load_capture(spath,cand,source,case,cand_sha)
        if rec!=srec or raw!=sraw or not sc["selected_render"]["public_retain_match"]:
            raise ValueError("Selected comparator changed original recording/activity or public retain failed")
        contract=read(spath/"translated.contract.json")
        a.admit(contract,rec,raw)
        proposals=p.proposals(contract,native,tracks,duration)
        prior_report=read(spath/"render/report.json")
        if proposals["legacy_decisions"]!=prior_report["cases"][0]["decision_ledger"]:
            raise ValueError("Legacy selected decision replay mismatch")
        physical=render_experiment(spath,contract,proposals,out/"physical")
        result["selected"]={"capture_sha256":sha(spath/"capture.json"),"proposals":proposals,"physical":physical}
        for name in ("translated.contract.json","subtitle-config.json","presentation.observations.json",
                     "public.ass","public.srt","public-subtitles.metadata.json"):
            if (spath/name).is_file():
                copy(name,spath/name)
        for path in (out/"physical").rglob("*"):
            if path.is_file():
                files[path.relative_to(out).as_posix()]=sha(path)
    write(out/"candidate-report.json",result)
    print(sha(out/"candidate-report.json"))


def audio_score(root,case,candidate_path,digest,packet,plan_sha,alternate,out,expected):
    """Post-hoc compare alternate and native lexical hypotheses on fixed
    source windows. Reference text is never supplied to recognizers."""
    from scripts import passage_audio as audio
    from scripts import passage_reference as evaluation
    root,candidate_path,packet,out=map(Path,(root,candidate_path,packet,out))
    item,seal,cand=prior_case(root,case,expected)
    report=a3.checked(candidate_path/"candidate-report.json",digest)
    if report["source"]!=identity(expected) or report["case_id"]!=case:
        raise ValueError("A4 candidate identity mismatch")
    plan=audio.verify(packet,plan_sha)
    native_path=candidate_path/"recording.contract.json"
    if (plan["case_id"]!=case or plan["recording_sha256"]!=sha(native_path)
            or sha(native_path)!=report["files"]["recording.contract.json"]
            or plan["parent_audio_sha256"]!=cand["audio_sha256"]):
        raise ValueError("Window/native identity mismatch")
    obs=read(alternate)
    if obs["schema"]!=audio.SCHEMA or obs["plan_sha256"]!=plan_sha or obs["device"]!="cpu":
        raise ValueError("Alternate receipt identity mismatch")
    windows={x["id"]:x for x in plan["windows"]}
    outcomes={x["window"]:x for x in obs["outcomes"]}
    if len(outcomes)!=len(obs["outcomes"]) or set(outcomes)!=set(windows):
        raise ValueError("Incomplete alternate observation inventory")
    native=read(native_path)["utterances"]
    by_id={r["id"]:r for r in native}
    mod=read(root/case/"reference/modality-annotated.json")
    results=[]
    for uid,w in windows.items():
        r=outcomes[uid]
        if r["audio_sha256"]!=w["sha256"]:
            raise ValueError("Alternate audio mismatch")
        start,end=w["start_sample"]/w["rate"],w["end_sample"]/w["rate"]
        # Use the same fully contained cue inventory, expose partial boundary
        # cues and any native/alternate observation overlapping them.
        contained=[c for c in mod if c["mode"]!="non_dialogue" and start<=c["start"]<c["end"]<=end]
        boundary=[c["id"] for c in mod if c["mode"]!="non_dialogue" and c not in contained
                  and c["start"]<end and c["end"]>start]
        selected=[x for x in native if x.get("source_start") is not None
                  and x["source_start"]<end and x["source_end"]>start]
        alt=[]
        for i,x in enumerate(r.get("segments",[])):
            if not 0<=x["start"]<x["end"]<=end-start+.1:
                raise ValueError("Alternate segment outside authenticated window")
            alt.append({"id":f"alt-{i:03d}","source_text":x["text"],
                        "source_start":start+x["start"],"source_end":start+x["end"]})
        results.append({"window":uid,"fixed_owners":w["owners"],"interval":[start,end],
                       "boundary_reference_ids":boundary,"status":r["status"],
                       "native":evaluation.groups(selected,contained,seal["same_language"]),
                       "alternate":evaluation.groups(alt,contained,seal["same_language"]) if r["status"]=="executed" else [],
                       "note":"Compare corresponding cue groups and boundary inventory; no pooled accuracy or automatic label."})
    write(out,{"schema":SCHEMA,"source":identity(expected),"case_id":case,"candidate_sha256":digest,
               "plan_sha256":plan_sha,"alternate_sha256":sha(alternate),
               "same_language":seal["same_language"],"windows":results})


def interpret(root,case,candidate_path,digest,packet,plan_sha,alternate,resources,out,expected):
    """Matched passage MT diagnostic: native concatenation vs independent ASR.
    No reference input, selected meaning or production timing is overwritten.
    """
    from scripts import passage_audio as audio
    from nvidia_transcribe.translation import TranslationConfig, translate_utterances
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle
    root,candidate_path,packet,out=map(Path,(root,candidate_path,packet,out))
    item,seal,cand=prior_case(root,case,expected)
    source=identity(expected)
    report=a3.checked(candidate_path/"candidate-report.json",digest)
    if report["source"]!=source or report["case_id"]!=case:
        raise ValueError("A4 candidate identity mismatch")
    plan=audio.verify(packet,plan_sha)
    native_path=candidate_path/"recording.contract.json"
    if (plan["case_id"]!=case or plan["recording_sha256"]!=sha(native_path)
            or sha(native_path)!=report["files"]["recording.contract.json"]
            or plan["parent_audio_sha256"]!=cand["audio_sha256"]):
        raise ValueError("Window/native identity mismatch")
    doc=read(alternate) if alternate else None
    if doc is not None and (doc["schema"]!=audio.SCHEMA or doc["plan_sha256"]!=plan_sha or doc["device"]!="cpu"):
        raise ValueError("Alternate receipt mismatch")
    observations={r["window"]:r for r in doc["outcomes"]} if doc else {}
    if doc and (len(observations)!=len(doc["outcomes"]) or set(observations)!={w["id"] for w in plan["windows"]}):
        raise ValueError("Incomplete alternate observation inventory")
    rec=read(native_path)
    rows={r["id"]:r for r in rec["utterances"]}
    selected_path=candidate_path/"translated.contract.json"
    selected={}
    if selected_path.is_file():
        if sha(selected_path)!=report["files"]["translated.contract.json"]:
            raise ValueError("Selected context changed")
        selected={r["id"]:r for r in read(selected_path)["utterances"]}
    language=rec["source_language"]
    joiner="" if language in {"zh","ja"} else " "
    windows=[]
    requests=[]
    for w in plan["windows"]:
        if w["id"] not in {"lyric_a","lyric_b","lyric_c","lyric_d","repeat_a","repeat_b","ordinary","call","edge","mixed"}:
            continue
        members=[rows[i] for i in w["owners"]]
        spans=[(r["source_start"],r["source_end"]) for r in members]
        entry={"window":w["id"],"owners":w["owners"],"audio_sha256":w["sha256"],
               "interval":[w["start_sample"]/w["rate"],w["end_sample"]/w["rate"]],
               "native_texts":[r["source_text"] for r in members],
               "baseline_selected_text":[{"owner":i,"text":selected[i].get("translated_text")}
                                         for i in w["owners"] if i in selected]}
        windows.append(entry)
        if len({r["speaker_id"] for r in members})!=1 or any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
            entry["status"]="mixed_or_overlapping_native_window_no_joint_mt"
            continue
        entry["status"]="executed_or_pending"
        text=joiner.join(entry["native_texts"])
        requests.append({"id":w["id"]+"-native","source_text":text})
        if w["id"] in observations:
            alt=observations[w["id"]]
            if alt["audio_sha256"]!=w["sha256"]:
                raise ValueError("Alternate observation audio mismatch")
            if alt["status"]=="executed":
                duration=entry["interval"][1]-entry["interval"][0]
                segments=alt["segments"]
                if any(not 0<=r["start"]<r["end"]<=duration+.1 for r in segments):
                    raise ValueError("Alternate timing outside window")
                text=joiner.join(r["text"].strip() for r in segments if r["text"].strip())
                entry["alternate_full_window_text"]=text
                if text:
                    requests.append({"id":w["id"]+"-alternate","source_text":text})
    out.mkdir(mode=0o700)
    resource=load_model_resources(resources).resolve("riva_translation",require_local_paths=True)
    if resource.adapter!="riva_worker" or resource.device not in ("cpu","cuda:0"):
        raise ValueError("Require admitted explicit local Riva worker/device")
    config=TranslationConfig(backend="riva",style="natural",target_language="en",allow_adjacent_regrouping=False,
                             connected_hypotheses=False,riva_model_path=resource.checkpoint_path,
                             riva_python=resource.worker_python,riva_device=resource.device,
                             resource_fingerprint=resource.fingerprint())
    request={"schema":SCHEMA,"source":source,"case_id":case,"candidate_sha256":digest,
             "plan_sha256":plan_sha,"alternate_sha256":sha(alternate) if alternate else None,
             "resource":{"name":resource.name,"fingerprint":resource.fingerprint(),"device":resource.device},
             "language":language,"windows":windows,"items":requests}
    write(out/"request.json",request)
    if not requests:
        write(out/"result.json",{"request_sha256":sha(out/"request.json"),"status":"no_unmixed_passage"})
        return
    translated,meta=translate_utterances(requests,source_language=language,config=config,
                          lifecycle=ModelLifecycle(),riva_resource_name=resource.name,
                          checkpoint_path=out/"translation-checkpoint.json",resume=False)
    if [r["id"] for r in translated]!=[r["id"] for r in requests]:
        raise ValueError("Translation request inventory changed")
    write(out/"result.json",{"request_sha256":sha(out/"request.json"),"status":"executed","rows":translated,
          "summary":meta,"note":"Joint window meaning contrast only; no selected allocation, timing, modality truth or render substitution. Alternative covers whole crop, including possible boundary context."})


def conditional(root,case,candidate_path,digest,packet,plan_sha,review,output,expected):
    """Optional source-only editorial disposition; not reference-supervised
    candidate generation. The actual qualification is independently reviewed."""
    from scripts import passage_audio as audio
    root,candidate_path,packet,output=map(Path,(root,candidate_path,packet,output))
    item,seal,cand=prior_case(root,case,expected)
    source=identity(expected)
    result=a3.checked(candidate_path/"candidate-report.json",digest)
    if result["source"]!=source or result["case_id"]!=case or "selected" not in result:
        raise ValueError("Conditional experiment requires exact selected candidate")
    for name,h in result["files"].items():
        if sha(candidate_path/name)!=h:
            raise ValueError("Candidate result changed")
    plan=audio.verify(packet,plan_sha)
    if (plan["case_id"]!=case or plan["recording_sha256"]!=result["files"]["recording.contract.json"]
            or plan["parent_audio_sha256"]!=cand["audio_sha256"]):
        raise ValueError("Source-only observation plan mismatch")
    doc=read(review)
    required={"schema","candidate_sha256","plan_sha256","observer","qualification","exposure","source_only",
              "direct_audio","observations"}
    if (set(doc)!=required or doc["schema"]!="nemovox-passage-editorial/v1"
            or doc["candidate_sha256"]!=digest or doc["plan_sha256"]!=plan_sha
            or doc["source_only"] is not True or doc["direct_audio"] is not True
            or any(not isinstance(doc[k],str) or not doc[k].strip() for k in ("observer","qualification","exposure"))):
        raise ValueError("Qualified source-only observation binding required")
    contract=read(candidate_path/"translated.contract.json")
    props=result["selected"]["proposals"]
    eligible={frozenset(u["owners"]) for u in props["units"] if not u["vetoes"]
              and set(u["owners"])<=set(props["marks"]["unit_mark"])}
    windows={w["id"]:w for w in plan["windows"]}
    excluded=set()
    for row in doc["observations"]:
        if (set(row)!={"owners","window","audio_sha256","modality","linkage","editorial","rationale"}
                or row["modality"]!="song_only" or row["linkage"]!="complete"
                or row["editorial"]!="narratively_ineligible" or not row["rationale"].strip()):
            raise ValueError("Positive modality, complete linkage and editorial basis required")
        ids=set(row["owners"])
        w=windows[row["window"]]
        if (len(ids)!=len(row["owners"]) or not ids or ids&excluded or frozenset(ids) not in eligible
                or not ids<=set(w["owners"]) or row["audio_sha256"]!=w["sha256"]):
            raise ValueError("Observation does not cover one complete eligible unit")
        excluded.update(ids)
    if not excluded:
        raise ValueError("No supported complete-unit suppression proposal")
    cfg=subtitles.SubtitleConfig(**read(candidate_path/"subtitle-config.json"))
    obs=read(candidate_path/"presentation.observations.json") if (candidate_path/"presentation.observations.json").is_file() else None
    if not result["selected"]["physical"]["baseline_match"]:
        raise ValueError("Selected baseline identity failed")
    output.mkdir(mode=0o700)
    base=result["selected"]["physical"]["retain"]
    first=a.render_arm(contract,cfg,obs,excluded,output/"first","a3")
    repeat=a.render_arm(contract,cfg,obs,excluded,output/"repeat","a3")
    delta=a.compare_arm(base,first)
    for fmt in delta:
        # Actual owner inventory: retained timing and placement changes are
        # reported, not assumed harmless because meaning is unchanged.
        key="cue_lineage" if fmt=="ass" else "srt_cue_lineage"
        def inventory(r):
            d={}
            for x in r["result"][key]:
                if x["disposition"]=="displayed":
                    d.setdefault(x["occurrence_id"],[]).append((x["display_interval"],x["lane"],x["ass_position"],x["ass_bounds"]))
            return d
        old,new=inventory(base),inventory(first)
        delta[fmt]["retained_geometry_or_timing_changed"]=sorted(i for i in old.keys()&new.keys() if old[i]!=new[i])
    write(output/"conditional-report.json",{"schema":SCHEMA,"source":source,"case_id":case,
            "candidate_sha256":digest,"plan_sha256":plan_sha,"review_sha256":sha(review),
            "excluded":sorted(excluded),"first":first,"repeat":repeat,"deterministic":same_render(first,repeat),
            "delta":delta,"note":"Source-only attestation is not independently qualified outcome evidence; retain reference score and separate evaluator review."})


def score(root,case,candidate_path,digest,out,expected,conditional_path=None,conditional_sha=None):
    # This is the only phase importing the A4 reference evaluator.
    from scripts import passage_reference as evaluation
    from scripts import reference_modality as oldref
    root,candidate_path,out=map(Path,(root,candidate_path,out))
    item,seal,cand=prior_case(root,case,expected)
    report=a3.checked(candidate_path/"candidate-report.json",digest)
    source=identity(expected)
    if (report["source"]!=source or report["case_id"]!=case or report["prior_cohort_sha256"]!=COHORT
            or report["prior_reference_seal_sha256"]!=item["reference_seal_sha256"]):
        raise ValueError("A4 candidate/reference seal mismatch")
    for name,h in report["files"].items():
        if sha(candidate_path/name)!=h:
            raise ValueError("Candidate result changed: "+name)
    refroot=root/case/"reference"
    for name,h in seal["files"].items():
        if sha(refroot/name)!=h:
            raise ValueError("Reference bytes changed")
    mod=read(refroot/"modality-annotated.json")
    ordinary=read(refroot/"ordinary-annotated.json") if (refroot/"ordinary-annotated.json").is_file() else []
    admission=read(refroot/"admission.json")
    native=read(candidate_path/"recording.contract.json")
    result={"schema":SCHEMA,"case_id":case,"source":source,"candidate_report_sha256":digest,
            "prior_reference_seal_sha256":item["reference_seal_sha256"],
            "exposure":"development_exposed" if case in {"c01","c02"} else "A3_reference_exposed_candidate_unseen_reserve",
            "same_language":seal["same_language"],"suppression":report["suppression"]}
    def eval_level(rows,proposals,marks=None):
        strict=oldref.assess(rows,mod,ordinary,seal["same_language"],admission["editorial_regions"])
        arms=deepcopy(marks if marks is not None else proposals["marks"])
        for k in ("local","region","context"):
            arms["legacy_"+k]=[r["occurrence_id"] for r in proposals["legacy_decisions"] if r["arms"][k]]
        return evaluation.evaluate(rows,mod,ordinary,seal["same_language"],arms,strict)
    result["native"]=eval_level(native["utterances"],report["native"])
    if "selected" in report:
        selected=read(candidate_path/"translated.contract.json")
        level=report["selected"]
        result["selected"]=eval_level(selected["utterances"],level["proposals"])
        physical=level["physical"]
        result["physical"]={"baseline_match":physical["baseline_match"],"formats":{}}
        for fmt in ("srt","ass"):
            marks={name:arm["comparison"][fmt]["marked_owners"] for name,arm in physical["arms"].items()
                   if "comparison" in arm}
            result["physical"]["formats"][fmt]={"actual_mark_evaluation":eval_level(selected["utterances"],
                                        level["proposals"],marks)["arms"],
                "structural":{name:{k:v for k,v in arm.items() if k in ("deterministic","error","comparison")}
                              for name,arm in physical["arms"].items()}}
    if conditional_path:
        cond=a3.checked(conditional_path,conditional_sha)
        if (cond["source"]!=source or cond["case_id"]!=case or cond["candidate_sha256"]!=digest
                or "selected" not in report):
            raise ValueError("Conditional suppression binding mismatch")
        for rep in ("first","repeat"):
            for fmt in ("ass","srt"):
                if sha(cond[rep]["result"]["outputs"][fmt])!=cond[rep]["output_sha256"][fmt]:
                    raise ValueError("Conditional physical output changed")
        selected=read(candidate_path/"translated.contract.json")
        result["conditional"]={"report_sha256":conditional_sha,"deterministic":cond["deterministic"],
               "delta":cond["delta"],"excluded_reference_evaluation":eval_level(selected["utterances"],
                     report["selected"]["proposals"],{"conditional_exclusion":cond["excluded"]})["arms"],
               "note":"Reference comparison independent of source-only confirmation input; editorial eligibility still requires separate outcome adjudication."}
    out.mkdir(mode=0o700)
    write(out/"score.json",result)


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    s=sub.add_parser("unpack")
    s.add_argument("--archive",required=True)
    s.add_argument("--output",required=True)
    for action in ("rehydrate","candidate","score","audio-score","interpret","conditional"):
        s=sub.add_parser(action)
        for key in ("prior","case","output","expected-commit"):
            s.add_argument("--"+key,required=True)
        if action=="rehydrate":
            s.add_argument("--media")
        elif action=="candidate":
            for k in ("fresh-capture","rebound","selected-capture"):
                s.add_argument("--"+k)
        else:
            s.add_argument("--candidate",required=True)
            s.add_argument("--candidate-sha256",required=True)
            if action=="score":
                s.add_argument("--conditional-report")
                s.add_argument("--conditional-sha256")
            if action in ("audio-score","conditional","interpret"):
                s.add_argument("--packet",required=True)
                s.add_argument("--plan-sha256",required=True)
                if action=="audio-score":
                    s.add_argument("--alternate",required=True)
                elif action=="conditional":
                    s.add_argument("--review",required=True)
                else:
                    s.add_argument("--alternate")
                    s.add_argument("--resources",required=True)
    x=cli.parse_args()
    if x.action=="unpack":
        unpack(x.archive,x.output)
    elif x.action=="rehydrate":
        rehydrate(x.prior,x.case,x.output,x.expected_commit,x.media)
    elif x.action=="candidate":
        candidate(x.prior,x.case,x.output,x.expected_commit,fresh_capture=x.fresh_capture,
                  rebound=x.rebound,selected_capture=x.selected_capture)
    elif x.action=="audio-score":
        audio_score(x.prior,x.case,x.candidate,x.candidate_sha256,x.packet,x.plan_sha256,x.alternate,x.output,x.expected_commit)
    elif x.action=="interpret":
        interpret(x.prior,x.case,x.candidate,x.candidate_sha256,x.packet,x.plan_sha256,x.alternate,x.resources,x.output,x.expected_commit)
    elif x.action=="conditional":
        conditional(x.prior,x.case,x.candidate,x.candidate_sha256,x.packet,x.plan_sha256,x.review,x.output,x.expected_commit)
    else:
        score(x.prior,x.case,x.candidate,x.candidate_sha256,x.output,x.expected_commit,x.conditional_report,x.conditional_sha256)


if __name__=="__main__":
    main()
