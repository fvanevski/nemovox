"""A4 matched passage/disposition experiment, reusing authenticated A3 inputs."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import tarfile
from copy import deepcopy
from dataclasses import asdict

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
    return (first["output_sha256"]==second["output_sha256"] and first["physical"]==second["physical"]
            and first["accounting"]==second["accounting"]
            and all(first["result"][k]==second["result"][k] for k in ("cue_lineage","srt_cue_lineage")))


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


def score(root,case,candidate_path,digest,out,expected):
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
    out.mkdir(mode=0o700)
    write(out/"score.json",result)


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    s=sub.add_parser("unpack")
    s.add_argument("--archive",required=True)
    s.add_argument("--output",required=True)
    for action in ("rehydrate","candidate","score"):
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
    x=cli.parse_args()
    if x.action=="unpack":
        unpack(x.archive,x.output)
    elif x.action=="rehydrate":
        rehydrate(x.prior,x.case,x.output,x.expected_commit,x.media)
    elif x.action=="candidate":
        candidate(x.prior,x.case,x.output,x.expected_commit,fresh_capture=x.fresh_capture,
                  rebound=x.rebound,selected_capture=x.selected_capture)
    else:
        score(x.prior,x.case,x.candidate,x.candidate_sha256,x.output,x.expected_commit)


if __name__=="__main__":
    main()
