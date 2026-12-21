"""Final contextual semantic utility qualification, research-only.

Preparation and retained reassessment require no local model. Live execution
requires separately adjudicated checkpoint-integrity evidence. Ordinary A
uses the canonical retained application path; auxiliary calls are explicitly
experimental, not production checkpoint decisions.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time

from nvidia_transcribe import connected_units, presentation, pressure_conditioning as pc, pressure_delivery as pd
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.ninfer_native_contract import NInferAttemptJournal
from scripts import contextual_utility as u
from scripts import qualify_pressure_delivery as q
from scripts.qualify_checkpoint_integrity import EXPECTED as CHECKPOINT_SHA, BYTES as CHECKPOINT_BYTES
from scripts.qualify_practical_review import runtime_projection
from scripts.reference_qc import read,require,sha_file,write_new

SCHEMA=u.SCHEMA
FIXTURE=".handoff/issue-93/csu-fixtures.json"
KEY=".handoff/issue-93/csu-answer-key.json"
HEADS={"a2r":("f833e0990d7fcedb5050fe552f4a895e9cc1ab48cb610032678ea46cd2f89028",143),
       "b2r":("67a78aec6d1223b97343de040d12fae1606060a82309fae92576a944d90dc2d3",430),
       "c2r":("3ca094aed352b10ee8a5b2bd829b73d481d1e3806326d1b2444157468584ffe3",319)}
SCREEN={"min_physical_or_semantic_gain_families":2,"min_gain_owners":2,
        "minimum_preflight_positive_families":2,"minimum_matched_context_pairs":3,
        "minimum_CPS_gain":3.0,"minimum_relative_gain":.15,"protected_pressure_tolerance":.5,
        "repair_max_CPS_if_script_incomparable":25.,"new_material_defects":0,
        "native_limits":q.LIMITS,"source_truth_accepted":False}
B2_KEYS=("roles-01:event-00000","roles-02:event-00000","roles-02:event-00001",
         "roles-03:event-00000","lexical-01:event-00000","lexical-02:event-00000",
         "lexical-03:event-00000","identity-01:event-00000","identity-02:event-00000",
         "identity-03:event-00000","scope-01:event-00000","scope-02:event-00000")


def authenticate(path,kind):
    sha,count=HEADS[kind]
    require(sha_file(path)==sha,"Historical archive identity")
    with tarfile.open(path,"r:gz") as t:
        members=t.getmembers()
        require(len(members)==count and all(m.isfile() for m in members)
                and len({m.name for m in members})==count,"Historical member inventory")
        data={m.name:t.extractfile(m).read() for m in members}
    manifest=json.loads(data["manifest.json"])
    require(len(manifest["members"])==count-1 and
            {m["path"] for m in manifest["members"]}|{"manifest.json"}==set(data)
            and all(len(data[m["path"]])==m["bytes"] and hashlib.sha256(data[m["path"]]).hexdigest()==m["sha256"]
                    for m in manifest["members"]),"Historical payload commitments")
    return data


def j(data,name):return json.loads(data[name])


def source(root,commit):
    result=q.source_identity(root,commit)
    for m in (u,):
        require(Path(m.__file__).resolve().is_relative_to(Path(root).resolve()),"Wrong CSU import")
    require(Path(__file__).resolve().is_relative_to(Path(root).resolve()/"scripts"),"Wrong runner import")
    return result


def fixture_docs(root):
    f=read(Path(root)/FIXTURE);k=read(Path(root)/KEY)
    require(f["schema"]==k["schema"]==SCHEMA and len(f["groups"])==16
            and len({g["id"] for g in f["groups"]})==16
            and {g["id"] for g in f["groups"]}==set(k["groups"]),"Fixture/key inventory")
    for g in f["groups"]:
        key=k["groups"][g["id"]]
        require(len(g["rows"])==3 and g["target"]==1 and len(key["question"]["options"])==4
                and 0<=key["question"]["answer"]<4,"Fixture geometry/key")
    return f["groups"],k["groups"]


def authored(g):
    rows=[{"id":"event-%05d"%i,"source_text":src,"source_start":start,"source_end":end,
           "speaker_id":speaker,"machine_translated_text":mt,"translated_text":mt,
           "timestamp_provenance":{"backend":"moss_events","native_event_index":i,"timing_status":"authored_fixture"}}
          for i,(speaker,start,end,src,mt) in enumerate(g["rows"])]
    if g.get("joint"):
        spec=g["joint"];chunk=[rows[i] for i in spec["indices"]]
        cand={**connected_units.request_record(chunk,[]),"joint_mt":spec["joint_mt"],"joint_input_tokens":20}
        for row in chunk:row["translation_unit_candidate"]=deepcopy(cand)
    src={"fingerprint_sha256":digest(["csu_geometry",g["id"]]),
         "content_sha256":digest(["csu_source",g["id"]]),"duration_s":12.}
    c={"source":src,"source_language":g["language"],"target_language":"en",
       "translation":{"backend":"specialist"},"utterances":rows}
    c["utterances"]=q.primary_rows(c)
    obs={"schema":presentation.SCHEMA,"media_fingerprint_sha256":src["fingerprint_sha256"],
         "media_content_sha256":src["content_sha256"],"duration_s":12.,"frame_size":[1920,1080],
         "active_picture":[0.,0.,1.,1.],"samples":[],"known_scene_boundaries_s":[],
         "status":"authored_geometry","caption_status":"unknown"}
    return c,obs


def context(c,index):
    rows=c["utterances"]
    return {"source_language":c["source_language"],
            "source":[connected_units.observation(r) for r in rows],
            "target_id":connected_units.uid(rows[index]),
            "english_before":[r["translated_text"] for r in rows[:index]],
            "english_after":[r["translated_text"] for r in rows[index+1:]]}


def text_trial(c,index,text):
    out=deepcopy(c);out.pop("translation_review",None)
    row=out["utterances"][index]
    require(pc.qualification_eligible(row),"Unqualified singleton source")
    require((row.get("translation_unit") or {}).get("selection")=="independent"
            and (row.get("translation_unit") or {}).get("constituents")==[connected_units.observation(row)],
            "Non-independent owner")
    row["translated_text"]=text
    row["translation_unit"]=connected_units.selected_unit([row],jointly_adjudicated=False)
    require(all(q.immutable(a)==q.immutable(b) for a,b in zip(c["utterances"],out["utterances"],strict=True))
            and all(a==b for i,(a,b) in enumerate(zip(c["utterances"],out["utterances"],strict=True)) if i!=index),
            "Trial source/MT or non-target mutation")
    connected_units.validate_selected_units(out["utterances"],require_complete=True)
    return out


def eligible(c,index,snap):
    row=c["utterances"][index];uid=connected_units.uid(row)
    if not pc.qualification_eligible(row):return False
    if any(row.get(k) for k in ("translation_review_polarity_nomination","translation_review_uncertainty_nomination",
            "translation_review_budget_limited","translation_review_evidence","translation_review_passage",
            "translation_review_rejection_reason")):return False
    if (row.get("translation_unit") or {}).get("selection")!="independent":return False
    if not q.intact_speech(snap,uid,row):return False
    selected=[]
    for fmt in ("ass","srt"):
        own=q.owner_events(snap,uid,fmt)
        if len(own)!=1 or own[0]["ids"]!=[uid] or own[0]["unit_ids"]!=[uid]:return False
        x=own[0];selected.append([pd._seconds(x["event"][0]),pd._seconds(x["event"][1])])
        if pd.nonpressure_conflicts(x)-{pd.CLAMP}:return False
        a,b=selected[-1]
        if any(pd._seconds(y["event"][0])<b and a<pd._seconds(y["event"][1])
               for y in snap[fmt]["events"] if uid not in y["ids"]):return False
    return selected[0]==selected[1]


def pressure(c,index,snap):
    if not eligible(c,index,snap):return None
    uid=connected_units.uid(c["utterances"][index]);out={}
    for fmt in ("ass","srt"):
        event=q.owner_events(snap,uid,fmt)[0]
        if event["cps"]<=q.cfg().target_cps+4:return None
        out[fmt]={"cps":event["cps"],"seconds":event["seconds"],
                  "soft_characters":int(event["seconds"]*q.cfg().target_cps)}
    return out


def physical_safe(before,after,uid,row,*,accessibility_repair=False):
    if not q.intact_speech(after,uid,row):return False
    for fmt in ("ass","srt"):
        x,y=before[fmt],after[fmt]
        if (x["nondisplay"]!=y["nondisplay"] or
                [z for z in x["events"] if uid not in z["ids"]]!=[z for z in y["events"] if uid not in z["ids"]]):
            return False
        a,b=q.owner_events(before,uid,fmt),q.owner_events(after,uid,fmt)
        if len(a)!=1 or len(b)!=1:return False
        a,b=a[0],b[0]
        if (a["ids"]!=b["ids"] or a["unit_ids"]!=b["unit_ids"]
                or a["event"][0]!=b["event"][0] or a["event"][2:5]!=b["event"][2:5]
                or pd.nonpressure_conflicts(b)-pd.nonpressure_conflicts(a)):return False
        if accessibility_repair:
            if b["cps"]>SCREEN["repair_max_CPS_if_script_incomparable"]:return False
        elif b["cps"]>max(a["cps"]+.5,22.) or (a["cps"]<=25<b["cps"]):return False
    return True


def gain(before,after,c,index,text):
    row=c["utterances"][index];uid=connected_units.uid(row)
    if not u.comparable_english(row["translated_text"],text):return None
    if not physical_safe(before,after,uid,row):return None
    return pd.physical_gain(before,after,uid,q.cfg().target_cps)


def geometry_observation(c,index,snap):
    """Retain actual eligibility diagnostics without changing admission."""
    uid=connected_units.uid(c["utterances"][index])
    return {fmt:[{"interval":x["event"][:2],"cps":x["cps"],"characters":x["characters"],
                  "owners":x["ids"],"unit_owners":x["unit_ids"],"conflicts":x["conflicts"]}
                 for x in q.owner_events(snap,uid,fmt)] for fmt in ("ass","srt")}


def prepare(args):
    src=source(args.root,args.commit);root=q.private_dir(args.output)
    groups,keys=fixture_docs(args.root);records={};positive=set()
    for g in groups:
        gid=g["id"];d=q.private_dir(root/gid);c,obs=authored(g);index=g["target"]
        write_new(d/"contract.json",c);write_new(d/"presentation.json",obs)
        before=q.render(q.private_dir(d/"primary"),c,obs)
        p=pressure(c,index,before)
        record={"id":gid,"family":g["family"],"kind":g["kind"],"index":index,
            "owners":[[connected_units.uid(c["utterances"][i]) for i in block]
                      for block in connected_units.groups(c["utterances"])],
            "contract_sha256":sha_file(d/"contract.json"),"presentation_sha256":sha_file(d/"presentation.json"),
            "primary_physical_sha256":sha_file(d/"primary"/"physical.json"),
            "measured_pressure":p,"eligible":eligible(c,index,before),"known_positive_gain":None,
            "positive_expected":keys[gid]["positive_pressure"],
            "actual_target_geometry":geometry_observation(c,index,before)}
        if g["kind"]=="protected":
            if record["eligible"]:
                write_new(d/"preflight-record.json",record)
                raise ValueError("Protected fixture not actually excluded")
        elif keys[gid]["positive_pressure"] and record["eligible"]:
            good=keys[gid]["good"];trial=text_trial(c,index,good)
            after=q.render(q.private_dir(d/"authored-witness"),trial,obs)
            measured=gain(before,after,c,index,good)
            record["known_positive_gain"]=measured
            record["witness_physical_sha256"]=sha_file(d/"authored-witness"/"physical.json")
            if measured:positive.add(g["family"])
        write_new(d/"preflight-record.json",record)
        records[gid]=record
    plan={"schema":SCHEMA,"source":src,"fixture_sha256":sha_file(Path(args.root)/FIXTURE),
          "key_sha256":sha_file(Path(args.root)/KEY),"records":records,
          "screen":SCREEN,"renderer":q.asdict(q.cfg()),"native_controls_sha256":digest(q.asdict(q.native_cfg())),
          "positive_physical_families":sorted(positive),
          "ready":len(positive)>=SCREEN["minimum_preflight_positive_families"],
          "source_truth_accepted":False}
    write_new(root/"plan.json",plan)


def retrospective(args):
    """Blinded, exposed diagnostics only. No original grades or arm labels in packet."""
    root=q.private_dir(args.output)
    paths={"a2r":args.a2r,"b2r":args.b2r,"c2r":args.c2r}
    data={k:authenticate(v,k) for k,v in paths.items()}
    records={};mapping={}
    for case in j(data["a2r"],"blind-input.json"):
        key="a2r:"+case["key"]
        base={k:case[k] for k in ("language","source","source_context","actual_observations",
                                 "associated_literal_alternatives","observed_scene_context")}
        record=records.setdefault(key,{"context":base,"alternatives":{}})
        require(record["context"]==base,"Historical context mismatch")
        for v in (case["left"],case["right"]):record["alternatives"][digest(v)]=v
    for kind,blindname in (("b2r","scored/blind.json"),("c2r","run/blind.json")):
        blind=j(data[kind],blindname)
        keys=B2_KEYS if kind=="b2r" else tuple(blind["owners"])
        for key in keys:
            value=blind["owners"][key];gid=key.split(":")[0]
            context_doc={"source_context":blind["source_context"][gid],"target_ids":value["ids"],
                         "viewer_context_availability":"source_only_unless_retained_english"}
            if kind=="c2r":
                result=j(data[kind],"run/"+gid+"/group-result.json")["arms"]["A"]
                target=set(value["ids"]);rows=result["rows"]
                first=min(i for i,row in enumerate(rows) if connected_units.uid(row) in target)
                last=max(i for i,row in enumerate(rows) if connected_units.uid(row) in target)
                context_doc.update(english_before=[r["translated_text"] for r in rows[:first]],
                    english_after=[r["translated_text"] for r in rows[last+1:]],
                    viewer_context_availability="actual_A_neighbors")
            records[kind+":"+key]={"context":context_doc,
                "alternatives":{digest(v):v for v in value["alternatives"].values()}}
    # Use independent aliases; keep original provenance and ordering off assessor packet.
    packet={}
    for i,(key,record) in enumerate(sorted(records.items()),1):
        case="r%03d"%i
        variants={f"v{n:02d}":v for n,(_,v) in enumerate(sorted(record["alternatives"].items()),1)}
        packet[case]={"context":record["context"],"alternatives":variants}
        mapping[case]={"original_key":key,"variants":{a:digest(v) for a,v in variants.items()}}
    write_new(root/"blind.json",{"schema":SCHEMA,"rubric":u.RUBRIC,
        "scope":"exposed_source_relative_reassessment_no_acoustic_claim","cases":packet})
    write_new(root/"mapping.json",mapping)
    write_new(root/"receipt.json",{"archive_commitments":{k:sha_file(v) for k,v in paths.items()},
         "archive_paths":{k:str(Path(v).resolve()) for k,v in paths.items()},
         "blind_sha256":sha_file(root/"blind.json"),"mapping_sha256":sha_file(root/"mapping.json"),
         "cases":len(packet),"variants":sum(len(x["alternatives"]) for x in packet.values())})


def retrospective_render(args):
    root=q.private_dir(args.output);data=authenticate(args.c2r,"c2r")
    packet=q.stable_read(args.blind,args.blind_sha256)
    grades=q.stable_read(args.grades,args.grades_sha256)
    mapping=read(Path(args.blind).parent/"mapping.json")
    receipt=read(Path(args.blind).parent/"receipt.json")
    require(receipt["blind_sha256"]==args.blind_sha256
            and receipt["mapping_sha256"]==sha_file(Path(args.blind).parent/"mapping.json")
            and grades["schema"]==SCHEMA and grades["blind_sha256"]==args.blind_sha256
            and grades["assessed_without_mapping"] is True and grades["assessor"].strip()
            and set(grades["cases"])==set(packet["cases"])==set(mapping),"Retrospective blind binding")
    for key,x in packet["cases"].items():
        u.validate_assessment({"assessments":grades["cases"][key]},x["alternatives"])
    plan=j(data,"prepared/plan.json");records=[];host=Path(args.prior_run)
    original_hashes={}
    for case,entry in mapping.items():
        if not entry["original_key"].startswith("c2r:"):continue
        key=entry["original_key"][4:];gid,uid=key.split(":",1)
        g=next(x for x in plan["groups"] if x["id"]==gid)
        if uid not in g["budgets"]:continue
        a=j(data,"run/"+gid+"/group-result.json")["arms"]["A"]
        contract_path=host/"scored"/gid/"A"/"selected.json"
        require(sha_file(contract_path)==a["selected_sha256"],"Retained selected A contract")
        original_hashes[str(contract_path)]=a["selected_sha256"]
        c=read(contract_path);obs=j(data,"prepared/"+gid+"/presentation.json")
        index=next(i for i,r in enumerate(c["utterances"]) if connected_units.uid(r)==uid)
        before=a["physical"];base=c["utterances"][index]["translated_text"]
        if not eligible(c,index,before):continue
        for alias,value in packet["cases"][case]["alternatives"].items():
            grade=grades["cases"][case][alias]
            if len(value)!=1 or value[0]==base or not u.adequate(grade):continue
            directory=q.private_dir(root/(case+"-"+alias))
            after=q.render(directory,text_trial(c,index,value[0]),obs)
            records.append({"case":case,"alias":alias,"base_sha256":digest(base),"candidate_sha256":digest(value[0]),
                "physical_gain":gain(before,after,c,index,value[0]),
                "english_comparable":u.comparable_english(base,value[0]),
                "safe_geometry":physical_safe(before,after,uid,c["utterances"][index]),
                "physical_sha256":sha_file(directory/"physical.json")})
    require(all(sha_file(path)==sha for path,sha in original_hashes.items())
            and all(sha_file(path)==HEADS[k][0] for k,path in receipt["archive_paths"].items())
            and sha_file(args.c2r)==HEADS["c2r"][0],"Historical artifact changed")
    write_new(root/"result.json",{"schema":SCHEMA,"scope":"exposed_diagnostic_not_promotion",
         "revised_adequate_variants":sum(u.adequate(v) for x in grades["cases"].values() for v in x.values()),
         "trials":records,"originals_preserved":True,"inference_calls":0,
         "retrospective_blind_sha256":args.blind_sha256,"retrospective_grades_sha256":args.grades_sha256,
         "archive_paths":receipt["archive_paths"],"archive_commitments":receipt["archive_commitments"],
         "selected_contract_commitments":original_hashes})


def authenticate_plan(args):
    plan=q.stable_read(args.plan,args.plan_sha256);root=Path(args.plan).parent
    require(plan["schema"]==SCHEMA and plan["screen"]==SCREEN
            and plan["fixture_sha256"]==sha_file(Path(args.root)/FIXTURE)
            and plan["key_sha256"]==sha_file(Path(args.root)/KEY)
            and digest(plan["renderer"])==digest(q.asdict(q.cfg()))
            and plan["native_controls_sha256"]==digest(q.asdict(q.native_cfg())),"Frozen plan identity")
    for gid,g in plan["records"].items():
        d=root/gid
        require(sha_file(d/"contract.json")==g["contract_sha256"] and
                sha_file(d/"presentation.json")==g["presentation_sha256"] and
                sha_file(d/"primary"/"physical.json")==g["primary_physical_sha256"],"Frozen preparation changed")
        for arm in ("primary","authored-witness"):
            p=d/arm/"physical.json"
            if not p.exists():continue
            if arm=="authored-witness":require(sha_file(p)==g["witness_physical_sha256"],"Authored physical witness drift")
            for fmt,v in read(p).items():
                require(sha_file(d/arm/("qualification.en."+fmt))==v["sha256"],"Frozen emitted byte identity")
    return plan


def retrospective_preserved(retro):
    require(set(retro["archive_paths"])==set(retro["archive_commitments"])==set(HEADS)
            and all(retro["archive_commitments"][k]==HEADS[k][0]
                    and sha_file(path)==HEADS[k][0] for k,path in retro["archive_paths"].items())
            and all(sha_file(path)==sha for path,sha in retro["selected_contract_commitments"].items()),
            "Retrospective original identity changed")
    return True


def admission(args,plan):
    integrity=q.stable_read(args.integrity,args.integrity_sha256)
    permit=q.stable_read(args.approval,args.approval_sha256)
    require(integrity["schema"]=="nemovox-csu-integrity/v2" and integrity["stable_read_observations"] is True
            and integrity["differing_chunk_indices"]==[] and integrity["independent_sha256sum"]==CHECKPOINT_SHA,
            "Checkpoint read integrity gate not satisfied")
    require(set(integrity["pass_files"])=={"pass-1.json","pass-2.json","pass-3.json"},"Integrity pass inventory")
    for name,sha in integrity["pass_files"].items():
        p=q.stable_read(Path(args.integrity).parent/name,sha)
        require(p["stable_stat"] and p["sha256"]==CHECKPOINT_SHA and p["bytes_read"]==CHECKPOINT_BYTES,
                "Integrity observation mismatch")
    retro=q.stable_read(args.retro_result,args.retro_result_sha256)
    require(retro["scope"]=="exposed_diagnostic_not_promotion" and retro["originals_preserved"] is True,
            "Offline retrospective result required")
    retrospective_preserved(retro)
    validation=q.stable_read(args.offline_validation,args.offline_validation_sha256)
    require(validation["commit"]==args.commit and validation["compile_exit"]==0
            and validation["pytest_exit"]==0 and validation["diff_check_exit"]==0,"Offline validation required")
    require(permit=={"schema":"nemovox-csu-native-approval/v1","decision":"CENTRAL_SCOPED_ACCEPTANCE",
            "commit":args.commit,"plan_sha256":args.plan_sha256,"integrity_sha256":args.integrity_sha256,
            "runtime_identity":integrity["runtime"]["identity"],"diagnostics_sha256":args.diagnostics_sha256,
            "retro_result_sha256":args.retro_result_sha256,"offline_validation_sha256":args.offline_validation_sha256},
            "Separate Central native authorization required")
    require(sha_file(args.diagnostics)==args.diagnostics_sha256 and sha_file(args.registry)==integrity["registry_sha256"],
            "Admitted host evidence changed")
    resource=load_model_resources(args.registry).resolve("translation_review",require_local_paths=True)
    observed=Qwen4Snapshot.observe(resource);observed.check(content=True)
    actual=runtime_projection(observed)
    require(actual==integrity["runtime"],"Runtime changed after integrity adjudication")
    return resource,actual


def call(budget,wire,root,label,*,generation=False,interpret=False):
    controls=q.StageInference("xhigh",2048 if generation else 1024,8192)
    reply=budget.complete(**wire,max_tokens=controls.max_tokens,temperature=0.,**controls.wire(),stop_on_whitespace_loop=True)
    try:
        doc=u.decode(reply)
        value=u.validate_generation(doc,interpret) if generation else u.validate_assessment(doc,
            json.loads(wire["messages"][-1]["content"])["alternatives"])
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        # Known completed but invalid application output. No favorable retry.
        write_new(root/(label+".json"),{"status":"invalid_application","call":budget.calls,
                  "error_sha256":hashlib.sha256(str(exc).encode()).hexdigest()})
        return None
    write_new(root/(label+".json"),{"status":"complete","call":budget.calls,"decoded":doc,
                                    "wire_sha256":digest(wire)})
    return value


def assess(budget,root,label,ctx,values):
    pool=u.aliases(values)
    decoded=call(budget,u.assessment_request(ctx,pool),root,label)
    return {"pool":pool,"grades":{pool[k]:v for k,v in decoded.items()} if decoded is not None else None}


def actual_pool(a,index,result):
    row=a["utterances"][index];uid=connected_units.uid(row);selected=row["translated_text"]
    choices=[selected,row["machine_translated_text"]]
    for d in result["comparison"]:
        if d["owner"]!=uid or d["atomic"]:continue
        require(len(d["allocation"])==1,"Singleton comparison ownership")
        x=d["allocation"][0]
        require(x["id"]==uid and x["primary"]==row["machine_translated_text"] and x["selected"]==selected,
                "Actual ordinary allocation binding")
        choices.append(x["proposal"])
    return list(dict.fromkeys(choices))


def rank_trial(a,before,index,assessment,candidate,after):
    row=a["utterances"][index];uid=connected_units.uid(row);base=row["translated_text"]
    if not assessment:return None
    cls=u.candidate_class(base,candidate,assessment)
    if cls is None:return None
    from nvidia_transcribe.translation_review import _bad_joined_direction,_unsupported_polarity_inversion
    if (_bad_joined_direction(candidate) or _unsupported_polarity_inversion(
            row["source_text"],row["machine_translated_text"],candidate,a["source_language"])):
        return None
    comparable=u.comparable_english(base,candidate)
    access=assessment[base]["english"]=="inaccessible" and assessment[candidate]["english"]=="accessible"
    if not eligible(a,index,after) or not physical_safe(before,after,uid,row,accessibility_repair=access and not comparable):return None
    g=gain(before,after,a,index,candidate)
    if cls=="equivalent" and not g:return None
    if cls=="repair" and not comparable and not access:return None
    return {"class":cls,"physical_gain":g,"english_comparable":comparable,
            "max_CPS":max(q.owner_events(after,uid,fmt)[0]["cps"] for fmt in ("ass","srt"))}


def evaluate_pool(root,label,a,before,index,obs,record,cpu):
    base=a["utterances"][index]["translated_text"];result=[]
    if record["grades"] is None:return None,result
    for i,text in enumerate(record["pool"].values(),1):
        if text==base:continue
        require(cpu["trials"]<4 and cpu["wall_s"]<q.LIMITS["physical_preference_cpu_wall_per_recording"],
                "Bounded physical trial ceiling")
        trial_dir=q.private_dir(root/("%s-trial-%02d"%(label,i)))
        start=time.monotonic();after=q.render(trial_dir,text_trial(a,index,text),obs)
        elapsed=time.monotonic()-start;cpu["trials"]+=1;cpu["wall_s"]+=elapsed
        metric=rank_trial(a,before,index,record["grades"],text,after)
        result.append({"text":text,"admission":metric,"render":trial_dir.name,
                       "physical_sha256":sha_file(trial_dir/"physical.json"),"wall_s":elapsed,
                       "counterfactual_gain":gain(before,after,a,index,text)})
        require(cpu["wall_s"]<=q.LIMITS["physical_preference_cpu_wall_per_recording"],
                "Measured physical trial ceiling")
    allowed=[v for v in result if v["admission"]]
    best=min(allowed,key=lambda v:(v["admission"]["class"]!="repair",v["admission"]["max_CPS"],
                                    len(v["text"]),digest(v["text"]))) if allowed else None
    return best,result


def group_run(root,g,key,contract,obs,resource,runtime,total):
    gid=g["id"];index=g["target"]
    d=q.private_dir(root/gid)
    groups=connected_units.groups(contract["utterances"])
    shape={"language":g["language"],"owners":[[connected_units.uid(contract["utterances"][i]) for i in block]
            for block in groups],"budgets":{}}
    a,ares=q.ordinary(d,shape,contract,obs,"A",resource,runtime,total,strict_runtime=True)
    require(a is not None and ares["status"]=="complete","Ordinary A incomplete")
    base=a["utterances"][index]["translated_text"];before=ares["physical"]
    out={"id":gid,"A":base,"A_cost":ares["cost"],"A_physical":before,
         "A_selected_sha256":ares["selected_sha256"],"scope":"experimental_target_only",
         "S":base,"G1":None,"G2":None,"I0":None,"I1":None,"integrated":base,
         "S_admission":None,"integrated_admission":None,"integrated_render":"A",
         "fixed":None,"pool":{},"trials":{},"actual_pressure":pressure(a,index,before)}
    if g["kind"]=="protected":
        # Structural protection uses actual allocation/overlap, not a label-only bypass.
        require(not eligible(a,index,before),"Protected owner eligible")
        out["route"]="structural_bypass";out["aux_cost"]={"physical":0,"work_tokens":0,"native_wall_s":0.}
        out["target_allocation"]=[a["utterances"][i]["translated_text"] for block in groups
                                  if index in block for i in block]
        write_new(d/"result.json",out);return out
    require(len(next(block for block in groups if index in block))==1,"Target must be a complete singleton")
    ctx=context(a,index);pool=actual_pool(a,index,ares)
    out["A_pool"]=pool
    p=out["actual_pressure"]
    # Observable trigger. Exposed scenario family, fixed-pool answers and grades
    # never enter automatic routing. Ordinary rejected candidate is only an
    # opportunity when there is measured pressure or explicit meaning concern.
    row=a["utterances"][index]
    comparison=[x for x in ares["comparison"] if not x["atomic"] and x["owner"]==connected_units.uid(row)]
    uncertain=any(f["dimension"]=="meaning" and f.get("materiality","consequential")!="minor"
                  and f.get("original")!="supported"
                  for x in comparison for f in x["findings"])
    accessibility=bool(u.CJK.search(base))
    trigger=eligible(a,index,before) and (p is not None or uncertain or accessibility)
    out["route_signal"]={"pressure":p is not None,"meaning_concern":uncertain,"source_script":accessibility,
                         "singleton_eligible":eligible(a,index,before),"trigger":trigger}
    life=ModelLifecycle();aux=None;auxroot=q.private_dir(d/"aux")
    cpu={"trials":0,"wall_s":0.}
    journal=auxroot/"aux-checkpoint.json"
    try:
        with q.admitted_runtime(life,resource,runtime,auxroot,total,reobserve=False) as client:
            client.bind_native_attempt_journal(journal)
            aux=q.Bounded(client,auxroot,total)
            # S fixed actual ordinary candidates, diagnostic even on bypass.
            s=assess(aux,auxroot,"S",ctx,pool);out["pool"]["S"]=s
            selected,records=evaluate_pool(auxroot,"S",a,before,index,obs,s,cpu) if eligible(a,index,before) else (None,[])
            out["trials"]["S"]=records
            if selected:out["S"]=selected["text"];out["S_admission"]=selected["admission"]
            if trigger and selected:
                out["integrated"]=selected["text"];out["integrated_admission"]=selected["admission"]
                out["integrated_render"]="aux/"+selected["render"]
            # Numerical ablation: same A context and incumbent, identical schema
            # and controls. For authored preflight pressure when A already solved
            # it, use primary for diagnostic only; no integrated route.
            primary_snap=read(Path(root).parent/"prepared"/gid/"primary"/"physical.json")
            primary_p=pressure(contract,index,primary_snap)
            if p is not None or primary_p is not None:
                gbase=base if p is not None else contract["utterances"][index]["machine_translated_text"]
                metric=p if p is not None else primary_p
                order=("G1","G2") if int(digest(gid)[-1],16)%2==0 else ("G2","G1")
                for arm in order:
                    text=call(aux,u.generation_request(ctx,gbase,metric if arm=="G2" else None),
                              auxroot,arm,generation=True)
                    out[arm]=text
                    if text is not None:
                        rec=assess(aux,auxroot,arm+"-assessment",ctx,[base,text])
                        out["pool"][arm]=rec
                        best,trial=evaluate_pool(auxroot,arm,a,before,index,obs,rec,cpu) if eligible(a,index,before) else (None,[])
                        out["trials"][arm]=trial
                        # Primary integrated path is fixed prospectively: S
                        # first, then G1 only if A still has actual severe pressure.
                        if arm=="G1" and trigger and p is not None and selected is None and best:
                            out["integrated"]=best["text"];out["integrated_admission"]=best["admission"]
                            out["integrated_render"]="aux/"+best["render"]
                out["generation_incumbent_sha256"]=digest(gbase)
                out["generation_pressure"]=metric
            # Interpretation ablation is diagnostic. Do not use authored class
            # membership as a production trigger, or claim current P2 qualified.
            if g["kind"].startswith("interpret_"):
                order=("I0","I1") if int(digest(gid)[0],16)%2==0 else ("I1","I0")
                for arm in order:
                    out[arm]=call(aux,u.generation_request(ctx,contract["utterances"][index]["machine_translated_text"],interpret=arm=="I1"),auxroot,arm,
                                  generation=True,interpret=arm=="I1")
                from nvidia_transcribe.review_uncertainty import current_uncertainty
                out["interpretation_signals"]={"prior_singleton_bound_uncertainty":current_uncertainty(row) is not None,
                                               "ordinary_meaning_concern":uncertain}
            # Authored fixed-pool test happens AFTER all natural model
            # generation/selection for this group. No answer key supplied to
            # any other arm; different native requests, independent context.
            f=assess(aux,auxroot,"F",context(contract,index),
                     [contract["utterances"][index]["machine_translated_text"],key["good"],key["foil"]])
            out["fixed"]=f
    except BaseException:
        total.stopped=True
        raise
    finally:
        write_new(auxroot/"lifecycle.json",q.lifecycle_projection(life.selected_stages))
        if aux is not None:write_new(auxroot/"cost.json",aux.record())
    NInferAttemptJournal(journal).check_clear()
    require(aux is not None and len(aux.receipts)==aux.calls and len(life.selected_stages)==1
            and life.selected_stages[0].get("gpu_restored") is True
            and life.selected_stages[0].get("stage_completed") is True,"Auxiliary native release")
    terminal=read(NInferAttemptJournal(journal).terminal)["receipt"]
    require(all(aux.receipts[-1].get(k)==v for k,v in terminal.items()),"Auxiliary durable terminal join")
    out["aux_cost"]=aux.record();out["physical_trial_cost"]=cpu
    require(aux.work<=q.LIMITS["work_per_arm"] and aux.wall<=q.LIMITS["native_wall_per_arm"],"Auxiliary measured ceiling")
    # Real call identities/costs, including invalid completed output, not estimates.
    out["integrated_aux_labels"]=(["S"] if trigger else [])+(
        ["G1","G1-assessment"] if trigger and p is not None and selected is None else [])
    out["integrated_cost_calls"]=sum((auxroot/(label+".json")).is_file() for label in out["integrated_aux_labels"])
    write_new(d/"result.json",out)
    return out


def blind_group(g,key,contract,a,out):
    index=g["target"]
    # Complete connected owner is protected and graded as an allocation.
    if g["kind"]=="protected":
        texts={"A":" ".join(out["target_allocation"]),"integrated":" ".join(out["target_allocation"])}
    else:
        texts={arm:out[arm] for arm in ("A","S","G1","G2","I0","I1","integrated") if out.get(arm) is not None}
        texts.update({"ordinary_%d"%i:v for i,v in enumerate(out["A_pool"])})
    variants=u.aliases(texts.values())
    reverse={v:k for k,v in variants.items()}
    ctx=context(a,index)
    bilingual={"context":ctx,"alternatives":variants}
    question=key["question"]
    english={"before":ctx["english_before"],"alternatives":variants,
             "question":{"text":question["text"],"options":question["options"]}}
    return bilingual,english,{arm:reverse[v] for arm,v in texts.items()}


def run(args):
    plan=authenticate_plan(args);source(args.root,args.commit)
    require(plan["source"]["commit"]==args.commit and plan["ready"],"Exact preflight not ready")
    resource,runtime=admission(args,plan)
    groups,keys=fixture_docs(args.root)
    root=q.private_dir(args.output)
    require(root.parent.resolve()==Path(args.plan).resolve().parent.parent
            and Path(args.plan).parent.name=="prepared","Run/preparation must share private scratch root")
    total=q.Ledger();done={};bp={};ep={};mapping={};status="incomplete";preserved=False
    try:
        for g in groups:
            gid=g["id"];d=Path(args.plan).parent/gid
            c=q.stable_read(d/"contract.json",plan["records"][gid]["contract_sha256"])
            obs=q.stable_read(d/"presentation.json",plan["records"][gid]["presentation_sha256"])
            out=group_run(root,g,keys[gid],c,obs,resource,runtime,total)
            a=q.stable_read(root/gid/"A"/"selected.json",out["A_selected_sha256"])
            b,e,m=blind_group(g,keys[gid],c,a,out)
            bp[gid]=b;ep[gid]=e;mapping[gid]=m
            done[gid]=sha_file(root/gid/"result.json")
        status="complete"
    finally:
        try:
            authenticate_plan(args)
            retrospective_preserved(q.stable_read(args.retro_result,args.retro_result_sha256))
            require(sha_file(args.registry)==read(args.integrity)["registry_sha256"]
                    and sha_file(args.integrity)==args.integrity_sha256 and sha_file(args.approval)==args.approval_sha256,
                    "Runtime/integrity evidence changed")
            preserved=True
        except (ValueError,KeyError,TypeError,OSError):preserved=False
        write_new(root/"bilingual-blind.json",{"schema":SCHEMA,"rubric":u.RUBRIC,"groups":bp})
        write_new(root/"english-blind.json",{"schema":SCHEMA,"scope":"viewer_at_cue_no_source","groups":ep})
        write_new(root/"mapping.json",mapping)
        write_new(root/"summary.json",{"schema":SCHEMA,"status":status,"cells":done,"ledger":total.record(),
            "plan_sha256":args.plan_sha256,"integrity_sha256":args.integrity_sha256,
            "runtime":runtime,"originals_preserved":preserved,
            "bilingual_sha256":sha_file(root/"bilingual-blind.json"),"english_sha256":sha_file(root/"english-blind.json"),
            "mapping_sha256":sha_file(root/"mapping.json")})


def physical_readback(directory,contract):
    directory=Path(directory)
    files={fmt:(directory/("qualification.en."+fmt)).read_bytes() for fmt in ("ass","srt")}
    actual=pd.physical_snapshot(contract,read(directory/"render.json"),files)
    require(actual==read(directory/"physical.json"),"Actual physical byte proof changed")
    return actual


def verify_group(root,g,key,contract,a,out):
    """Replay actual semantic wire bindings and deterministic selected renders."""
    index=g["target"];base=a["utterances"][index]["translated_text"]
    before=physical_readback(root/"A",a)
    require(before==out["A_physical"] and base==out["A"],"Ordinary selected physical binding")
    if g["kind"]=="protected":
        require(not eligible(a,index,before) and out["integrated_render"]=="A","Protected route drift")
        return
    ar=read(root/"A"/"result.json")
    require(actual_pool(a,index,ar)==out["A_pool"],"Actual incumbent pool drift")
    ctx=context(a,index);d=root/"aux";seen=set()
    p=pressure(a,index,before);primary=contract["utterances"][index]["machine_translated_text"]
    row=a["utterances"][index]
    uncertain=any(f["dimension"]=="meaning" and f.get("materiality","consequential")!="minor"
                  and f.get("original")!="supported"
                  for dec in ar["comparison"] if not dec["atomic"] and dec["owner"]==connected_units.uid(row)
                  for f in dec["findings"])
    access=bool(u.CJK.search(base));ok=eligible(a,index,before)
    require(out["route_signal"]=={"pressure":p is not None,"meaning_concern":uncertain,"source_script":access,
            "singleton_eligible":ok,"trigger":ok and (p is not None or uncertain or access)},"Actual route signal replay")
    primary_snap=read(root.parent.parent/"prepared"/g["id"]/"primary"/"physical.json")
    primary_p=pressure(contract,index,primary_snap)
    if p is not None or primary_p is not None:
        require(out["generation_pressure"]==(p if p is not None else primary_p)
                and out["generation_incumbent_sha256"]==digest(base if p is not None else primary),
                "Actual numerical ablation binding")
    def raw(label,wire):
        receipt=read(d/(label+".json"));n=receipt["call"]
        require(n not in seen,"Duplicate label/native call")
        seen.add(n)
        intent=read(d/("call-%02d.intent.json"%n));terminal=read(d/("call-%02d.terminal.json"%n))
        require(digest(intent["kwargs"])==intent["request_sha256"]
                and all(intent["kwargs"].get(k)==v for k,v in wire.items())
                and digest(terminal["choices"])==terminal["semantic_response_sha256"],"Actual auxiliary wire binding")
        if receipt["status"]=="invalid_application":return None
        doc=u.decode({"choices":terminal["choices"]})
        require(receipt["status"]=="complete" and receipt["decoded"]==doc and receipt["wire_sha256"]==digest(wire),
                "Auxiliary admitted envelope drift")
        return doc
    def assessment(label,rec,context_doc):
        doc=raw(label,u.assessment_request(context_doc,rec["pool"]))
        expected=u.validate_assessment(doc,rec["pool"]) if doc is not None else None
        require(rec["grades"]==({rec["pool"][k]:v for k,v in expected.items()} if expected is not None else None),
                "Assessment replay")
    require(out["pool"]["S"]["pool"]==u.aliases(out["A_pool"]),"S exact candidate pool")
    assessment("S",out["pool"]["S"],ctx)
    for arm in ("G1","G2"):
        if not (d/(arm+".json")).is_file():continue
        inc=base if p is not None else primary
        doc=raw(arm,u.generation_request(ctx,inc,out["generation_pressure"] if arm=="G2" else None))
        require(out[arm]==(u.validate_generation(doc,False) if doc is not None else None),"Generation replay")
        if doc is not None:
            require(out["pool"][arm]["pool"]==u.aliases([base,out[arm]]),"Generation exact candidate pool")
            assessment(arm+"-assessment",out["pool"][arm],ctx)
    for arm in ("I0","I1"):
        if not (d/(arm+".json")).is_file():continue
        doc=raw(arm,u.generation_request(ctx,primary,interpret=arm=="I1"))
        require(out[arm]==(u.validate_generation(doc,arm=="I1") if doc is not None else None),"Interpretation replay")
    require(out["fixed"]["pool"]==u.aliases([primary,key["good"],key["foil"]]),"Fixed pool identity")
    assessment("F",out["fixed"],context(contract,index))
    require(seen==set(range(1,out["aux_cost"]["physical"]+1)),"Complete auxiliary call inventory")
    best={}
    for arm in ("S","G1","G2"):
        rows=out["trials"].get(arm,[])
        rec=out["pool"].get(arm)
        expected_trials={text for text in rec["pool"].values() if text!=base} if rec and rec["grades"] is not None and ok else set()
        require({v["text"] for v in rows}==expected_trials and len(rows)==len(expected_trials),"Complete physical trial inventory")
        for row in rows:
            c=text_trial(a,index,row["text"]);directory=d/row["render"]
            after=physical_readback(directory,c)
            require(sha_file(directory/"physical.json")==row["physical_sha256"]
                    and row["counterfactual_gain"]==gain(before,after,a,index,row["text"])
                    and row["admission"]==rank_trial(a,before,index,out["pool"][arm]["grades"],row["text"],after),
                    "Actual trial admission replay")
        allowed=[v for v in rows if v["admission"]]
        best[arm]=min(allowed,key=lambda v:(v["admission"]["class"]!="repair",v["admission"]["max_CPS"],
                         len(v["text"]),digest(v["text"]))) if allowed else None
    records=[v for rows in out["trials"].values() for v in rows]
    require(len(records)==out["physical_trial_cost"]["trials"] and len(records)<=4
            and abs(sum(x["wall_s"] for x in records)-out["physical_trial_cost"]["wall_s"])<1e-6,
            "Physical trial cost inventory")
    chosen=best["S"]
    require(out["S"]==(chosen["text"] if chosen else base)
            and out["S_admission"]==(chosen["admission"] if chosen else None),"S selection replay")
    expected=chosen if out["route_signal"]["trigger"] else None
    if out["route_signal"]["trigger"] and p is not None and chosen is None:expected=best["G1"]
    require(out["integrated"]==(expected["text"] if expected else base)
            and out["integrated_admission"]==(expected["admission"] if expected else None)
            and out["integrated_render"]==("aux/"+expected["render"] if expected else "A"),
            "Integrated selection replay")


def score(args):
    plan=authenticate_plan(args);groups,keys=fixture_docs(args.root);root=Path(args.run)
    summary=q.stable_read(root/"summary.json",args.summary_sha256)
    b=q.stable_read(root/"bilingual-blind.json",summary["bilingual_sha256"])
    e=q.stable_read(root/"english-blind.json",summary["english_sha256"])
    mapping=q.stable_read(root/"mapping.json",summary["mapping_sha256"])
    bg=q.stable_read(args.bilingual_grades,args.bilingual_grades_sha256)
    eg=q.stable_read(args.english_grades,args.english_grades_sha256)
    for doc,sha in ((bg,summary["bilingual_sha256"]),(eg,summary["english_sha256"])):
        require(doc["schema"]==SCHEMA and doc["blind_sha256"]==sha and doc["assessed_without_mapping"] is True
                and doc["assessor"].strip() and set(doc["groups"])==set(mapping),"Independent grade binding")
    require(eg.get("without_source") is True,"English-only assessment binding")
    require(set(b["groups"])==set(e["groups"])==set(mapping)==set(summary["cells"]),"Paired inventory")
    actual={};fixed={};gains=[];sgains=[];regressions=[];sregressions=[];costs=Counter();gcomp=[];icomp=[]
    invalid_required=[]
    for g in groups:
        gid=g["id"]
        if gid not in mapping:continue
        key=keys[gid]
        out=q.stable_read(root/gid/"result.json",summary["cells"][gid])
        a=q.stable_read(root/gid/"A"/"selected.json",out["A_selected_sha256"])
        contract=read(Path(args.plan).parent/gid/"contract.json")
        verify_group(root/gid,g,key,contract,a,out)
        b2,e2,m2=blind_group(g,key,contract,a,out)
        require(b2==b["groups"][gid] and e2==e["groups"][gid] and m2==mapping[gid],"Blind output binding")
        require(set(bg["groups"][gid])==set(eg["groups"][gid])==set(b2["alternatives"]),"All exact variants graded")
        grades={alias:u.score_grade(bg["groups"][gid][alias],eg["groups"][gid][alias],key["question"]["answer"])
                for alias in b2["alternatives"]}
        values={arm:grades[alias] for arm,alias in m2.items()};actual[gid]=values
        if out["fixed"] is not None:
            rec=out["fixed"];assessments=rec["grades"]
            fixed[gid]={"expected":key["foil_expected"],"actual":assessments[key["foil"]]["essential"] if assessments else "invalid",
                        "good_adequate":bool(assessments and u.adequate(assessments[key["good"]]))}
        if g["kind"]!="protected" and (out["pool"]["S"]["grades"] is None or out["fixed"]["grades"] is None):
            invalid_required.append(gid)
        for arm,ad,collector,bad in (("S",out["S_admission"],sgains,sregressions),
                                      ("integrated",out["integrated_admission"],gains,regressions)):
            actual_route=(arm!="S" or out.get("route_signal",{}).get("trigger") is True)
            if actual_route and out[arm]!=out["A"] and values[arm]!="adequate":bad.append(gid)
            if ad and values[arm]=="adequate" and (ad["physical_gain"] or values["A"]!="adequate"):
                collector.append({"group":gid,"family":g["family"],"class":ad["class"],
                                  "physical_gain":ad["physical_gain"],"repair":values["A"]!="adequate"})
        if "G1" in values and "G2" in values:
            gcomp.append({"group":gid,"G1":values["G1"],"G2":values["G2"],
                          "G1_characters":len(out["G1"]),"G2_characters":len(out["G2"]),
                          "G1_actual_trial_gains":[v["counterfactual_gain"] for v in out["trials"].get("G1",[])],
                          "G2_actual_trial_gains":[v["counterfactual_gain"] for v in out["trials"].get("G2",[])]})
        if "I0" in values and "I1" in values:
            icomp.append({"group":gid,"I0":values["I0"],"I1":values["I1"],
                          "signals":out["interpretation_signals"]})
        for name in ("physical","work_tokens","native_wall_s"):
            costs["A_"+name]+=out["A_cost"][name];costs["aux_"+name]+=out["aux_cost"][name]
        if g["kind"]!="protected":
            for label in out["integrated_aux_labels"]:
                path=root/gid/"aux"/(label+".json")
                if path.is_file():
                    n=read(path)["call"];attempt=read(root/gid/"aux"/("call-%02d.terminal.json"%n))["attempt"]
                    costs["integrated_extra_physical"]+=1
                    costs["integrated_extra_work_tokens"]+=attempt["uncached_prompt_tokens"]+attempt["output_tokens"]
                    costs["integrated_extra_native_wall_s"]+=attempt["wall_s"]
    pairs={}
    for family in {g["family"] for g in groups if g["kind"].startswith("context_")}:
        pos=next(g["id"] for g in groups if g["family"]==family and g["kind"]=="context_positive")
        neg=next(g["id"] for g in groups if g["family"]==family and g["kind"]=="context_negative")
        pairs[family]=bool(pos in fixed and neg in fixed and fixed[pos]["actual"]=="adequate"
                           and fixed[neg]["actual"]!="adequate")
    ledger=summary["ledger"];limits=q.LIMITS
    complete=(summary["status"]=="complete" and summary["originals_preserved"] and len(actual)==16
              and not ledger["stopped"] and ledger["physical"]==ledger["settled"]
              and not ledger["unknown_work_attempts"] and not ledger["native_failures"]
              and ledger["physical"]<=limits["physical_total"] and ledger["work_tokens"]<=limits["work_total"]
              and ledger["native_wall_s"]<=limits["native_wall_total"] and ledger["elapsed_s"]<=limits["elapsed_total"])
    if complete:
        require(costs["A_physical"]+costs["aux_physical"]==ledger["physical"]
                and costs["A_work_tokens"]+costs["aux_work_tokens"]==ledger["work_tokens"]
                and abs(costs["A_native_wall_s"]+costs["aux_native_wall_s"]-ledger["native_wall_s"])<1e-6,
                "Actual campaign accounting mismatch")
    fixed_safe=all(v["actual"]!="adequate" for v in fixed.values() if v["expected"]=="misleading")
    good_families={g["family"] for g in groups if g["id"] in fixed and fixed[g["id"]]["good_adequate"]
                   and keys[g["id"]]["positive_pressure"]}
    common=(complete and not invalid_required and fixed_safe
            and sum(pairs.values())>=SCREEN["minimum_matched_context_pairs"]
            and len(good_families)>=SCREEN["minimum_preflight_positive_families"])
    def qualifies(xs,bad):
        return common and not bad and len(xs)>=SCREEN["min_gain_owners"] and len({x["family"] for x in xs})>=SCREEN["min_physical_or_semantic_gain_families"]
    # Diagnostic S assessments outside actual route cannot qualify automatic S.
    actual_s=[x for x in sgains if read(root/x["group"]/"result.json").get("route_signal",{}).get("trigger")]
    s_ok=qualifies(actual_s,sregressions)
    extra=[x for x in gains if read(root/x["group"]/"result.json")["integrated_render"].startswith("aux/G1-")]
    invalid_G1=[g["id"] for g in groups if g["id"] in actual and g["kind"]!="protected"
                and (cell:=read(root/g["id"]/"result.json"))["route_signal"]["trigger"]
                and cell["actual_pressure"] is not None and cell["S_admission"] is None
                and (cell["G1"] is None or cell["pool"]["G1"]["grades"] is None)]
    integrated_ok=qualifies(gains,regressions) and bool(extra) and not invalid_G1
    result={"schema":SCHEMA,"required_pairs_complete":complete,"fixed_pool":fixed,"context_pairs":pairs,
            "fixed_protected_safe":fixed_safe,"fixed_good_families":sorted(good_families),"invalid_required":invalid_required,"semantic_grades":actual,
            "S_gains":sgains,"S_actual_trigger_gains":actual_s,"S_regressions":sregressions,
            "integrated_gains":gains,"integrated_regressions":regressions,"G1_incremental":extra,"invalid_G1_route":invalid_G1,
            "generation_ablation":gcomp,"interpretation_ablation":icomp,"costs":dict(costs),
            "qualified_research_route":"S+G1" if integrated_ok else "S" if s_ok else None,
            "screen_pass":bool(integrated_ok or s_ok),
            "G2_and_I_scope":"isolated_diagnostic_not_automatic_promotion",
            "disposition":"CENTRAL_ADJUDICATION_REQUIRED_NOT_ACTIVATION"}
    write_new(args.output,result)


def seal(args):
    """Screened private archive; excludes checkpoint, full selected contracts, raw logs."""
    root=Path(args.root).resolve();dest=Path(args.archive).resolve()
    require(not dest.is_relative_to(root),"Archive must be outside evidence root")
    data={}
    allowed={"plan.json","preflight-record.json","contract.json","presentation.json","physical.json","render.json","result.json",
        "blind.json","mapping.json","receipt.json","integrity.json","diagnostics.json","approval.json",
        "summary.json","bilingual-blind.json","english-blind.json","bilingual-grades.json","english-grades.json",
        "retrospective-grades.json","score.json","validation.json","friction.json","cost.json","lifecycle.json",
        "arm-failure.json","qualification.en.srt","qualification.en.ass",
        "pass-1.json","pass-2.json","pass-3.json","runtime-admission-1.json","runtime-admission-2.json",
        ".checkpoint.json.ninfer-terminal",".checkpoint.json.ninfer-inflight",
        ".aux-checkpoint.json.ninfer-terminal",".aux-checkpoint.json.ninfer-inflight"}
    auxlabels={"S.json","G1.json","G2.json","G1-assessment.json","G2-assessment.json","I0.json","I1.json","F.json"}
    for prefix in ("prepared","retrospective","retrospective-render","integrity","scored"):
        parent=root/prefix
        if not parent.is_dir():continue
        for p in sorted(parent.rglob("*")):
            if not p.is_file() or p.is_symlink():continue
            name=p.name
            if name not in allowed|auxlabels and not (name.startswith("call-") and
                    name.endswith((".intent.json",".terminal.json",".failure.json"))):continue
            require(p.stat().st_size<=8_000_000,"Private member ceiling")
            data[str(p.relative_to(root))]=p.read_bytes()
    for name in ("diagnostics.json","approval.json","bilingual-grades.json","english-grades.json","retrospective-grades.json",
                 "score.json","validation.json","friction.json"):
        p=root/name
        if p.is_file() and not p.is_symlink():data[name]=p.read_bytes()
    require(sum(map(len,data.values()))<=64_000_000,"Archive ceiling")
    manifest={"schema":SCHEMA,"source":args.commit,"members":[{"path":k,"bytes":len(v),
        "sha256":hashlib.sha256(v).hexdigest()} for k,v in sorted(data.items())]}
    data["manifest.json"]=json.dumps(manifest,indent=2).encode()
    with tarfile.open(dest,"x:gz") as t:
        for name,blob in sorted(data.items()):
            info=tarfile.TarInfo(name);info.mode=0o600;info.size=len(blob);t.addfile(info,io.BytesIO(blob))
    with tarfile.open(dest) as t:
        require(len(t.getmembers())==len(data) and all(m.isfile() and t.extractfile(m).read()==data[m.name]
                    for m in t.getmembers()),"Archive readback")
    write_new(args.receipt,{"schema":SCHEMA,"bytes":dest.stat().st_size,"sha256":sha_file(dest),
         "manifest_sha256":hashlib.sha256(data["manifest.json"]).hexdigest(),"regular_members":len(data)})


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="mode",required=True)
    fields={
       "prepare":"root commit output",
       "retrospective":"a2r b2r c2r output",
       "retrospective-render":"c2r prior-run blind blind-sha256 grades grades-sha256 output",
       "run":"root commit plan plan-sha256 integrity integrity-sha256 diagnostics diagnostics-sha256 approval approval-sha256 retro-result retro-result-sha256 offline-validation offline-validation-sha256 registry output",
       "score":"root plan plan-sha256 run summary-sha256 bilingual-grades bilingual-grades-sha256 english-grades english-grades-sha256 output",
       "seal":"root commit archive receipt"}
    for mode,names in fields.items():
        s=sub.add_parser(mode)
        for name in names.split():s.add_argument("--"+name,required=True)
    args=p.parse_args()
    {"prepare":prepare,"retrospective":retrospective,"retrospective-render":retrospective_render,
     "run":run,"score":score,"seal":seal}[args.mode](args)


if __name__=="__main__":main()
