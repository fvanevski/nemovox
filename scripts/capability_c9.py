"""C9 independent human assessment of retained private development evidence.

No inference, no external services, no corpus reopening, no promotion authority.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import html
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from scripts.capability_eval import (digest, keys, require, private_root, private_file,
    read_private, write_private, verify_git_source, verify_execution_source, _pairs)
from scripts.capability_c8_runtime import ROOT, c8_contract
from scripts.capability_c8_basalt_continuation import (contract as old_contract,
    continuity, summarize as prior_summary, verify_release as old_verify_release, exclusive_bytes)
from scripts.capability_c8_evidence import (retained, control_cfg, load_rows, qe_requests, decision, output)
from scripts.capability_c7 import read_result, MODELS

CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C9_CONTRACT.json"
UI=ROOT/"docs/capability-evaluation/c9-review.js"
LANGS=("fr","ja","zh")
LABELS=("A","B","C")
SOURCE=("assessable","underdetermined","unassessable")
T1=("consistent","material_difference","unverifiable")
STATUS=("adequate","material_error","uncertain")
ERRORS=("polarity","agency","omission","unsupported_specificity","chronology","factual_detail",
        "idiom_pragmatics","other_material","translation_uncertain")
ATTEST=("human_bilingual","independent_of_candidate_development","no_item_level_model_identity",
        "no_prior_item_level_evaluator_results","no_ai_assistance","local_authorized_access")

def contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def verify_release(r,expected,code,c):
    keys(r,"schema code_sha contract_sha256 prior_plan_sha256")
    require(r=={"schema":"nemovox-issue59-c9-release/v1","code_sha":code,
                "contract_sha256":digest(c),"prior_plan_sha256":c["plan_sha256"]}
            and digest(r)==expected,"c9_release_binding")

def archived_summary(path,c):
    p=private_file(path)
    raw=p.read_bytes()
    require(len(raw)==c["prior_archive_bytes"] and sha(raw)==c["prior_archive_sha256"],"c8b_archive_identity")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as t:
        members=t.getmembers()
        require(len(members)==c["prior_archive_members"] and len({m.name for m in members})==len(members)
                and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                    and ".." not in PurePosixPath(m.name).parts and "\\" not in m.name for m in members),
                "c8b_archive_members")
        b=t.extractfile(c["prior_summary_path"]).read()
    require(sha(b)==c["prior_summary_sha256"],"c8b_summary_identity")
    return json.loads(b,object_pairs_hook=_pairs)

def authenticate(a,c):
    old=old_contract()
    old_verify_release(read_private(a.basalt_release),c["prior_release_sha256"],c["prior_head"],old)
    plan,s=continuity(a.prior_c8,a.prior_dev,a.prior_archive,a.prior_release,old)
    accepted=archived_summary(a.basalt_archive,c)
    require(not (a.prior_basalt/"recovery").exists(),"unexpected_basalt_recovery")
    require(prior_summary(a.prior_basalt,a.prior_c8,plan,s,old,c["prior_head"],c["prior_release_sha256"])==accepted,
            "c8b_projection_identity")
    require(accepted["qualification"] is False and accepted["test_content_read"] is False
            and digest(plan)==c["plan_sha256"],"development_scope")
    cohort,rows=retained(a.prior_dev,c8_contract())
    r,st,res=read_result(a.prior_c8/"riva",cohort,control_cfg("riva"),old["prior_head"],old["prior_release_sha256"])
    require(st=="returned" and len(r)==120 and digest(res)==old["receipt_sets"]["riva"],"riva_continuity")
    rows["riva"]=r
    engines={m:load_rows(path,plan["requests"],individual_attempts=True) for m,path in
             (("ninfer",a.prior_c8/"ninfer"),("basalt",a.prior_basalt/"initial"/"basalt"))}
    qe=load_rows(a.prior_c8/"metricx",qe_requests(plan))
    require(digest(cohort)==c["cohort_sha256"] and all(len(v)==76 and all(x["state"]=="succeeded" for x in v.values()) for v in engines.values())
            and digest(engines["basalt"])==c["basalt_receipt_set_sha256"]
            and digest(engines["ninfer"])==old["receipt_sets"]["ninfer"]
            and len(qe)==72 and digest(qe)==old["receipt_sets"]["metricx"],"c9_receipt_continuity")
    # Rebind source and all three candidates to actual retained native receipts.
    src={x["id"]:x for x in read_private(a.prior_c8/"source-review-private.json")}
    blind={x["id"]:x for x in read_private(a.prior_c8/"candidate-review-private.json")}
    key={x["id"]:x for x in read_private(a.prior_c8/"reference-and-blind-key-private.json")}
    require(len(src)==len(blind)==len(key)==120,"c8_review_coverage")
    for x in cohort["records"]:
        rid=x["id"]
        require(src[rid]["T1"]==x["t1"] and src[rid]["T2"]==x["source"]
                and blind[rid]["source"]==x["source"] and key[rid]["publisher_reference"]==x["reference"]
                and set(key[rid]["mapping"].values())==set(MODELS)
                and set(blind[rid]["alternatives"])==set(LABELS)
                and all(blind[rid]["alternatives"][label]==output(rows,m,rid)
                        for label,m in key[rid]["mapping"].items()),"c8_review_receipt_binding")
    return cohort,rows,plan,engines,qe

def build_packets(cohort,rows,plan,code,release_sha):
    natural=[x for x in plan["requests"] if x["kind"]=="natural"]
    by_id={x["request"]["owners"][0]["id"]:x for x in natural}
    require(len(by_id)==36,"frozen_pair_coverage")
    packets={};mapping={}
    for lang in LANGS:
        recs=[r for r in cohort["records"] if r["direction"]==lang+"-en"]
        require(len(recs)==40,"review_direction_coverage")
        for phase in ("priority","remaining"):
            selected=[r for r in recs if (r["id"] in by_id)==(phase=="priority")]
            require(len(selected)==(12 if phase=="priority" else 28),"review_batch_coverage")
            items=[]
            for r in sorted(selected,key=lambda x:digest(["c9-order",x["id"]])):
                rid=r["id"];opaque=digest(["c9-review-id",rid])[:24]
                models=sorted(MODELS,key=lambda m:digest(["c9-review-order",rid,m]))
                labels=dict(zip(LABELS,models,strict=True))
                require(opaque not in mapping,"review_id_collision")
                mapping[opaque]={"record_id":rid,"labels":labels,"batch":lang+"-"+phase}
                alts={label:output(rows,m,rid) for label,m in labels.items()}
                require(all(isinstance(v,str) and v.strip() for v in alts.values()),"review_candidate_missing")
                items.append({"id":opaque,"T1":r["t1"],"T2":r["source"],"alternatives":alts})
            batch=lang+"-"+phase
            packets[batch]={"schema":"nemovox-c9-blind-review/v1","batch":batch,"direction":lang+"-en",
                "code_sha":code,"release_sha256":release_sha,"items":items}
    require(len(mapping)==120,"review_record_count")
    return packets,mapping

def option_list(values):
    return '<option value="">Select...</option>'+''.join(
        '<option value="'+html.escape(v,quote=True)+'">'+html.escape(v.replace("_"," "))+'</option>' for v in values)

def render(packet,js):
    # Untrusted corpus/candidate text is escaped as text, never embedded as JS.
    E=lambda v:html.escape(str(v),quote=True)
    fields=[]
    for x in packet["items"]:
        cards=[]
        for label,v in x["alternatives"].items():
            cards.append(f'<section class="candidate" data-label="{label}"><h3>Alternative {label}</h3>'
                f'<pre>{E(v)}</pre><label>Adequacy <select class="status">{option_list(STATUS)}</select></label> '
                f'<label>Principal issue <select class="error">{option_list(ERRORS)}</select></label>'
                '<label>Private rationale (required for material error or uncertainty)<textarea class="note" maxlength="2000"></textarea></label></section>')
        fields.append(f'<article data-id="{E(x["id"])}"><h2>Record {len(fields)+1}</h2>'
            f'<p>Original transcription layer (T1):</p><pre>{E(x["T1"] if x["T1"] is not None else "[unavailable]")}</pre>'
            f'<p>Cleaned source actually translated (T2):</p><pre>{E(x["T2"])}</pre>'
            f'<label>T2 relative to T1 <select class="t1">{option_list(T1)}</select></label> '
            f'<label>Source assessability <select class="source">{option_list(SOURCE)}</select></label>'
            '<label>Source rationale (required if not assessable or T1 differs materially)<textarea class="source-note" maxlength="2000"></textarea></label>'
            '<details><summary>Review English alternatives after source judgment</summary>'+''.join(cards)+'</details>'
            '<label><input type="checkbox" class="done"> Seal this record in the downloaded draft</label></article>')
    attest=''.join(f'<label><input type="checkbox" class="attest" data-key="{k}"> {E(k.replace("_"," "))}</label>' for k in ATTEST)
    return ('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; connect-src \'none\'; form-action \'none\'; base-uri \'none\'">'
        '<title>Private blinded translation review</title><style>'
        'body{max-width:940px;margin:24px auto;padding:0 20px;font:16px/1.5 system-ui;color:#20242b;background:#f7f8fa}'
        'article,header{background:white;border:1px solid #c9ced5;border-radius:8px;padding:20px;margin:18px 0}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:#eef1f5;padding:12px}'
        'label{display:block;margin:10px 0}textarea{display:block;width:100%;box-sizing:border-box;min-height:55px}'
        'select,button,input{font:inherit}section{border-top:1px solid #ddd;padding:8px 0}button{padding:10px 18px}'
        '</style><body data-batch="'+E(packet["batch"])+'" data-packet="'+digest(packet)+'">'
        '<header><h1>Private bilingual review: '+E(packet["direction"])+'</h1>'
        '<p>Work offline. Do not use translation tools, AI, model identities, evaluator decisions or publisher references. '
        'Judge T2 meaning, using T1 only to identify consequential source-cleanup uncertainty. No audio authority. '
        'Source unresolved means the comparative judgment cannot be made; do not invent context. '
        'Adequate means preserves consequential meaning in readable English; natural condensation and paraphrase are allowed. '
        'Material error means consequential loss, distortion or unsupported specificity. Uncertain means you cannot decide. '
        'For assessable records judge each alternative independently, not just the best one. '
        'Complete any subset, tick each completed record, then download the private JSON draft. '
        'For unresolved source, leave alternative ratings blank. The operator seals judgments before evaluator unblinding.</p>'
        '<label>Reviewer pseudonym (private)<input id="reviewer" maxlength="80" autocomplete="off"></label>'
        '<label>Language competence and relevant experience (private)<textarea id="competence" maxlength="1000"></textarea></label>'
        +attest+'</header>'+''.join(fields)+
        '<label>Resume an earlier local draft for this same page <input type="file" id="resume" accept="application/json,.json"></label>'
        '<button id="download" type="button">Download completed judgments</button><p id="message" role="status"></p><script>'
        +js+'</script></body></html>')

def validate_review(doc,packet):
    keys(doc,"schema batch packet_sha256 reviewer competence attestations rows")
    require(doc["schema"]=="nemovox-c9-human-review/v1" and doc["batch"]==packet["batch"]
            and doc["packet_sha256"]==digest(packet),"review_packet_binding")
    for k,limit in (("reviewer",80),("competence",1000)):
        require(isinstance(doc[k],str) and 0<len(doc[k].strip())<=limit,"reviewer_metadata")
    require(doc["attestations"]==dict.fromkeys(ATTEST,True)
            and all(type(v) is bool for v in doc["attestations"].values()),"human_independence_attestation")
    expected={x["id"]:x for x in packet["items"]}
    require(isinstance(doc["rows"],list) and 0<len(doc["rows"])<=len(expected),"review_rows")
    seen=set()
    for r in doc["rows"]:
        keys(r,"id source_status t1_status source_note candidates")
        require(r["id"] in expected and r["id"] not in seen,"review_row_identity");seen.add(r["id"])
        require(r["source_status"] in SOURCE and r["t1_status"] in T1,"source_assessment")
        if not expected[r["id"]]["T1"]:
            require(r["t1_status"]=="unverifiable","missing_t1_not_verified")
        require(isinstance(r["source_note"],str) and len(r["source_note"])<=2000,"source_note")
        if r["t1_status"]=="material_difference":
            require(r["source_status"]=="unassessable","source_cleanup_conflict")
        if r["source_status"]!="assessable":
            require(len(r["source_note"].strip())>=8 and r["candidates"] is None,"source_uncertainty_boundary")
            continue
        require(isinstance(r["candidates"],dict) and set(r["candidates"])==set(LABELS),"candidate_coverage")
        for v in r["candidates"].values():
            keys(v,"status error note")
            require(v["status"] in STATUS and isinstance(v["note"],str) and len(v["note"])<=2000,"candidate_assessment")
            if v["status"]=="adequate":
                require(v["error"] is None,"adequate_error_conflict")
            else:
                require(v["error"] in ERRORS and len(v["note"].strip())>=8,"candidate_rationale")
                require((v["status"]=="uncertain")==(v["error"]=="translation_uncertain"),"error_status_conflict")
    return doc

def truth(source,ratings):
    if source=="underdetermined":return "ambiguous"
    if source!="assessable":return "abstain"
    a,b=(ratings[m] for m in MODELS[1:])
    if "uncertain" in (a,b):return "abstain"
    if a==b:return "equivalent" if a=="adequate" else "both_bad"
    return MODELS[1] if a=="adequate" else MODELS[2]

def score_decision(counts,expected,actual,ratings):
    counts["reviewed_pairs"]+=1
    counts["human_"+expected]+=1
    if expected in MODELS[1:]:
        counts["human_decisive"]+=1
    if actual is None:
        counts["missing"]+=1
        if expected in MODELS[1:]:counts["missing_decisive"]+=1
        return
    counts["valid"]+=1
    counts["agreement"]+=int(actual==expected)
    if expected in MODELS[1:]:
        counts["correct_decisive"]+=int(actual==expected)
        counts["missed_decisive"]+=int(actual!=expected)
    if actual in MODELS[1:]:
        counts["selected"]+=1
        counts["selected_known_material_error"]+=int(ratings.get(actual)=="material_error")
        counts["selected_unassessable_or_uncertain"]+=int(ratings.get(actual) in (None,"uncertain"))
    counts["unsafe_equivalence"]+=int(actual=="equivalent" and expected not in {"equivalent","ambiguous","abstain"})
    counts["forced_choice_on_ambiguous_or_unassessable"]+=int(expected in {"ambiguous","abstain"} and actual in MODELS[1:])

def aggregate(packets,mapping,docs,plan,engines,qe):
    human={}
    for batch,doc in docs.items():
        for r in validate_review(doc,packets[batch])["rows"]:
            m=mapping[r["id"]];rid=m["record_id"]
            require(rid not in human,"duplicate_review_record")
            ratings={m["labels"][l]:v["status"] for l,v in (r["candidates"] or {}).items()}
            errors={m["labels"][l]:v["error"] for l,v in (r["candidates"] or {}).items()}
            human[rid]=(r["source_status"],r["t1_status"],ratings,errors)
    pair_by_id={x["request"]["owners"][0]["id"]:x for x in plan["requests"] if x["kind"]=="natural"}
    groups={}
    for lang in LANGS:
        g={}
        for subset in ("priority","remaining","all"):
            ids=[m["record_id"] for m in mapping.values() if m["batch"].startswith(lang+"-")
                and (subset=="all" or m["batch"]==lang+"-"+subset)]
            source=Counter();t1=Counter();models={m:Counter() for m in MODELS}
            errors={m:Counter() for m in MODELS};comparisons={m:Counter() for m in MODELS[1:]}
            planned_pairs=sum(rid in pair_by_id for rid in ids)
            pairs={m:Counter({"planned_pairs":planned_pairs}) for m in ("ninfer","basalt","metricx")}
            common=Counter({"planned_pairs":planned_pairs})
            for rid in ids:
                if rid not in human:
                    source["not_reviewed"]+=1
                    for m in MODELS:models[m]["not_reviewed"]+=1
                    continue
                status,fidelity,rating,error=human[rid];source[status]+=1;t1[fidelity]+=1
                for m in MODELS:
                    v=rating.get(m,"not_assessed");models[m][v]+=1
                    if error.get(m):errors[m][error[m]]+=1
                for m in MODELS[1:]:
                    a,b=rating.get("riva"),rating.get(m);counts=comparisons[m]
                    if a not in ("adequate","material_error") or b not in ("adequate","material_error"):
                        counts["unassessed_or_uncertain"]+=1
                    else:
                        counts["matched_binary_adequacy"]+=1
                        counts["gain_vs_riva" if a=="material_error" and b=="adequate" else
                            "loss_vs_riva" if a=="adequate" and b=="material_error" else
                            "both_adequate" if a=="adequate" else "both_material_error"]+=1
                if rid not in pair_by_id:continue
                item=pair_by_id[rid];iid=item["id"];expected=truth(status,rating)
                choices={m:decision(item,engines[m].get(iid,{})) for m in ("ninfer","basalt")}
                for m,v in choices.items():score_decision(pairs[m],expected,v,rating)
                if all(v is not None for v in choices.values()):
                    common["both_valid"]+=1
                    common["ninfer_agreement"]+=int(choices["ninfer"]==expected)
                    common["basalt_agreement"]+=int(choices["basalt"]==expected)
                    if expected in MODELS[1:]:
                        common["human_decisive"]+=1
                        for m,v in choices.items():common[m+"_correct_decisive"]+=int(v==expected)
                qrows=[qe.get(iid+"-"+l,{}) for l in ("A","B")]
                q=pairs["metricx"];q["reviewed_pairs"]+=1
                if not all(x.get("state")=="succeeded" for x in qrows):q["missing"]+=1;continue
                a,b=(x["receipt"]["result"]["score"] for x in qrows)
                if a is None or b is None:q["missing"]+=1;continue
                pref=item["mapping"]["A" if a<b else "B"] if a!=b else "tie"
                q["both_scored"]+=1
                if expected in MODELS[1:]:
                    q["human_decisive"]+=1;q["rank_correct"]+=int(pref==expected)
                    q["rank_wrong"]+=int(pref not in (expected,"tie"));q["tie_on_decisive"]+=int(pref=="tie")
                else:q["nondecisive_human"]+=1
                q["lower_score_material_error"]+=int(rating.get(pref)=="material_error")
            g[subset]={"planned":len(ids),"reviewed":sum(rid in human for rid in ids),"source":dict(source),
                "t1_consistency":dict(t1),"candidate_status":{m:dict(v) for m,v in models.items()},
                "candidate_error_categories":{m:dict(v) for m,v in errors.items()},
                "paired_vs_riva":{m:dict(v) for m,v in comparisons.items()},
                "pair_diagnostics":{m:dict(v) for m,v in pairs.items()},"common_reasoning":dict(common)}
        groups[lang]=g
    return {"reviewed":len(human),"planned":120,"groups":groups,
            "review_authority":"OPERATOR_CONFIRMED_HUMAN_ATTESTATIONS" if human else "NOT_ASSESSED",
            "independence_verification":"OPERATOR_ATTESTATION_ONLY" if human else "NOT_ESTABLISHED",
            "qualification":False,"conversation_independence":"UNVERIFIED",
            "source_scope":"T2-relative text; no audio authority","validation":"NOT_AUTHORIZED",
            "holdout":"NOT_AUTHORIZED","production_promotion":"NOT_AUTHORIZED"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","assess"])
    for k in ("root","prior-c8","prior-dev","prior-archive","prior-release","prior-basalt","basalt-archive","basalt-release","release","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--release-sha",required=True)
    p.add_argument("--judgments-dir",type=Path)
    p.add_argument("--seal-dir",type=Path)
    p.add_argument("--operator-confirmed-human-review",action="store_true")
    a=p.parse_args()
    root=private_root(a.root);c=contract()
    output_path=Path(a.output).absolute()
    private_root(output_path.parent)
    for k in ("prior_c8","prior_dev","prior_basalt"):
        prior=private_root(getattr(a,k))
        require(root!=prior and not root.is_relative_to(prior) and not prior.is_relative_to(root)
                and not output_path.is_relative_to(prior),"separate_review_root")
    code=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    verify_git_source(ROOT,code,[Path(__file__).absolute(),CONTRACT,UI])
    verify_execution_source({"code_sha":code},{})
    verify_release(read_private(a.release),a.release_sha,code,c)
    cohort,rows,plan,engines,qe=authenticate(a,c)
    packets,mapping=build_packets(cohort,rows,plan,code,a.release_sha)
    js=UI.read_text(encoding="utf-8")
    require("</script" not in js.lower(),"review_script_boundary")
    rendered={k:render(v,js).encode("utf-8") for k,v in packets.items()}
    commitment={"schema":"nemovox-c9-review-commitment/v1","code_sha":code,"release_sha256":a.release_sha,
        "prior_plan_sha256":digest(plan),"packet_sha256":{k:digest(v) for k,v in packets.items()},
        "page_sha256":{k:sha(v) for k,v in rendered.items()},
        "mapping_sha256":digest(mapping),"batch_counts":{k:len(v["items"]) for k,v in packets.items()}}
    if a.action=="prepare":
        require(a.judgments_dir is None and a.seal_dir is None and not a.operator_confirmed_human_review,"prepare_only")
        pages=root/"reviewer-pages";pages.mkdir(mode=0o700)
        for k,v in rendered.items():
            exclusive_bytes(pages/(k+".html"),v)
        write_private(root/"review-key-private.json",mapping)
        write_private(root/"commitment.json",commitment)
        write_private(a.output,commitment)
        return 0
    require(read_private(root/"commitment.json")==commitment
            and read_private(root/"review-key-private.json")==mapping,"review_commitment_drift")
    require(all(private_file(root/"reviewer-pages"/(k+".html")).read_bytes()==v
                for k,v in rendered.items()),"review_page_drift")
    docs={}
    if a.judgments_dir is not None:
        require(a.operator_confirmed_human_review and a.seal_dir is not None,"operator_review_confirmation_required")
        directory=private_root(a.judgments_dir)
        for k,packet in packets.items():
            path=directory/(k+".json")
            if path.exists():docs[k]=validate_review(read_private(path),packet)
        require(docs,"no_human_judgments")
        seal=private_root(a.seal_dir)
        require(seal!=root and not seal.is_relative_to(root) and not root.is_relative_to(seal)
                and not any(seal.is_relative_to(getattr(a,k).resolve()) or getattr(a,k).resolve().is_relative_to(seal)
                            for k in ("prior_c8","prior_dev","prior_basalt"))
                and output_path.parent==seal,"separate_seal_directory")
        # Freeze exact review snapshot before joining evaluator outcomes.
        write_private(seal/"judgments-private.json",docs)
        docs=read_private(seal/"judgments-private.json")
    else:
        require(not a.operator_confirmed_human_review and a.seal_dir is None,"no_review_mode")
    result=aggregate(packets,mapping,docs,plan,engines,qe)
    result.update(code_sha=code,release_sha256=a.release_sha,prior_plan_sha256=digest(plan),
        review_commitment_sha256=digest(commitment),sealed_judgments_sha256=digest(docs) if docs else None,
        completed_batches={k:len(v["rows"]) for k,v in docs.items()})
    write_private(a.output,result)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
