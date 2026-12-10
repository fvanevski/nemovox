"""Issue #78: bounded prospective canonical preparation, not scored review."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import time

from nvidia_transcribe import connected_units
from nvidia_transcribe.media import probe_media
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.moss_recording import process_moss_media, validate_moss_contract
from nvidia_transcribe.refinement import preserve_source_utterances
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
from nvidia_transcribe.translation import TranslationConfig, translate_utterances
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.recording_context import digest
from scripts import qualify_practical_review as q
from scripts.reference_qc import is_sha, read, require, sha_file, write_new

SCHEMA = "nemovox-78-input-preparation/v2"
# Prior blocked admission evidence: known exposed parents and missing JA
# identity prefixes. Prefixes are exclusion guards, never admission evidence.
EXPOSED = {
    "5d2fc0564eaddfc58224b61b34794cb9a86ebf133d3f69597da307af3d584e04",
    "f9c73596d3c386928e4704657af4755f71ee592f3089da7bea41dbbb9e59be94",
    "5a21d721d43401355c824ae3aff2d0ff681d7586589218ca4bcc76d18dfcff7a",
    "cf7fa8f758ab6e75ca8249bcd672826ea8fc359c5db0988e9d28e0c486ee02a0",
}
MISSING_JA = ("a746ea383f50b55d", "005c1fe524d716af", "7c229baa616115ae", "5f2882514e9e9a42")
BINDINGS = {
    "asr": "57826061bf43c59bcb2cbf024760a65a52c8117e9f3cabf703af6748b37dc50b",
    "primary_translation": "1da458055c002a62cda334f79795516724d006c23ecdac1bd8de018a7de97e2c",
    "fallback_translation": "a70126513419f14c7b2647800442ffa475b8c45b999ee0ec0640191c65770b50",
}
MT_MANIFEST = "491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca"
MAX_DURATION_S = 1800
MAX_OCCURRENCES = 600
MAX_PREPARATION_S = 3600
MAX_TOTAL_PREPARATION_S = 7200
RETAINED_ZH = "ff34f364516c28637cbd5a26b33ab0e8a7d814925c8095bd390052101626bbcd"
# Prior exposed derived crop is excluded independently of its declared lineage.
EXPOSED_CROP = "fd9b014c48cf5c47e78587dbea3fe808990f8bfcb4957c9c2aa97f838b10f8c4"


def admit_fallback(item, inventory, inventory_sha):
    require(item.get("schema")==SCHEMA and item.get("inventory_sha256")==inventory_sha,
            "Fallback must bind the frozen recovered inventory")
    require(item.get("language") in ("ja","zh") and item.get("lineage")=="original_recording"
            and item.get("recovery_exhausted") is True, "Unauthorized fallback")
    for key in ("media_sha256","parent_media_sha256","lineage_evidence_sha256",
                "recovery_evidence_sha256","selection_evidence_sha256"):
        require(is_sha(item.get(key)), "Missing fallback "+key)
    require(item["media_sha256"]==item["parent_media_sha256"], "Not an original recording")
    parent=item["parent_media_sha256"]
    retained=item.get("retained_parent_sha256s")
    require(isinstance(retained,list) and all(is_sha(x) for x in retained),
            "Missing retained-parent exclusion inventory")
    exposed={x["parent_media_sha256"] for x in inventory["exposed"]} | {EXPOSED_CROP}
    known=set(retained) | {x["parent_media_sha256"] for x in inventory["inputs"]}
    require(parent not in exposed and not parent.startswith(MISSING_JA),
            "Exposed or previously retained fallback parent")
    # The one specifically revalidated historical ZH original is eligible for
    # fresh preparation only with independent original lineage; its Riva
    # artifacts are never used. Other historical parents remain excluded.
    require(parent not in known or (item["language"]=="zh" and parent==RETAINED_ZH),
            "Exposed or previously retained fallback parent")
    stream=item.get("audio_stream")
    require(type(stream) is int and stream>=0, "Explicit audio stream required")
    media=Path(item["media"]).resolve(strict=True)
    require(sha_file(media)==parent, "Fallback original bytes mismatch")
    probe=probe_media(media,audio_stream_index=stream)
    require(math.isfinite(probe.duration_s) and 0<probe.duration_s<=MAX_DURATION_S,
            "Fallback exceeds admitted whole-recording duration")
    return media,probe


def resources_for_preparation(registry_path, registry_sha):
    require(sha_file(registry_path)==registry_sha,"Frozen registry drift")
    registry=load_model_resources(registry_path)
    resources={role:registry.resolve(role,require_local_paths=True)
               for role in (*BINDINGS,"translation_review")}
    require(all(resources[k].fingerprint()==v for k,v in BINDINGS.items()),
            "Accepted specialist preparation binding drift")
    for role in ("primary_translation","fallback_translation"):
        require(sha_file(resources[role].manifest_path)==MT_MANIFEST,
                "Accepted specialist manifest drift")
    require(sha_file(registry_path)==registry_sha,"Frozen registry drift")
    # Canonical review resource readiness only; rolling bytes are admitted
    # separately at scored-plan freeze. No reasoning acquisition.
    return resources


def prepare_one(item, inventory, inventory_sha, root, registry_path, registry_sha,
                campaign_started, *, confirm_live):
    require(confirm_live,"Explicit live preparation flag required")
    started=time.monotonic()
    media,probe=admit_fallback(item,inventory,inventory_sha)
    resources=resources_for_preparation(registry_path,registry_sha)
    lang=item["language"]
    require(time.monotonic()-campaign_started<MAX_TOTAL_PREPARATION_S
            and time.monotonic()-started<MAX_PREPARATION_S,"Preparation elapsed bound before ASR")
    # Reserve before dispatch. No resume, alternate specimen or retry of this
    # one authorization, even if the original native outcome is unknown.
    write_new(root/"preparation-intent.json",{
        "schema":SCHEMA,"language":lang,"media_sha256":item["media_sha256"],
        "inventory_sha256":inventory_sha,"lineage_evidence_sha256":item["lineage_evidence_sha256"],
        "recovery_evidence_sha256":item["recovery_evidence_sha256"],
        "selection_evidence_sha256":item["selection_evidence_sha256"],
        "duration_s":probe.duration_s,"audio_stream":item["audio_stream"],
        "max_occurrences":MAX_OCCURRENCES,"max_preparation_s":MAX_PREPARATION_S,
        "bindings":BINDINGS,"registry_sha256":registry_sha,"specialist_manifest_sha256":MT_MANIFEST})
    lifecycle=ModelLifecycle()
    # Canonical native recording producer, not a cropped/reencoded witness.
    result=process_moss_media(media,output_dir=root/"asr",resource=resources["asr"],
        lifecycle=lifecycle,source_language=lang,audio_stream_index=item["audio_stream"],resume=False)
    contract=result["contract"]
    validate_moss_contract(contract,media_path=media,source_language=lang)
    native=contract["native_dialogue"]
    manifest=read(result["manifest_path"])
    raw=read(result["native_generation_path"])
    write_new(root/"asr-evidence.json",{
        "recording_sha256":sha_file(result["contract_path"]),
        "manifest_sha256":sha_file(result["manifest_path"]),
        "generation_file_sha256":sha_file(result["native_generation_path"]),
        "media_sha256":contract["source"]["content_sha256"],"audio_sha256":native["audio_sha256"],
        "decoded_duration_s":native["decoded_duration_s"],"events":native["event_count"],
        "untimed_count":len(native["untimed_event_ids"]),
        "resource_identity_sha256":digest(manifest["key"]["resource"]),
        "generated_tokens":raw["generated_tokens"],"max_new_tokens":raw["max_new_tokens"],
        "prompt_len":raw["prompt_len"],"device":raw["device"],"dtype":raw["dtype"],
        "resume":result["resume"],"wall_s":result["total_wall_time_s"]})
    require(result["resume"]=="computed" and contract["source"]["content_sha256"]==item["media_sha256"]
            and 0<native["decoded_duration_s"]<=MAX_DURATION_S,
            "Native preparation source or duration drift")
    require(6<=len(contract["utterances"])<=MAX_OCCURRENCES,"Native occurrence bound")
    # Timed-window availability check before MT; no target-English or quality
    # selection. Connected allocation is checked again after MT.
    q.window(contract["utterances"])
    require(time.monotonic()-started<MAX_PREPARATION_S
            and time.monotonic()-campaign_started<MAX_TOTAL_PREPARATION_S,"Preparation elapsed bound before MT")
    require(sha_file(registry_path)==registry_sha
            and all(sha_file(resources[k].manifest_path)==MT_MANIFEST
                    for k in ("primary_translation","fallback_translation")),
            "Preparation resource changed before MT")
    # CLI review-off suppresses connected hypotheses. Use the same production
    # stage functions/configuration explicitly, stopping before any live review.
    rows,refinement=preserve_source_utterances(contract["utterances"])
    rows=bind_review_uncertainty(rows,contract.get("source_quality"))
    write_new(root/"mt-intent.json",{"source_sha256":sha_file(result["contract_path"]),
              "owner_count":len(rows),"connected_hypotheses":True})
    rows,translation=translate_utterances(rows,source_language=lang,
        config=TranslationConfig(backend="specialist",target_language="en",style="natural",
            connected_hypotheses=True,resource_fingerprint=BINDINGS["primary_translation"]),
        lifecycle=lifecycle,specialist_resources=resources,
        checkpoint_path=root/"translation.checkpoint.json",resume=False)
    rows=bind_review_uncertainty(rows,contract.get("source_quality"))
    # The disabled deterministic projection never calls a client.
    rows,review=review_translated_utterances(rows,source_language=lang,
        config=TranslationReviewConfig(profile="off"))
    require(review["status"]=="disabled" and not lifecycle.selected_stages,
            "Unexpected live review during preparation")
    require(all(a["id"]==b["id"] and all(a.get(k)==b.get(k) for k in
                ("source_text","source_start","source_end","speaker_id"))
                for a,b in zip(contract["utterances"],rows,strict=True)),
            "Preparation changed native source ownership")
    final={**contract,"utterances":rows,"refinement":refinement,
           "translation":translation,"translation_review":review,"target_language":"en"}
    cp=root/"translated.contract.json"
    write_new(cp,final)
    prepared={k:item[k] for k in ("language","media_sha256","parent_media_sha256","lineage",
                                  "lineage_evidence_sha256")}
    prepared.update(media=str(media),contract=str(cp),contract_sha256=sha_file(cp),
        checkpoint=str(root/"translation.checkpoint.json"),
        checkpoint_sha256=sha_file(root/"translation.checkpoint.json"))
    admitted,mt=q.admitted(prepared)
    q.window(admitted["utterances"])
    batches=translation["batches"]
    require(translation["cache_hits"]==0 and len(batches) in (1,2)
            and [x["adapter"] for x in batches] in (["hy_mt3_worker"],["hy_mt3_worker","plamo_worker"])
            and all(x["gpu_restored"] is True for x in batches),
            "Unexpected preparation batch or release")
    elapsed=time.monotonic()-started
    write_new(root/"mt-evidence.json",{
        "contract_sha256":prepared["contract_sha256"],"checkpoint_sha256":prepared["checkpoint_sha256"],
        "mt_inventory_sha256":digest(mt),"attempt_counts":mt["attempt_counts"],
        "owner_count":len(rows),"connected_candidates":translation["connected_candidate_count"],
        "connected_unavailable":translation["connected_candidates_unavailable"],
        "primary_failures":translation["primary_failures"],"fallback_occurrences":translation["fallback_occurrences"],
        "batches":batches,"cache_hits":translation["cache_hits"],"review_status":review["status"],
        "wall_s":elapsed})
    require(elapsed<=MAX_PREPARATION_S and time.monotonic()-campaign_started<=MAX_TOTAL_PREPARATION_S,
            "Preparation measured elapsed bound exceeded")
    require(sha_file(registry_path)==registry_sha
            and all(sha_file(resources[k].manifest_path)==MT_MANIFEST
                    for k in ("primary_translation","fallback_translation")),
            "Preparation resource changed")
    return prepared


def assemble(inventory, inventory_sha, fallback, root, registry_path, registry_sha, *, confirm_live=False):
    campaign_started=time.monotonic()
    require(EXPOSED <= {x["parent_media_sha256"] for x in inventory["exposed"]},
            "Known exposed parent missing from inventory")
    selected,rejected=q.select_available(inventory)
    langs={x["language"] for x in selected}
    missing={"ja","zh"}-langs
    items=[] if fallback is None else fallback
    require(isinstance(items,list) and all(isinstance(x,dict) for x in items),
            "Fallback must be a list of prospectively selected originals")
    by_lang={x.get("language"):x for x in items}
    require(len(items)==len(by_lang) and set(by_lang)==missing,
            "Exactly one prospective fallback per missing required language")
    require(not missing or confirm_live,"Explicit live preparation flag required")
    # Admit every missing input before either acquisition. A blocked second
    # input must not spend the first input's one-use reservation.
    parents={x["parent_media_sha256"] for x in selected}
    for lang in sorted(missing):
        item=by_lang[lang]
        admit_fallback(item,inventory,inventory_sha)
        parent=item["parent_media_sha256"]
        require(parent not in parents,"Duplicate original across languages")
        parents.add(parent)
    resources_for_preparation(registry_path,registry_sha)
    order=[lang for lang in ("zh","ja") if lang in missing]
    write_new(root/"preparation-plan.json",{
        "schema":SCHEMA,"inventory_sha256":inventory_sha,"registry_sha256":registry_sha,
        "order":order,"items":[{k:by_lang[lang][k] for k in
            ("language","media_sha256","lineage_evidence_sha256","selection_evidence_sha256",
             "recovery_evidence_sha256","audio_stream")} for lang in order],
        "max_per_recording_s":MAX_PREPARATION_S,"max_total_s":MAX_TOTAL_PREPARATION_S})
    original=inventory
    prepared=[]
    for lang in order:
        require(time.monotonic()-campaign_started<MAX_TOTAL_PREPARATION_S,"Preparation campaign elapsed bound")
        directory=q.private_dir(root/lang)
        item=prepare_one(by_lang[lang],original,inventory_sha,directory,registry_path,registry_sha,
                         campaign_started,confirm_live=confirm_live)
        prepared.append(item)
        # Stop before preparing another language if the completed one does
        # not pass the same canonical selection boundary.
        interim={**original,"inputs":[*original["inputs"],*prepared]}
        interim_selected,_=q.select_available(interim)
        require(lang in {x["language"] for x in interim_selected},"Prepared input not admitted")
    inventory={**original,"inputs":[*original["inputs"],*prepared]}
    selected,rejected_final=q.select(inventory)
    require(time.monotonic()-campaign_started<=MAX_TOTAL_PREPARATION_S,"Preparation measured aggregate elapsed bound exceeded")
    require(sha_file(registry_path)==registry_sha,"Frozen registry drift")
    write_new(root/"inventory.json",inventory)
    write_new(root/"input-preparation.json",{
        "schema":SCHEMA,"status":"prepared" if prepared else "retained_only",
        "prepared_languages":order,"registry_sha256":registry_sha,
        "elapsed_s":time.monotonic()-campaign_started,
        "original_inventory_sha256":inventory_sha,"final_inventory_sha256":sha_file(root/"inventory.json"),
        "selected":[{k:x[k] for k in ("language","media_sha256","contract_sha256","checkpoint_sha256",
                     "lineage_evidence_sha256","indices","owners","mt_receipt_sha256")} for x in selected],
        "prior_rejections":rejected,"final_rejections":rejected_final})


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","commit","inventory","inventory-sha256","registry","registry-sha256","output"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--fallback")
    p.add_argument("--fallback-sha256")
    p.add_argument("--confirm-live",action="store_true")
    args=p.parse_args()
    source=q.admit_source(args.root,args.commit)
    require(Path(__file__).resolve().is_relative_to(Path(args.root).resolve()/"scripts"),
            "Wrong preparation module import")
    require(Path(q.__file__).resolve().is_relative_to(Path(args.root).resolve()/"scripts"),
            "Wrong qualification module import")
    inventory=q.stable_read(args.inventory,args.inventory_sha256)
    require(bool(args.fallback)==bool(args.fallback_sha256),"Fallback path and digest must be paired")
    fallback=q.stable_read(args.fallback,args.fallback_sha256) if args.fallback else None
    require(is_sha(args.registry_sha256) and sha_file(args.registry)==args.registry_sha256,"Frozen registry drift")
    root=q.private_dir(args.output)
    write_new(root/"preparation-source.json",{
        "source":source,"inventory_sha256":args.inventory_sha256,"fallback_sha256":args.fallback_sha256})
    try:
        assemble(inventory,args.inventory_sha256,fallback,root,args.registry,args.registry_sha256,
                 confirm_live=args.confirm_live)
    except BaseException as exc:
        write_new(root/"preparation-failure.json",{"type":type(exc).__name__,
                  "reservations":{lang:{"asr_reserved":(root/lang/"preparation-intent.json").exists(),
                                       "mt_reserved":(root/lang/"mt-intent.json").exists()}
                                  for lang in ("zh","ja")}})
        raise


if __name__=="__main__":
    main()
