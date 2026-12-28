"""Bounded canonical native review smoke, not a research campaign or quality estimator."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
import wave

from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.review_uncertainty import bind_review_uncertainty
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.connected_units import validate_selected_units
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from scripts.semantic_evidence import admit_source
from scripts.native_cost_receipt import cost_receipt
from scripts.reference_qc import write_new, sha_file

CONFIG="edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d"
RUNTIME="0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598"
MAX_CALLS=24
MAX_WALL=900
MAX_WORK=200000
STAGE={"effort":"xhigh","thinking_budget":2048,"max_tokens":8192}
MODES={
    "ordinary":{},
    "global":{"narrative_context":"global","staged_selection":True,"comparison_context":"source"},
    "progressive_reconciled":{"narrative_context":"progressive","narrative_reconcile":True,
        "staged_selection":True,"comparison_context":"source","continuity_smoothing":True},
}
# Authored synthetic inputs, not purported ASR observations from the silence
# file. The media hash authenticates the fixture artifact, not linguistic truth.
DIALOGUE=[
    ("La clé est sous le tapis.", "The key is on the mat."),
    ("Ne l'ouvrez surtout pas avant midi.", "Do not open it before noon."),
    ("La boîte rouge, je veux dire.", "I mean the red box."),
    ("Nous partirons demain.", "We leave for Northport tomorrow."),
    ("La destination n'est pas encore décidée.", "The destination hasn't been decided yet."),
    ("Il n'est jamais revenu.", "He never came back."),
]
IMMUTABLE=("id","source_text","source_start","source_end","speaker_id",
           "machine_translated_text","timestamp_provenance","review_source_uncertainty")


def require(condition,message):
    if not condition:
        raise ValueError(message)


def fixture(root):
    path=root/"synthetic.wav"
    with wave.open(str(path),"wb") as w:
        w.setparams((1,2,8000,0,"NONE","not compressed"))
        w.writeframes(b"\0"*8000*2*40)
    rows=[]
    for i,(source,primary) in enumerate(DIALOGUE):
        rows.append({"id":f"event-{i:05d}","source_text":source,"speaker_id":"S01",
            "source_start":float(1+i*6),"source_end":float(5+i*6),
            "translated_text":primary,"machine_translated_text":primary,
            "timestamp_provenance":{"backend":"moss_events","native_event_index":i,
                                    "timing_status":"observed_segment"}})
    rows[3]["source_quality_status"]="unresolved_wording"
    rows=bind_review_uncertainty(rows,{"schema":"nemovox-current-source-quality/v1"})
    return rows,{"path":str(path),"duration_s":40.,"content_sha256":sha_file(path)}


class Bounded:
    def __init__(self,client,ledger):
        self.client=client;self.ledger=ledger
    def __getattr__(self,name):
        return getattr(self.client,name)
    def complete(self,**kwargs):
        terminal=[r for e in self.ledger for r in e.get("receipts",[])]
        # Reserve every possible native attempt before entering the call.
        used=sum(e["reservation"] for e in self.ledger)
        reserve=1+int(kwargs.get("retry_max_tokens") is not None)
        require(used+reserve<=MAX_CALLS,"Smoke physical request reservation exhausted")
        require(sum(r["wall_s"] for r in terminal)<MAX_WALL and
                sum(r["uncached_prompt_tokens"]+r["output_tokens"] for r in terminal)<MAX_WORK,
                "Smoke native cost stop")
        event={"reservation":reserve,"request_sha256":digest(kwargs),"status":"pending"}
        self.ledger.append(event)
        try:
            response=self.client.complete(**kwargs)
            receipts=response["_client_request_diagnostics"]["completion_attempts"]
            require(1<=len(receipts)<=reserve,"Native request denominator mismatch")
            event.update(status="terminal",receipts=[cost_receipt(r) for r in receipts],
                         response_sha256=digest(response))
            return response
        except BaseException:
            event["status"]="failed_or_unverified"
            raise


def run(args):
    os.umask(0o077)
    source=admit_source(args.source_root,args.expected_commit)
    require(sha_file(args.model_resources)==CONFIG,"Model resource configuration drift")
    resource=load_model_resources(args.model_resources).resolve("translation_review")
    require(resource.adapter=="ninfer_qwen4","Wrong native review resource")
    root=Path(args.output_dir);root.mkdir(mode=0o700,parents=False,exist_ok=False)
    rows,media=fixture(root)
    write_new(root/"admission.json",{"source":source,"fixture_sha256":digest(rows),
        "media_sha256":media["content_sha256"],"modes":MODES,"max_calls":MAX_CALLS,
        "max_wall_s":MAX_WALL,"max_work":MAX_WORK,"fixture_kind":"authored_not_acquired_asr"})
    ledger=[];projection={}
    try:
        for name,controls in MODES.items():
            directory=root/name;directory.mkdir(mode=0o700)
            ckpt=directory/"review.json"
            cfg=TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
                max_evidence_requests_per_batch=0,semantic_processing=SemanticProcessingConfig.from_mapping(
                    {"proposal":STAGE,"comparison":STAGE,**controls}))
            with managed_text_client(ModelLifecycle(),resource,timeout_s=900.,
                    reasoning_effort="xhigh",wire_protocol="ninfer_messages") as native:
                require(native.execution_fingerprint==RUNTIME,"Runtime fingerprint drift")
                fingerprint=native.execution_fingerprint
                runtime=deepcopy(native.execution_receipt)
                write_new(directory/"runtime.json",{"fingerprint":fingerprint,"receipt":runtime})
                selected,report=review_translated_utterances(deepcopy(rows),source_language="fr",config=cfg,
                    text_client=Bounded(native,ledger),checkpoint_path=ckpt,resume=False,
                    recording_media_sha256=media["content_sha256"])
            require(report["status"]=="completed" and not report["errors"],"Incomplete canonical review")
            require(all(all(before.get(k)==after.get(k) for k in IMMUTABLE)
                for before,after in zip(rows,selected,strict=True)),"Source/primary lineage changed")
            validate_selected_units(selected,require_complete=True)
            contract={"source":media,"source_language":"fr","utterances":selected,"translation_review":report}
            before=ckpt.read_bytes()
            replay=replay_comparisons(contract,json.loads(before))
            class NoInference:
                execution_fingerprint=fingerprint
                execution_receipt=runtime
                def complete(self,**kwargs):
                    raise AssertionError("Offline replay attempted inference")
            again,rep=review_translated_utterances(deepcopy(rows),source_language="fr",config=cfg,
                text_client=NoInference(),checkpoint_path=ckpt,resume=True,
                recording_media_sha256=media["content_sha256"])
            require(again==selected and rep["api_calls"]==0 and ckpt.read_bytes()==before,
                    "Exact continuation mismatch")
            rendered=render_subtitles(contract,output_dir=directory/"render",episode_stem="synthetic",
                                      config=SubtitleConfig(ass_layout="standard"))
            outputs={fmt:{"sha256":sha_file(rendered["outputs"][fmt]),
                          "text":Path(rendered["outputs"][fmt]).read_text()} for fmt in ("srt","ass")}
            # Entire checkpoint and report stay host-private; export only
            # authored synthetic rows, adjudications and bounded stage content.
            doc=json.loads(before)
            catalog=(doc.get("narrative_catalog") or {}).get("record",{}).get("catalog")
            smoother=(doc.get("continuity_smoothing") or {}).get("record",{}).get("outcomes")
            comparison=[{"owner":d["owner"],"atomic":d["atomic"],"choice":d["replayed_choice"],
                         "findings":d["findings"],"reason":d["reason"],"allocation":d["allocation"],
                         **({"preference":d["preference"]} if "preference" in d else {})}
                        for d in replay["decisions"]]
            projection[name]={"controls":controls,"selected":selected,"catalog":catalog,
                "smoothing":smoother,"comparison":comparison,"outputs":outputs,
                "checkpoint_sha256":hashlib.sha256(before).hexdigest(),
                "summary":{k:report[k] for k in ("status","api_calls","changed","reviewed",
                    "native_semantic_policy","polarity_nominations","uncertainty_nominations",
                    "narrative_catalog","continuity_smoothing") if k in report},
                "offline_replay":{"api_calls":rep["api_calls"],"equal":True}}
            write_new(directory/"projection.json",projection[name])
    finally:
        write_new(root/"native-cost.json",{"entries":ledger,"max_calls":MAX_CALLS,
            "max_wall_s":MAX_WALL,"max_work":MAX_WORK})
        write_new(root/"smoke-projection.json",{"completed_modes":projection,
            "fixture_sha256":digest(rows),"media_sha256":media["content_sha256"],
            "scope":"synthetic_canonical_review_and_render_not_representative_quality_or_full_asr"})
    require(set(projection)==set(MODES),"Missing mode")
    print(json.dumps({"status":"COMPLETE_FOR_CENTRAL_REVIEW","modes":list(projection),
        "reserved":sum(e["reservation"] for e in ledger),
        "actual":sum(len(e.get("receipts",[])) for e in ledger)}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source-root","expected-commit","model-resources","output-dir"):
        p.add_argument("--"+arg,required=True)
    p.add_argument("--confirm-live",action="store_true",required=True)
    run(p.parse_args())

if __name__=="__main__":
    main()
