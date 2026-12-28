"""Cross-worktree disabled-path parity using identical deterministic synthetic replies.

Execute this same file with the baseline or candidate on PYTHONPATH. No
model, endpoint, reference subtitle, or original media is accessed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

from nvidia_transcribe import review_execution as ex, translation_review as review
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from scripts.qualify_comparator_controls import fixture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source-root","expected-commit","output-dir"):
        p.add_argument("--"+arg,required=True)
    a=p.parse_args()
    source=Path(a.source_root).resolve()
    assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==a.expected_commit
    assert all(Path(m.__file__).resolve().is_relative_to(source/"src") for m in (ex,review))
    out=Path(a.output_dir)
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    rows,proposals=fixture()
    requests=[]
    class Controlled:
        def complete(self,**kw):
            requests.append(deepcopy(kw))
            payload=json.loads(kw["messages"][-1]["content"])
            if "target_utterances" in payload:
                result={"reviews":[proposals[t["utterance_id"]] for t in payload["target_utterances"]]}
            else:
                aliases,_,_=ex.comparison_ownership(payload,kw["response_format"]["schema"])
                result={"decisions":{k:{"reason":"Deterministic fixture response.","findings":[{
                    "dimension":"meaning","criterion":"fixture relation","source_basis":"synthetic source",
                    "materiality":"consequential",
                    "original":"deficient" if v=="event-00002" else "supported",
                    "proposal":"supported"}]} for k,v in aliases.items()}}
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(result)}}]}
    cfg=review.TranslationReviewConfig(profile="balanced",wire_protocol="ninfer_messages",
        max_evidence_requests_per_batch=0,
        semantic_processing=SemanticProcessingConfig(proposal=StageInference("xhigh", 2048, 8192), comparison=StageInference("xhigh", 2048, 8192)))
    checkpoint=out/"review.checkpoint.json"
    selected,report=review.review_translated_utterances(rows,source_language="fr",config=cfg,
        text_client=Controlled(),checkpoint_path=checkpoint,resume=False)
    assert report["status"]=="completed"
    assert len(requests)>=2
    for name,value in (("requests.json",requests),("selected.json",selected)):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True),encoding="utf-8")
    before=checkpoint.read_bytes()
    class NoCalls:
        def complete(self,**kw):
            raise AssertionError("Disabled resume invoked inference")
    resumed,resume_report=review.review_translated_utterances(rows,source_language="fr",config=cfg,
        text_client=NoCalls(),checkpoint_path=checkpoint,resume=True)
    assert resumed==selected and resume_report["api_calls"]==0 and checkpoint.read_bytes()==before
    contract={"source":{"path":"synthetic.wav","duration_s":40.0},"source_language":"fr",
              "utterances":selected,"translation_review":report}
    rendered=render_subtitles(contract,output_dir=out/"render",episode_stem="control",
                              config=SubtitleConfig(ass_layout="standard"))
    for fmt in ("srt","ass"):
        shutil.copyfile(rendered["outputs"][fmt],out/("rendered."+fmt))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
