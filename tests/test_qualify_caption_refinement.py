"""Deterministic qualification cache relocation; no model execution."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from nvidia_transcribe import moss_recording as moss
from scripts import qualify_caption_refinement as q
from test_moss_recording import generation


def test_relocation_preserves_actual_raw_generation_and_exact_identity(tmp_path,monkeypatch):
    root=tmp_path/"source-recovery"
    crop="crop-0123456789abcdef"
    prior=root/"retained-0-auto-old"/crop/"recognition"
    prior.mkdir(parents=True)
    current=root/"new"/crop
    current.mkdir(parents=True)
    media_path=current/"crop.wav"
    media_path.write_bytes(b"same parent PCM crop")
    old_source={"path":"/prior/crop.wav","duration_s":30.,"content_sha256":q.sha(media_path)}
    new_source={**old_source,"path":str(media_path)}
    info=SimpleNamespace(path=str(media_path),duration_s=30.,to_dict=lambda:{
        k:v for k,v in new_source.items() if k!="content_sha256"})
    monkeypatch.setattr(q,"probe_media",lambda *a,**kw:info)
    monkeypatch.setattr(moss,"probe_media",lambda *a,**kw:info)
    identity={"model":"fixture"}
    monkeypatch.setattr(moss,"_resource_identity",lambda r:identity)
    raw=generation("[1][S01]Hello[2]",120)
    old=moss.build_native_recording(old_source,"en",identity,raw,30.,"pcm",supplementary=True)
    moss._atomic(prior/"native-dialogue.raw.json",moss._encode(raw))
    moss._atomic(prior/"recording.contract.json",moss._encode(old))
    manifest={"key":{"schema":moss.SCHEMA,"media_sha256":q.sha(media_path),"stream":0,
                     "language":"en","resource":identity,"geometry":"whole_recording",
                     "observation_policy":"nemovox-supplementary-moss/v1"},
              "recording_sha256":q.sha(prior/"recording.contract.json"),
              "generation_file_sha256":q.sha(prior/"native-dialogue.raw.json"),
              "decoded_duration_s":30.,"audio_sha256":"pcm"}
    moss._atomic(prior/"manifest.json",moss._encode(manifest))
    before={p.name:q.sha(p) for p in prior.iterdir()}
    out=current/"recognition"
    def forbidden(**kw):
        raise AssertionError("No fresh MOSS lease is allowed")
    opts={"output_dir":out,"resource":SimpleNamespace(adapter="moss_events"),
          "lifecycle":SimpleNamespace(worker=forbidden),"source_language":"en","supplementary":True}
    provenance=q.seed_supplementary(media_path,opts)
    assert provenance["generation_file_sha256"]==before["native-dialogue.raw.json"]
    assert q.sha(out/"native-dialogue.raw.json")==before["native-dialogue.raw.json"]
    result=moss.process_moss_media(media_path,**opts)
    assert result["resume"]=="reused"
    assert result["contract"]["source"]==new_source
    assert result["contract"]["utterances"]==old["utterances"]
    assert before=={p.name:q.sha(p) for p in prior.iterdir()}
    other=root/"other"/crop/"recognition"
    media_path.write_bytes(b"changed crop")
    with pytest.raises(ValueError,match="crop bytes changed"):
        q.seed_supplementary(media_path,{**opts,"output_dir":other})
    assert not other.exists()
