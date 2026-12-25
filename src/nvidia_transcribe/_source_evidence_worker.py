"""Isolated CPU source-evidence worker. No media container or subtitle input."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import wave

RATE=16000
PACKAGES={"pyannote_powerset":"pyannote.audio","wespeaker_embedding":"pyannote.audio",
          "whisper_challenger":"faster_whisper"}


def identity(adapter):
    module = PACKAGES[adapter]
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        raise RuntimeError("Configured acoustic package is unavailable")
    root = Path(spec.origin).parent
    return {"python":sys.version,"executable":str(Path(sys.executable).resolve()),
            "packages":sorted((d.metadata["Name"],d.version) for d in
                              importlib.metadata.distributions() if d.metadata.get("Name")),
            "code":{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(root.rglob("*.py"))}}


def read_pcm(path):
    import numpy as np
    with wave.open(str(path),"rb") as f:
        if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,RATE,"NONE"):
            raise ValueError("Expected exact mono PCM16")
        data=f.readframes(f.getnframes())
    return np.frombuffer(data,dtype="<i2").astype(np.float32)/32768.


def powerset(path, checkpoint, *, device="cpu"):
    import numpy as np
    import torch
    from pyannote.audio import Model, Inference
    from pyannote.audio.utils.powerset import Powerset
    if device == "cuda:0":
        # Verified RTX 5090 optimal config: FP32 (allow_tf32=False preserves CPU
        # parity within 7.5e-5; BF16 autocast diverges) with batch_size=128.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch_device = torch.device("cuda:0")
        batch_size = 128
    elif device == "cpu":
        torch.set_num_threads(min(8,os.cpu_count() or 1))
        torch_device = torch.device("cpu")
        batch_size = 8
    else:
        raise ValueError(f"Unsupported pyannote powerset device: {device!r}")
    model=Model.from_pretrained(str(checkpoint)).to(torch_device).eval()
    spec=model.specifications
    if not spec.powerset or len(spec.classes)!=3 or spec.powerset_max_classes!=2:
        raise ValueError("Expected community-1 three-speaker powerset segmentation")
    mapping=Powerset(len(spec.classes),spec.powerset_max_classes).mapping.cpu().numpy()
    is_overlap=mapping.sum(axis=1)>=2
    # Do not aggregate permutation-dependent class labels across chunks.
    # Collapse to permutation-invariant overlap probability first; assign each
    # frame to the nearest chunk centre to avoid double counting borders.
    pcm=read_pcm(path)
    seconds=len(pcm)/RATE
    step=float(spec.duration)/2
    runner=Inference(model,window="sliding",step=step,batch_size=batch_size,
                     skip_conversion=True,skip_aggregation=True,device=torch_device)
    with torch.inference_mode():
        result=runner({"waveform":torch.from_numpy(pcm[None,:]),"sample_rate":RATE})
    data=np.asarray(result.data)
    if data.ndim!=3 or data.shape[-1]!=len(mapping) or not np.isfinite(data).all():
        raise ValueError("Unexpected raw powerset scores")
    if np.all(data>=0) and np.allclose(data.sum(axis=-1),1,atol=1e-3):
        prob=data
    else:
        prob=np.exp(data)
        if not np.allclose(prob.sum(axis=-1),1,atol=1e-3):
            raise ValueError("Powerset scores are neither probabilities nor log probabilities")
    frames=model.receptive_field
    hits=[]
    max_p=0.
    for i,chunk in enumerate(prob):
        start=float(result.sliding_window[i].start)
        left=0 if i==0 else start+(float(spec.duration)-step)/2
        right=seconds if i==len(prob)-1 else start+(float(spec.duration)+step)/2
        for j,row in enumerate(chunk):
            f=frames[j]
            center=start+(f.start+f.end)/2
            if not left<=center<right or not 0<=center<seconds:
                continue
            p=float(row[is_overlap].sum())
            max_p=max(max_p,p)
            if p>=.5 and bool(is_overlap[int(row.argmax())]):
                lo=max(0.,center-float(frames.step)/2)
                hi=min(seconds,center+float(frames.step)/2)
                if hi>lo:
                    if hits and lo<=hits[-1][1]+.000001:
                        hits[-1][1]=max(hi,hits[-1][1])
                    else:
                        hits.append([lo,hi])
    return {"duration_s":round(seconds,6),"intervals":hits,"max_overlap_probability":max_p,
            "frame_step_s":float(frames.step),"chunk_duration_s":float(spec.duration),
            "chunk_step_s":step,"threshold":.5,"power_classes":mapping.tolist()}


def whisper(items, checkpoint, language, *, device="cpu"):
    from faster_whisper import WhisperModel
    if device == "cuda:0":
        model=WhisperModel(str(checkpoint),device="cuda",device_index=0,compute_type="float16",
                           local_files_only=True)
    elif device == "cpu":
        model=WhisperModel(str(checkpoint),device="cpu",compute_type="int8",
                           cpu_threads=min(8,os.cpu_count() or 1),local_files_only=True)
    else:
        raise ValueError(f"Unsupported Whisper challenger device: {device!r}")
    result={}
    for item in items:
        pcm=read_pcm(item["path"])
        segments,info=model.transcribe(pcm,language=language,beam_size=1,temperature=0.,
                   condition_on_previous_text=False,vad_filter=False,word_timestamps=False)
        result[item["id"]]={"language":info.language,"duration_s":round(len(pcm)/RATE,6),
             "segments":[{"id":str(s.id),"source_text":s.text.strip(),"source_start":float(s.start),
                          "source_end":float(s.end),"avg_logprob":float(s.avg_logprob),
                          "no_speech_prob":float(s.no_speech_prob)} for s in segments]}
    return result


def voice(items,checkpoint):
    import numpy as np
    import torch
    from pyannote.audio import Model, Inference
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    model=Model.from_pretrained(str(checkpoint)).to(torch.device("cpu")).eval()
    runner=Inference(model,window="whole",device=torch.device("cpu"))
    result={}
    with torch.inference_mode():
        for item in items:
            pcm=read_pcm(item["path"])
            vector=np.asarray(runner({"waveform":torch.from_numpy(pcm[None,:]),"sample_rate":RATE})).reshape(-1)
            if not np.isfinite(vector).all() or not vector.size:
                raise ValueError("Invalid embedding")
            result[item["id"]]=vector.tolist()
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--adapter",required=True,choices=PACKAGES)
    p.add_argument("--device",default="cpu",choices=("cpu","cuda:0"))
    p.add_argument("--identity",action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--input")
    p.add_argument("--output")
    a=p.parse_args()
    if a.identity:
        print(json.dumps(identity(a.adapter),sort_keys=True))
        return
    if not all((a.checkpoint,a.input,a.output)):
        p.error("checkpoint/input/output required")
    if a.adapter not in {"whisper_challenger", "pyannote_powerset"} and a.device != "cpu":
        p.error(f"{a.adapter} requires --device cpu")
    checkpoint=Path(a.checkpoint).resolve(strict=True)
    inputs=json.loads(Path(a.input).read_text())
    if a.adapter=="pyannote_powerset":
        output=powerset(inputs["audio"],checkpoint,device=a.device)
    elif a.adapter=="whisper_challenger":
        output=whisper(inputs["items"],checkpoint,inputs["language"],device=a.device)
    else:
        output=voice(inputs["items"],checkpoint)
    Path(a.output).write_text(json.dumps({"device":a.device,"result":output},allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
