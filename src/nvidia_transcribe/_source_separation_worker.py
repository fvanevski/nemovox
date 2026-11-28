"""Experimental local MossFormer2 separation worker; no production admission.

Use the installed ClearVoice architecture with a strictly loaded local state
dict. Never call its high-level loader (which may download or tolerate missing
weights). The caller owns resource admission, crop binding and qualification.
"""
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


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def checkpoint_file(root):
    root=Path(root).resolve(strict=True)
    pointer=root/"last_best_checkpoint"
    lines=pointer.read_text(encoding="utf-8").splitlines()
    if len(lines)!=1 or not lines[0].strip():
        raise ValueError("Expected one local separation checkpoint pointer")
    name=lines[0].strip()
    if Path(name).name!=name or name in (".",".."):
        raise ValueError("Invalid local separation checkpoint filename")
    path=root/name
    if not path.is_file():
        raise ValueError("Separation checkpoint file unavailable")
    return path


def identity(root):
    spec=importlib.util.find_spec("clearvoice")
    if spec is None or spec.origin is None:
        raise ValueError("Installed ClearVoice inference architecture unavailable")
    code=Path(spec.origin).parent
    checkpoint=checkpoint_file(root)
    return {"python":sys.version,"executable":str(Path(sys.executable).resolve()),
            "packages":sorted((d.metadata["Name"],d.version) for d in
                               importlib.metadata.distributions() if d.metadata.get("Name")),
            "code":{p.relative_to(code).as_posix():sha(p) for p in sorted(code.rglob("*"))
                     if p.is_file() and p.suffix in (".py",".yaml",".yml",".json")},
            "checkpoint_pointer_sha256":sha(Path(root)/"last_best_checkpoint"),
            "checkpoint_name":checkpoint.name,"checkpoint_sha256":sha(checkpoint),
            "worker_sha256":sha(__file__)}


def load_model(root,device):
    import torch
    from clearvoice.network_wrapper import network_wrapper
    from clearvoice.models.mossformer2_ss.mossformer2 import MossFormer2_SS_16K
    loader=network_wrapper()
    loader.model_name="MossFormer2_SS_16K"
    loader.load_args_ss()
    args=loader.args
    args.task="speech_separation"
    args.network="MossFormer2_SS_16K"
    args.checkpoint_dir=str(root)
    args.use_cuda=int(device=="cuda:0")
    if args.sampling_rate!=RATE or args.num_spks!=2:
        raise ValueError("Unexpected installed MossFormer2 separation architecture")
    model=MossFormer2_SS_16K(args).model
    obj=torch.load(checkpoint_file(root),map_location="cpu",weights_only=True)
    state=obj.get("model",obj)
    if not isinstance(state,dict):
        raise ValueError("Unsupported separation checkpoint state dict")
    expected=set(model.state_dict())
    if set(state)!=expected and all(k.startswith("module.") for k in state):
        state={k.removeprefix("module."):v for k,v in state.items()}
    # No missing/shape-mismatched weights, no random-initialization fallback.
    model.load_state_dict(state,strict=True)
    model=model.to(torch.device(device)).eval()
    if any(str(p.device)!=device for p in model.parameters()):
        raise ValueError("Separation model device mismatch")
    return model


def separate(model,path,out,device):
    import numpy as np
    import torch
    with wave.open(str(path),"rb") as f:
        if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,RATE,"NONE"):
            raise ValueError("Expected mono PCM16 16 kHz")
        n=f.getnframes()
        if not RATE<=n<=24*RATE:
            raise ValueError("Separation trial crop must be 1..24 seconds")
        data=f.readframes(n)
    if len(data)!=2*n:
        raise ValueError("Truncated separation input")
    signal=np.frombuffer(data,dtype="<i2").astype(np.float32)/32768.
    with torch.inference_mode():
        result=model(torch.from_numpy(signal[None,:]).to(device))
    if not isinstance(result,(list,tuple)) or len(result)!=2:
        raise ValueError("Expected two separator output streams")
    stems=[]
    for value in result:
        a=value.detach().float().cpu().numpy()
        if a.ndim!=2 or a.shape[0]!=1 or not n<=a.shape[1]<=n+1024:
            raise ValueError("Unexpected separation sample geometry")
        a=a[0,:n]
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite separated signal")
        stems.append(a)
    # One common scale preserves relative channel strength. Never normalize a
    # near-silent output to the same RMS as the dominant speaker.
    peak=max(float(np.max(np.abs(a))) for a in stems)
    scale=min(1.,.999/max(peak,1e-12))
    rows=[]
    for i,a in enumerate(stems):
        target=out/f"stem-{i}.wav"
        pcm=np.rint(np.clip(a*scale,-1.,.999969)*32768).astype("<i2")
        with wave.open(str(target),"wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(pcm.tobytes())
        rows.append({"id":f"stem-{i}","name":target.name,"sha256":sha(target),
                     "samples":n,"rms":float(np.sqrt(np.mean(a*a))),
                     "peak":float(np.max(np.abs(a)))})
    return {"input_sha256":sha(path),"samples":n,"device":device,"shared_scale":scale,
            "input_rms":float(np.sqrt(np.mean(signal*signal))),"stems":rows,
            "identity_scope":"crop_local_unverified","clock_status":"sample_count_preserved_not_alignment_proof"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--identity",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    p.add_argument("--input")
    p.add_argument("--output-dir")
    a=p.parse_args()
    if a.identity:
        print(json.dumps(identity(a.checkpoint),sort_keys=True))
        return
    if not a.input or not a.output_dir:
        p.error("input/output-dir required")
    import torch
    if a.device=="cpu":
        if torch.cuda.is_available():
            raise ValueError("CPU separator must have CUDA masked")
        torch.set_num_threads(min(8,os.cpu_count() or 1))
    elif not torch.cuda.is_available():
        raise ValueError("Configured CUDA separator unavailable; no CPU fallback")
    root=Path(a.checkpoint).resolve(strict=True)
    before=identity(root)
    model=load_model(root,a.device)
    inputs=json.loads(Path(a.input).read_text(encoding="utf-8"))
    if not isinstance(inputs,list) or not 1<=len(inputs)<=4:
        raise ValueError("Expected 1..4 bounded separation crops")
    out=Path(a.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    receipts={}
    for item in inputs:
        cid=item["id"]
        if not isinstance(cid,str) or Path(cid).name!=cid or cid in (".","..") or cid in receipts:
            raise ValueError("Invalid separation case ID")
        case=out/cid
        case.mkdir(exist_ok=True)
        rows=separate(model,Path(item["path"]),case,a.device)
        receipts[cid]=rows
    if identity(root)!=before:
        raise ValueError("Separator checkpoint/runtime changed")
    (out/"separation.json").write_text(json.dumps({"identity":before,"cases":receipts},
                                  ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
