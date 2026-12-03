"""A4 bounded independent acoustic diagnostics. No reference or candidate policy input."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import time
import wave

SCHEMA="nemovox-passage-audio/v1"
# Fixed development-exposed contrasts by native ID, NOT reference cue times.
WINDOWS={
    "c01":[("call",61,63),("lyric_a",325,329),("lyric_b",330,334),
           ("lyric_c",335,340),("lyric_d",341,346),("ordinary",100,105)],
    "c02":[("repeat_a",12,19),("repeat_b",20,27),("edge",391,393),
           ("mixed",432,433),("ordinary",100,105)],
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path,value):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def extract(wav,recording,case,output):
    """Sample-exact crops from already authenticated isolated PCM, no references."""
    wav,output=Path(wav),Path(output)
    rec=read(recording)
    if sha(wav)!=rec["source"]["content_sha256"]:
        raise ValueError("Wrong isolated audio")
    rows={r["id"]:r for r in rec["utterances"]}
    output.mkdir(mode=0o700)
    windows=[]
    with wave.open(str(wav),"rb") as f:
        rate=f.getframerate()
        if (rate,f.getnchannels(),f.getsampwidth())!=(16000,1,2):
            raise ValueError("Unexpected PCM")
        for name,lo,hi in WINDOWS[case]:
            ids=[f"event-{i:05d}" for i in range(lo,hi+1)]
            group=[rows[i] for i in ids]
            if any(r["source_start"] is None for r in group):
                raise ValueError("Predeclared window lacks timing")
            start=max(0,math.floor((min(r["source_start"] for r in group)-.5)*rate))
            end=min(f.getnframes(),math.ceil((max(r["source_end"] for r in group)+.5)*rate))
            if not 0<end-start<=45*rate:
                raise ValueError("Predeclared window outside bounded duration")
            f.setpos(start)
            payload=f.readframes(end-start)
            target=output/(name+".wav")
            with wave.open(str(target),"wb") as w:
                w.setparams((1,2,rate,0,"NONE","not compressed"))
                w.writeframes(payload)
            windows.append({"id":name,"owners":ids,"start_sample":start,"end_sample":end,"rate":rate,
                            "file":target.name,"sha256":sha(target),"pcm_sha256":hashlib.sha256(payload).hexdigest()})
    write(output/"plan.json",{"schema":SCHEMA,"case_id":case,"recording_sha256":sha(recording),
          "parent_audio_sha256":sha(wav),"language":rec["source_language"],"windows":windows})
    print(sha(output/"plan.json"))


def verify(root,digest):
    root=Path(root)
    path=root/"plan.json"
    if sha(path)!=digest:
        raise ValueError("Window plan changed")
    doc=read(path)
    if doc["schema"]!=SCHEMA:
        raise ValueError("Wrong window plan")
    for w in doc["windows"]:
        if sha(root/w["file"])!=w["sha256"]:
            raise ValueError("Window bytes changed")
    return doc


def recurrence(root,digest,output):
    """Waveform recurrence contrast, not source separation or absence of speech."""
    import numpy as np
    root=Path(root)
    plan=verify(root,digest)
    if plan["case_id"]!="c02":
        raise ValueError("Only predeclared recurrence case")
    by_id={w["id"]:w for w in plan["windows"]}
    def data(name):
        with wave.open(str(root/by_id[name]["file"]),"rb") as f:
            return np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float64)
    def compare(x,y):
        # Find a bounded common lag by normalized correlation of 8s anchors.
        # Compare same lag in the remaining audio, not per-block optimized lags.
        rate=16000
        n=min(len(x),len(y))
        if n<4*rate:
            raise ValueError("Insufficient overlap")
        anchor=min(8*rate,n-2*rate)
        maxlag=int(.4*rate)
        s=maxlag
        xx=x[s:s+anchor].copy()
        xx-=xx.mean()
        yy=y[:s+anchor+maxlag]
        size=1<<(len(yy)+len(xx)-2).bit_length()
        corr=np.fft.irfft(np.fft.rfft(yy,size)*np.conj(np.fft.rfft(xx,size)),size)[:2*maxlag+1]
        energy=np.r_[0,np.cumsum(yy*yy)]
        total=np.r_[0,np.cumsum(yy)]
        i=np.arange(2*maxlag+1)
        norm=np.sqrt(np.maximum(0,energy[i+anchor]-energy[i]-(total[i+anchor]-total[i])**2/anchor)*np.dot(xx,xx))
        if not np.any(norm>0):
            return {"status":"unresolved_zero_energy"}
        scores=np.divide(corr,norm,out=np.full_like(corr,-2.),where=norm>0)
        lag=int(np.argmax(scores))-maxlag
        a=max(0,-lag)
        b=max(0,lag)
        length=min(len(x)-a,len(y)-b)
        def metric(u,v):
            u=u-u.mean();v=v-v.mean()
            norm=np.linalg.norm(u)*np.linalg.norm(v)
            rho=float(np.dot(u,v)/norm) if norm else None
            gain=float(np.dot(u,v)/np.dot(u,u)) if np.dot(u,u) else None
            residual=float(np.linalg.norm(v-gain*u)/np.linalg.norm(v)) if gain is not None and np.linalg.norm(v) else None
            return {"correlation":rho,"gain":gain,"relative_residual":residual}
        blocks=[{"offset_s":k/rate,"lag_fit_anchor":k<s+anchor,
                 **metric(x[a+k:a+k+rate],y[b+k:b+k+rate])}
                for k in range(0,length-rate+1,rate)]
        return {"lag_s":lag/rate,"anchor_correlation":float(scores[lag+maxlag]),
                "compared_s":length/rate,"full":metric(x[a:a+length],y[b:b+length]),"one_second_blocks":blocks}
    x=data("repeat_a"); y=data("repeat_b")
    report={"schema":SCHEMA,"plan_sha256":digest,"numpy_version":np.__version__,
            "repeat":compare(x,y),"positive_identity":compare(x,x),
            "unrelated_dialogue_control":compare(x,data("ordinary")),
            "note":"Lag-fit and residuals are waveform similarity only; a match does not establish song-only or absence of overlaid dialogue; nonmatch does not disprove recurrent music."}
    write(output,report)


def alternate(root,digest,checkpoint,output):
    # Run only in an already installed, independent local faster-whisper
    # environment. No prompts, no previous-window conditioning, no VAD.
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    from faster_whisper import WhisperModel
    import faster_whisper, ctranslate2
    root=Path(root)
    plan=verify(root,digest)
    checkpoint=Path(checkpoint).resolve(strict=True)
    assets={x.name:{"sha256":sha(x),"bytes":x.stat().st_size}
            for x in sorted(checkpoint.iterdir()) if x.is_file() and not x.name.startswith(".")}
    if not {"model.bin","config.json"}<=set(assets):
        raise ValueError("Incomplete existing independent checkpoint")
    started=time.perf_counter()
    model=WhisperModel(str(checkpoint),device="cpu",compute_type="int8",cpu_threads=8,local_files_only=True)
    load=time.perf_counter()-started
    outcomes=[]
    for w in plan["windows"]:
        t=time.perf_counter()
        try:
            segments,info=model.transcribe(str(root/w["file"]),language=plan["language"],
                 task="transcribe",beam_size=5,condition_on_previous_text=False,vad_filter=False,
                 word_timestamps=False,temperature=0.)
            rows=[{"start":s.start,"end":s.end,"text":s.text,"avg_logprob":s.avg_logprob,
                   "no_speech_prob":s.no_speech_prob,"compression_ratio":s.compression_ratio} for s in segments]
            outcomes.append({"window":w["id"],"audio_sha256":w["sha256"],"status":"executed",
                             "language":info.language,"segments":rows,"wall_s":time.perf_counter()-t})
        except (RuntimeError,ValueError,OSError) as e:
            outcomes.append({"window":w["id"],"audio_sha256":w["sha256"],"status":"error",
                             "error":repr(e),"wall_s":time.perf_counter()-t})
    write(output,{"schema":SCHEMA,"plan_sha256":digest,"checkpoint":str(checkpoint),"assets":assets,
                  "runtime":{"faster_whisper":md.version("faster-whisper"),"faster_whisper_origin":faster_whisper.__file__,
                             "ctranslate2":md.version("ctranslate2"),"ctranslate2_origin":ctranslate2.__file__},
                  "device":"cpu","compute_type":"int8","load_s":load,"wall_s":time.perf_counter()-started,
                  "outcomes":outcomes,"note":"Independent lexical recognition, NOT qualified modality or semantic truth."})


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("extract")
    for k in ("wav","recording","case","output"):
        q.add_argument("--"+k,required=True)
    for action in ("recurrence","alternate"):
        q=sub.add_parser(action)
        for k in ("packet","plan-sha256","output"):
            q.add_argument("--"+k,required=True)
        if action=="alternate":
            q.add_argument("--checkpoint",required=True)
    x=p.parse_args()
    if x.action=="extract":
        extract(x.wav,x.recording,x.case,x.output)
    elif x.action=="recurrence":
        recurrence(x.packet,x.plan_sha256,x.output)
    else:
        alternate(x.packet,x.plan_sha256,x.checkpoint,x.output)


if __name__=="__main__":
    main()
