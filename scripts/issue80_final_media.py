"""Frozen synthetic media construction and one native ASR/MT preparation per clip.
No old experiment import. Constructed speech intent is not verified listening truth.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import wave

from scripts.reference_qc import require
from nvidia_transcribe.semantic_processing import unique_object

SEGMENT_S=8
VOICE_CODES={"fr":("fr-fr","fr"),"zh":("cmn","zh","zh-cn")}
# Exactly six recordings. Slots and reference nomination policy frozen before
# ASR/MT. Labels are rendered as pixels, never manifest text in prompts.
RECIPES={
 "n01":{"lang":"fr","target":1,"reference":1,"focus":"caption","rows":[
    ("Le médecin est arrivé.", "", "A","K","none"),
    ("Il faut changer le pansement avant midi.", "Il faut changer le pansement avant midi.", "A","K","caption"),
    ("Il attend dans le couloir.", "", "A","K","none")]},
 "n02":{"lang":"zh","target":1,"reference":1,"focus":"caption","rows":[
    ("厨房的车刚到了。", "", "A","K","none"),
    ("先把食油送到仓库。", "先把食油送到仓库。", "A","K","caption"),
    ("然后才能开门。", "", "A","K","none")]},
 "n03":{"lang":"fr","target":2,"reference":0,"focus":"scene","rows":[
    ("Regardez le tableau.", "GRAIN : rafales et état de la mer", "A","K","label"),
    ("La fête commence ce soir.", "GRAIN : récolte de blé", "B","K","graphics"),
    ("Il faut vérifier le grain avant de partir.", "", "A","K","none")]},
 "n04":{"lang":"zh","target":2,"reference":0,"focus":"scene","rows":[
    ("看看这里的指示牌。", "前台：接待处", "A","K","label"),
    ("欢迎观看演出。", "前台：舞台表演", "B","K","graphics"),
    ("请把公章送到前台。", "", "A","K","none")]},
 "n05":{"lang":"fr","target":0,"reference":0,"focus":"scene","rows":[
    ("Attendez ici.", "Attendez ici.", "A","K","caption"),
    ("Non !", "Non !", "A","K","caption"),
    ("Je vais chercher le garde.", "Je vais chercher le garde.", "A","K","caption")]},
 "n06":{"lang":"zh","target":1,"reference":1,"focus":"scene","rows":[
    ("他已经走了。", "", "A","K","none"),
    ("我们在这里等。", "广告：免费参观", "B","K","graphics"),
    ("明天再说。", "", "A","K","none")]},
}


def command_pcm(ffmpeg,root):
    args=[ffmpeg,"-nostdin","-v","error","-i","media.mkv","-map","0:a:0","-ac","1","-ar","16000","-f","s16le","-"]
    write(root/"pcm.command.json",args)
    p=subprocess.run(args,cwd=root,capture_output=True,timeout=60,check=False)
    (root/"pcm.stderr.txt").write_bytes(p.stderr)
    write(root/"pcm.exit.json",p.returncode)
    require(p.returncode==0,"PCM decode failed")
    (root/"decoded.pcm").write_bytes(p.stdout)
    return p.stdout

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_object)


def command(args, root, name, *, input_text=None, timeout=45):
    root = Path(root)
    write(root / (name + ".command.json"), list(map(str, args)))
    with (root / (name + ".stderr.txt")).open("xb") as log:
        p = subprocess.run(list(map(str, args)), cwd=root, input=None if input_text is None else input_text.encode("utf-8"),
                           stdout=subprocess.PIPE, stderr=log, timeout=timeout, check=False)
    (root / (name + ".stdout.txt")).write_bytes(p.stdout)
    write(root / (name + ".exit.json"), p.returncode)
    require(p.returncode == 0, "media command failed: " + name)
    return p.stdout.decode("utf-8", errors="strict")


def voice_for(voice_list, lang):
    available = {parts[1] for line in voice_list.splitlines() if len(parts := line.split()) >= 5 and parts[0].isdigit()}
    return next((v for v in VOICE_CODES[lang] if v in available), None)


def build_one(root, name, tts, voices, ffmpeg, ffprobe, fc_match):
    lang=RECIPES[name]["lang"]
    recipe=RECIPES[name]["rows"]
    root.mkdir(mode=0o700)
    voice = voice_for(voices, lang)
    if voice is None:
        return {"name":name,"language":lang,"status":"BLOCKED_NO_LOCAL_LANGUAGE_VOICE"}
    required_chars = {ord(c) for row in recipe for c in row[1] if not c.isspace()} | {ord(c) for c in "DOMAINLINK: GRAPHICSLABELNONE123"}
    pattern = "sans:lang=" + lang + ":charset=" + " ".join(f"{v:x}" for v in sorted(required_chars))
    font = Path(command([fc_match, "-f", "%{file}", pattern], root, "font").strip()).resolve(strict=True)
    charset = command([shutil.which("fc-query"), "-i", "0", "-f", "%{charset}", str(font)], root, "font-coverage")
    intervals = [tuple(int(n,16) for n in item.split("-")) for item in charset.split()]
    require(all(any(lo[0] <= code <= lo[-1] for lo in intervals) for code in required_chars), "font glyph coverage missing")
    require(font.is_file(), "font unavailable")
    # Private scratch symlink, never an archived font file. The manifest records its identity.
    (root / "font-local").symlink_to(font)
    write(root / "construction.json", {"language": lang, "voice": voice, "font_sha256": sha(font),
        "segment_s": SEGMENT_S, "audio_truth_status": "authored_intent_not_independently_verified_pronunciation", "rows": [dict(source_text=row[0], literal=row[1], domain=row[2], link=row[3],
        modality=row[4], synthetic_voice="same TTS voice, varied pitch/speed", pitch=[48,65,36][i],
        start_s=i*SEGMENT_S, end_s=(i+1)*SEGMENT_S) for i,row in enumerate(recipe)]})
    for i, (spoken, literal, domain, link, modality) in enumerate(recipe):
        wav = f"speech-{i}.wav"
        command([tts, "-v", voice, "-p", str([48,65,36][i]), "-s", "145", "-w", wav, "--stdin"], root,
                f"tts-{i}", input_text=spoken)
        command([tts,"-v",voice,"-x","-q","--stdin"],root,f"phonemes-{i}",input_text=spoken)
        with wave.open(str(root / wav), "rb") as w:
            duration = w.getnframes() / w.getframerate()
        require(0.3 < duration <= SEGMENT_S - 0.2, "speech duration outside fixed window")
        # Place the first reaction-gap predecessor near the boundary, so the
        # existing scene acquisition can actually sample the following short
        # caption. The native owner, not this intent, governs coverage.
        delay_ms=max(0,int((SEGMENT_S-duration-.1)*1000)) if name=="n05" and i==0 else 0
        write(root/f"audio-{i}.json",{"wav_sha256":sha(root/wav),"duration_s":duration,"delay_ms":delay_ms})
        card = f"card-{i}.txt"
        (root / card).write_text(literal, encoding="utf-8")
        filter_ = (f"drawtext=fontfile=font-local:textfile={card}:expansion=none:fontsize=34:"
                   "fontcolor=white:x=(w-tw)/2:" + ("y=h-th-30" if modality=="caption" else "y=(h-th)/2"))
        command([ffmpeg, "-nostdin", "-v", "error", "-n", "-f", "lavfi", "-i", "color=c=0x28394b:s=640x360:r=15",
                 "-i", wav, "-vf", filter_, "-af", f"adelay={delay_ms}:all=1,apad", "-t", str(SEGMENT_S), "-c:v", "libx264", "-threads", "1",
                 "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1", f"segment-{i}.mkv"], root, f"mux-{i}")
    (root / "segments.txt").write_text("".join(f"file 'segment-{i}.mkv'\n" for i in range(3)), encoding="utf-8")
    command([ffmpeg, "-nostdin", "-v", "error", "-n", "-f", "concat", "-safe", "1", "-i", "segments.txt", "-c", "copy", "media.mkv"], root, "concat")
    probe = json.loads(command([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", "media.mkv"], root, "probe"))
    require(abs(float(probe["format"]["duration"]) - 3*SEGMENT_S) <= 0.15, "mux duration drift")
    require([x["codec_type"] for x in probe["streams"]] == ["video", "audio"], "unexpected stream inventory")
    pcm=command_pcm(ffmpeg,root)
    require(len(pcm)==int(3*SEGMENT_S*16000*2),"Decoded PCM sample inventory drift")
    write(root/"pcm.json",{"sha256":hashlib.sha256(pcm).hexdigest(),"samples":len(pcm)//2,"audio_truth":"construction_intent_only"})
    frames = []
    for i in range(3):
        frame_name = f"frame-{i}.png"
        command([ffmpeg, "-nostdin", "-v", "error", "-n", "-ss", str(i*SEGMENT_S+2), "-i", "media.mkv", "-map", "0:v:0",
                 "-frames:v", "1", "-threads", "1", frame_name], root, f"extract-{i}")
        frames.append({"path": frame_name, "time_s": i*SEGMENT_S+2, "sha256": sha(root / frame_name)})
    return {"name":name,"language": lang, "status": "BUILT", "media_sha256": sha(root / "media.mkv"),
            "frames": frames, "duration_s": float(probe["format"]["duration"]), "audio_stream": 0}



def build_media(root):
    root=Path(root); root.mkdir(mode=0o700,exist_ok=False)
    paths={k:shutil.which(k) for k in ("espeak-ng","espeak","ffmpeg","ffprobe","fc-match","fc-query")}
    tts=paths["espeak-ng"] or paths["espeak"]
    if not tts or not all(paths[k] for k in ("ffmpeg","ffprobe","fc-match","fc-query")):
        write(root/"index.json",{"status":"BLOCKED_TOOLCHAIN","clips":[]})
        return []
    write(root/"tools.json",{"tts_sha256":sha(tts),**paths})
    voices=command([tts,"--voices"],root,"voices")
    clips=[]
    for name in RECIPES:
        try:
            clips.append(build_one(root/name,name,tts,voices,paths["ffmpeg"],paths["ffprobe"],paths["fc-match"]))
        except (OSError,ValueError,KeyError,subprocess.SubprocessError,wave.Error) as exc:
            clips.append({"name":name,"language":RECIPES[name]["lang"],"status":"BLOCKED_CONSTRUCTION",
                          "type":type(exc).__name__,"reason":str(exc)})
    write(root/"index.json",{"status":"CONSTRUCTION_COMPLETE","clips":clips})
    return clips


def prepare_media(media, output, registry, source, *, elapsed_limit=900):
    from nvidia_transcribe.moss_recording import process_moss_media,validate_moss_contract
    from nvidia_transcribe.refinement import preserve_source_utterances
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle
    from nvidia_transcribe.translation import TranslationConfig,translate_utterances
    from scripts.prepare_practical_input import resources_for_preparation,BINDINGS
    from scripts.qualify_practical_review import lifecycle_projection
    from nvidia_transcribe.connected_units import uid
    output=Path(output); output.mkdir(mode=0o700,exist_ok=False)
    registry_sha=sha(registry)
    index=read(Path(media)/"index.json")
    write(output/"admission.json",{"source":source,"registry_sha256":registry_sha,
          "media_index_sha256":sha(Path(media)/"index.json"),"max_clips":6,
          "elapsed_limit_s":elapsed_limit,"max_native_rows_per_clip":12})
    start=time.monotonic(); results=[]
    for item in index["clips"]:
        name=item["name"]
        if item["status"]!="BUILT":
            results.append(item); continue
        require(name in RECIPES and time.monotonic()-start<elapsed_limit,"Preparation bound")
        path=Path(media)/name/"media.mkv"
        require(sha(path)==item["media_sha256"] and item["duration_s"]<=24.15,"Media identity drift")
        resources=resources_for_preparation(registry,registry_sha)
        directory=output/name; directory.mkdir(mode=0o700)
        manager=ModelLifecycle()
        t0=time.monotonic()
        try:
            write(directory/"asr-intent.json",{"media_sha256":item["media_sha256"],"language":item["language"],
                   "registry_sha256":registry_sha,"binding":BINDINGS["asr"]})
            asr=process_moss_media(path,output_dir=directory/"asr",resource=resources["asr"],
                  lifecycle=manager,source_language=item["language"],audio_stream_index=0,resume=False)
            contract=asr["contract"]
            validate_moss_contract(contract,media_path=path,source_language=item["language"])
            require(asr["resume"]=="computed" and contract["source"]["content_sha256"]==item["media_sha256"],
                    "ASR identity mismatch")
            write(directory/"asr-terminal.json",{"contract_sha256":sha(asr["contract_path"]),
                  "manifest_sha256":sha(asr["manifest_path"]),"generation_sha256":sha(asr["native_generation_path"]),
                  "wall_s":asr["total_wall_time_s"],"count":len(contract["utterances"])})
            if not 1<=len(contract["utterances"])<=12 or any(
                    not isinstance(r.get("source_start"),(int,float)) or not isinstance(r.get("source_end"),(int,float))
                    or not 0<=r["source_start"]<r["source_end"]<=item["duration_s"]+.15 for r in contract["utterances"]):
                results.append({"name":name,"status":"BLOCKED_NATIVE_GEOMETRY"}); continue
            require(time.monotonic()-t0<300 and time.monotonic()-start<elapsed_limit,"MT preparation bound")
            resources=resources_for_preparation(registry,registry_sha)
            rows,refinement=preserve_source_utterances(contract["utterances"])
            write(directory/"mt-intent.json",{"count":len(rows),"bindings":BINDINGS})
            translated,mt=translate_utterances(rows,source_language=item["language"],
                config=TranslationConfig(backend="specialist",target_language="en",style="natural",
                      connected_hypotheses=False,resource_fingerprint=BINDINGS["primary_translation"]),
                lifecycle=manager,specialist_resources=resources,checkpoint_path=directory/"mt-checkpoint.json",resume=False)
            key=lambda r:(uid(r),r["source_text"],r["source_start"],r["source_end"],r["speaker_id"])
            require([key(r) for r in translated]==[key(r) for r in contract["utterances"]],"MT changed native observations")
            write(directory/"mt-terminal.json",{"summary":mt,"refinement":refinement})
            if any(not r.get("machine_translated_text","").strip() for r in translated):
                results.append({"name":name,"status":"BLOCKED_MT"}); continue
            actual={**contract,"utterances":translated,"target_language":"en"}
            write(directory/"translated.json",actual)
            results.append({"name":name,"status":"PREPARED","contract_sha256":sha(directory/"translated.json"),
                            "media_sha256":item["media_sha256"],"language":item["language"]})
        finally:
            write(directory/"lifecycle.json",lifecycle_projection(manager.selected_stages))
    write(output/"index.json",{"clips":results,"elapsed_s":time.monotonic()-start})
    return results
