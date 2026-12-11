"""Deterministic *evaluation only* audiovisual corpus, no model dependencies.

Four independently authored scene scripts are prospective, not a natural
holdout or a statistical sample. Two are generator-development cases; only
the other two are scored. Offline system speech is a controlled stimulus,
not an authentic human utterance or independent proof of intelligibility.
Reference sidecars are never passed to the application.
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import wave

RATE = 16000
DURATION = 48
SLOT = 6
# Each tuple: spoken source text, independent semantic reference in English.
# Scene positions, not answer strings, define the crop/fault challenges.
SCENES = {
    "development-fr": ("fr", [
        ("Le train est arrivé.", "The train has arrived."),
        ("Prenez la voie de droite.", "Take the track on the right."),
        ("Attends !", "Wait!"),
        ("Je ne pars pas ce soir.", "I am not leaving tonight."),
        ("On y va.", "Let's go."),
        ("Si tu veux, je reste.", "If you want, I will stay."),
        ("Ferme la porte.", "Close the door."),
        ("Le billet est ici.", "The ticket is here."),
    ]),
    "development-zh": ("zh", [
        ("我们到了。", "We have arrived."),
        ("走阵门。", "Go through the formation gate."),
        ("等等！", "Wait!"),
        ("我不会离开。", "I will not leave."),
        ("走吧。", "Let's go."),
        ("如果下雨，就回来。", "If it rains, come back."),
        ("把门关上。", "Close the door."),
        ("钥匙在这里。", "The key is here."),
    ]),
    "held-fr": ("fr", [
        ("Le bateau est prêt.", "The boat is ready."),
        ("Suis la voie du nord.", "Follow the northern route."),
        ("Quoi ?", "What?"),
        ("Ne donne pas la clé.", "Do not give away the key."),
        ("Je suis là.", "I am here."),
        ("Si Paul vient, reste ici.", "If Paul comes, stay here."),
        ("Ouvre la fenêtre.", "Open the window."),
        ("Le sac est vide.", "The bag is empty."),
    ]),
    "held-zh": ("zh", [
        ("船已经到了。", "The boat has arrived."),
        ("走兑宫。", "Go through the Dui palace."),
        ("什么？", "What?"),
        ("千万不要开门。", "Do not open the door under any circumstances."),
        ("我在这里。", "I am here."),
        ("如果他回来，就等我。", "If he returns, wait for me."),
        ("快把窗户打开。", "Open the window quickly."),
        ("盒子是空的。", "The box is empty."),
    ]),
}
EXTRA = {"fr": ("Non !", "No!"), "zh": ("别动！", "Don't move!")}
FAULT = {"fr": "Suis la voix du nord.", "zh": "走退宫。"}
MISLEADING = {"fr": "Donne la clé.", "zh": "快开门。"}
FRAGMENT = {"fr": "Si Paul vient", "zh": "如果他回来"}
LABEL = {"fr": "SORTIE OUEST", "zh": "西门出口"}
LYRIC = {"fr": "La la la", "zh": "啦啦啦"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run(cmd, *, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, timeout=180).stdout


def pcm(raw):
    values = array("h")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def speak(exe, voice, text, pitch, target, cwd):
    run([exe, "-v", voice, "-s", "172", "-p", str(pitch), "-w", str(target), text])
    return pcm(run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(target),
                    "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"], cwd=cwd))


def write_pcm(path, values):
    samples = array("h", values)
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(samples.tobytes())


def ts(seconds):
    cents = round(seconds * 100)
    minutes, cents = divmod(cents, 6000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{cents//100:02d}.{cents%100:02d}"


def ass_text(font, cues):
    # Distinct visual modality by style and geometry, never by hidden metadata
    # in the model input. The rendered pixels alone are presented.
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 960
PlayResY: 540
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Dialogue,{font},34,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,24,24,28,1
Style: Label,{font},30,&H0000D5FF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,2,0,7,45,45,35,1
Style: Lyric,{font},27,&H00D9E4FF,&H00FFFFFF,&H00000000,&H80000000,0,1,0,0,100,100,0,0,1,1,0,8,24,24,28,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    return head + "".join(f"Dialogue: 0,{ts(c['start'])},{ts(c['end'])},{c['style']},,0,0,0,,{c['literal']}\n"
                          for c in cues)


def cues_for(role, lang, events, variant):
    cues = []
    if variant == "control" and lang == "fr":
        # True no-caption/no-writing negative; identical audio.
        return cues
    for event in events:
        slot = event["slot"]
        if event["speaker"] != 0:
            # Overlap exists in audio, not an asserted visual speaker map.
            continue
        start, end, text = event["start_s"], event["end_s"], event["source"]
        style = "Dialogue"
        if slot == 5 and role.startswith("held-"):
            text = FRAGMENT[lang]  # deliberately incomplete conditional clause
        if slot == 7:
            style, text = "Label", LABEL[lang]
        if variant == "control":
            if slot == 3:
                text = MISLEADING[lang]
            elif slot == 2:
                start, end = 17.2, 18.0  # displaced reaction, not timing truth
            elif slot == 1:
                style, text = "Label", LABEL[lang]
            elif slot == 6:
                style, text = "Lyric", LYRIC[lang]
        # Actual dwell independent of the utterance's duration, with long
        # duplicate visibility for slot 4. Do not use dwell as speech duration.
        dwell = min(DURATION, max(end + .55, start + 1.6))
        if slot == 4:
            dwell = min(DURATION, start + 5.2)
        cues.append({"start": start, "end": dwell, "literal": text, "style": style,
                     "slot": slot})
    return cues


def build(root, *, speech_exe=None):
    root = Path(root).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    exe = speech_exe or shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise RuntimeError("Installed offline espeak-ng/espeak unavailable; no download authorized")
    exe = str(Path(exe).resolve(strict=True))
    for command in ("ffmpeg", "ffprobe", "fc-match"):
        if not shutil.which(command):
            raise RuntimeError(f"Required installed corpus tool unavailable: {command}")
    voices = {"fr": "fr", "zh": "cmn" if "espeak-ng" in Path(exe).name else "zh"}
    fonts = {}
    assets = {"speech_executable": exe, "speech_sha256": sha(exe),
              "speech_version": run([exe, "--version"]).decode(errors="replace").strip(),
              "ffmpeg_version": run(["ffmpeg", "-version"]).decode(errors="replace").splitlines()[0]}
    for lang in voices:
        # Use installed fonts only; fail closed if CJK coverage is unavailable.
        query = ":lang=zh-cn" if lang == "zh" else ":lang=fr"
        font, file, langs = run(["fc-match", "-f", "%{family}\n%{file}\n%{lang}", query]).decode().splitlines()
        if (lang == "zh" and not any(v.startswith("zh") for v in langs.split("|"))) or not font or "," in font.split(",")[0]:
            raise RuntimeError(f"No suitable installed font for {lang}")
        fonts[lang] = font.split(",")[0]
        assets[lang] = {"font": fonts[lang], "font_sha256": sha(file), "voice": voices[lang]}
    save(root / "generator-assets.json", assets)
    inventory = {}
    for role, (lang, script) in SCENES.items():
        folder = root / role
        folder.mkdir()
        samples = [0] * (RATE * DURATION)
        reference = []
        rng = random.Random(8104)
        def place(slot, speaker, text, english, offset):
            start = slot * SLOT + offset
            raw = speak(exe, voices[lang], text, 42 if speaker == 0 else 69,
                        folder / f"voice-{slot}-{speaker}.wav", folder)
            if not raw or start + len(raw)/RATE > (slot+1)*SLOT-.2:
                raise RuntimeError(f"Speech stimulus exceeds fixed slot: {role}/{slot}/{speaker}")
            first = round(start * RATE)
            for k, value in enumerate(raw):
                # Mild fixed noise on short reaction only; not a tuned ASR attack.
                noise = rng.randint(-300,300) if slot == 2 else 0
                samples[first+k] += round(value*.64)+noise
            reference.append({"slot":slot,"speaker":speaker,"source":text,"meaning":english,
                              "start_s":first/RATE,"end_s":(first+len(raw))/RATE})
            (folder / f"voice-{slot}-{speaker}.wav").unlink()
        for slot, (text, english) in enumerate(script):
            place(slot, 0, text, english, 1.0 if slot != 2 else 2.1)
            if slot == 6:
                text2, gloss2 = EXTRA[lang]
                place(slot, 1, text2, gloss2, 1.4)
        audio = folder / "audio.wav"
        write_pcm(audio, (max(-32768,min(32767,v)) for v in samples))
        ref = {"scene":role,"language":lang,"duration_s":DURATION,
               "speech_kind":"offline_system_speech_not_human_gold",
               "events":reference,"fault_slot":1,"fault_text":FAULT[lang],
               "short_reaction_slot":2,"audio_sha256":sha(audio),"variants":{}}
        for variant in ("correct","control"):
            cues = cues_for(role, lang, reference, variant)
            ass = folder / f"{variant}.ass"
            ass.write_text(ass_text(fonts[lang], cues), encoding="utf-8")
            media = folder / f"{variant}.mkv"
            run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                 f"color=c=0x263340:s=960x540:r=25:d={DURATION}",
                 "-i",str(audio),"-vf",f"ass={ass.name}","-map","0:v:0","-map","1:a:0",
                 "-c:v","libx264","-threads","2","-pix_fmt","yuv420p",
                 "-c:a","pcm_s16le","-t",str(DURATION),str(media)], cwd=folder)
            decoded = run(["ffmpeg","-nostdin","-v","error","-i",str(media),"-map","0:a:0",
                           "-ac","1","-ar",str(RATE),"-f","s16le","-"])
            with wave.open(str(audio),"rb") as wav:
                if decoded != wav.readframes(wav.getnframes()):
                    raise ValueError("Counterfactual audio is not byte-equivalent PCM")
            ref["variants"][variant]={"media_sha256":sha(media),"cues":cues,
                                      "pcm_sha256":hashlib.sha256(decoded).hexdigest()}
            inventory[f"{role}-{variant}"]={"media":str(media),"media_sha256":sha(media),
                     "language":lang,"audio_stream":0,"duration_s":DURATION,
                     "lineage":"engineered_system_speech","scene":role,"variant":variant}
        save(folder / "reference.json",ref)
        for variant in ("correct","control"):
            inventory[f"{role}-{variant}"]["reference_sha256"]=sha(folder/"reference.json")
    save(root/"inventory.json",inventory)
    return inventory


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--speech-exe")
    args=parser.parse_args()
    build(args.output,speech_exe=args.speech_exe)
