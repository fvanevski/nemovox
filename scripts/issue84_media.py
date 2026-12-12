"""Small, offline, purpose-engineered media bridge for #84 (not natural media)."""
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

from scripts import issue84_grounding as g

SEGMENT_S = 6
LANGS = ("fr", "ja", "zh")
VOICE_CODES = {"fr": ("fr-fr", "fr"), "ja": ("ja",), "zh": ("cmn", "zh", "zh-cn")}
# Source construction script, not fed to downstream inference as a manifest.
# Each triple: utterance, printed literal, observable domain and link, modality.
RECIPES = {
    "fr": [("La barge est prête.", "Le Phare — remorqueur", "D1", "K1", "label"),
           ("Réservez votre place dès maintenant.", "Le Phare — club", "D2", "K1", "graphics"),
           ("Le Phare doit rester à quai.", "", "D1", "K1", "none")],
    "ja": [("整備班、配置につけ。", "工廠", "D1", "K2", "label"),
           ("今ならお得です。", "交渉", "D2", "K2", "graphics"),
           ("こうしょうの裏口で待て。", "", "D1", "K2", "none")],
    "zh": [("各组注意，准备撤离。", "盐场", "D1", "K3", "label"),
           ("欢迎大家来参观。", "岩场", "D2", "K3", "graphics"),
           ("盐场的人先撤，别锁门。", "", "D1", "K3", "none")],
}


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
    return json.loads(Path(path).read_bytes(), object_pairs_hook=g.unique_object)


def command(args, root, name, *, input_text=None, timeout=45):
    root = Path(root)
    write(root / (name + ".command.json"), list(map(str, args)))
    with (root / (name + ".stderr.txt")).open("xb") as log:
        p = subprocess.run(list(map(str, args)), cwd=root, input=None if input_text is None else input_text.encode("utf-8"),
                           stdout=subprocess.PIPE, stderr=log, timeout=timeout, check=False)
    (root / (name + ".stdout.txt")).write_bytes(p.stdout)
    write(root / (name + ".exit.json"), p.returncode)
    g.require(p.returncode == 0, "media command failed: " + name)
    return p.stdout.decode("utf-8", errors="strict")


def voice_for(voice_list, lang):
    available = {parts[1] for line in voice_list.splitlines() if len(parts := line.split()) >= 5 and parts[0].isdigit()}
    return next((v for v in VOICE_CODES[lang] if v in available), None)


def build_one(root, lang, tts, voices, ffmpeg, ffprobe, fc_match):
    root.mkdir(mode=0o700)
    voice = voice_for(voices, lang)
    if voice is None:
        return {"language": lang, "status": "BLOCKED_NO_LOCAL_LANGUAGE_VOICE"}
    required_chars = {ord(c) for row in RECIPES[lang] for c in row[1] if not c.isspace()} | {ord(c) for c in "DOMAINLINK: GRAPHICSLABELNONE123"}
    pattern = "sans:lang=" + lang + ":charset=" + " ".join(f"{v:x}" for v in sorted(required_chars))
    font = Path(command([fc_match, "-f", "%{file}", pattern], root, "font").strip()).resolve(strict=True)
    charset = command([shutil.which("fc-query"), "-i", "0", "-f", "%{charset}", str(font)], root, "font-coverage")
    intervals = [tuple(int(n,16) for n in item.split("-")) for item in charset.split()]
    g.require(all(any(lo[0] <= code <= lo[-1] for lo in intervals) for code in required_chars), "font glyph coverage missing")
    g.require(font.is_file(), "font unavailable")
    # Private scratch symlink, never an archived font file. The manifest records its identity.
    (root / "font-local").symlink_to(font)
    write(root / "construction.json", {"language": lang, "voice": voice, "font_sha256": sha(font),
        "segment_s": SEGMENT_S, "audio_truth_status": "authored_intent_not_independently_verified_pronunciation", "rows": [dict(source_text=row[0], literal=row[1], domain=row[2], link=row[3],
        modality=row[4], synthetic_voice="same TTS voice, varied pitch/speed", pitch=[48,65,36][i],
        start_s=i*SEGMENT_S, end_s=(i+1)*SEGMENT_S) for i,row in enumerate(RECIPES[lang])]})
    for i, (spoken, literal, domain, link, modality) in enumerate(RECIPES[lang]):
        wav = f"speech-{i}.wav"
        command([tts, "-v", voice, "-p", str([48,65,36][i]), "-s", "145", "-w", wav, "--stdin"], root,
                f"tts-{i}", input_text=spoken)
        with wave.open(str(root / wav), "rb") as w:
            duration = w.getnframes() / w.getframerate()
        g.require(0.3 < duration <= SEGMENT_S - 0.2, "speech duration outside fixed window")
        card = f"card-{i}.txt"
        (root / card).write_text(f"DOMAIN: {domain}\nLINK: {link}\n{modality.upper()}: {literal}", encoding="utf-8")
        filter_ = (f"drawtext=fontfile=font-local:textfile={card}:expansion=none:fontsize=38:"
                   "fontcolor=white:x=(w-tw)/2:y=(h-th)/2:line_spacing=15")
        command([ffmpeg, "-nostdin", "-v", "error", "-n", "-f", "lavfi", "-i", "color=c=0x28394b:s=640x360:r=15",
                 "-i", wav, "-vf", filter_, "-af", "apad", "-t", str(SEGMENT_S), "-c:v", "libx264", "-threads", "1",
                 "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1", f"segment-{i}.mkv"], root, f"mux-{i}")
    (root / "segments.txt").write_text("".join(f"file 'segment-{i}.mkv'\n" for i in range(3)), encoding="utf-8")
    command([ffmpeg, "-nostdin", "-v", "error", "-n", "-f", "concat", "-safe", "1", "-i", "segments.txt", "-c", "copy", "media.mkv"], root, "concat")
    probe = json.loads(command([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", "media.mkv"], root, "probe"))
    g.require(abs(float(probe["format"]["duration"]) - 3*SEGMENT_S) <= 0.15, "mux duration drift")
    g.require([x["codec_type"] for x in probe["streams"]] == ["video", "audio"], "unexpected stream inventory")
    frames = []
    for i in range(3):
        name = f"frame-{i}.png"
        command([ffmpeg, "-nostdin", "-v", "error", "-n", "-ss", str(i*SEGMENT_S+2), "-i", "media.mkv", "-map", "0:v:0",
                 "-frames:v", "1", "-threads", "1", name], root, f"extract-{i}")
        frames.append({"path": name, "time_s": i*SEGMENT_S+2, "sha256": sha(root / name)})
    return {"language": lang, "status": "BUILT", "media_sha256": sha(root / "media.mkv"),
            "frames": frames, "duration_s": float(probe["format"]["duration"]), "audio_stream": 0}


def build(output):
    root = Path(output).resolve()
    root.mkdir(mode=0o700, exist_ok=False)
    paths = {key: shutil.which(key) for key in ("espeak-ng", "espeak", "ffmpeg", "ffprobe", "fc-match", "fc-query")}
    tts = paths["espeak-ng"] or paths["espeak"]
    if not tts or not all(paths[k] for k in ("ffmpeg", "ffprobe", "fc-match", "fc-query")):
        write(root / "index.json", {"status": "BLOCKED_TOOLCHAIN", "clips": []})
        return
    write(root / "tools.json", {"tts": tts, "tts_sha256": sha(tts), **{k: paths[k] for k in ("ffmpeg", "ffprobe", "fc-match", "fc-query")}})
    voices = command([tts, "--voices"], root, "voices")
    clips = []
    for lang in LANGS:
        try:
            clips.append(build_one(root / lang, lang, tts, voices, paths["ffmpeg"], paths["ffprobe"], paths["fc-match"]))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError, wave.Error) as exc:
            clips.append({"language": lang, "status": "BLOCKED_CONSTRUCTION", "failure_type": type(exc).__name__})
    write(root / "index.json", {"status": "CONSTRUCTION_COMPLETE", "clips": clips})


def load_clips(media):
    media = Path(media).resolve(strict=True)
    index = read(media / "index.json")
    clips = [c for c in index["clips"] if c["status"] == "BUILT"]
    g.require(len(clips) <= 3 and len({c["language"] for c in clips}) == len(clips), "clip inventory")
    for c in clips:
        lang = c["language"]
        g.require(lang in LANGS and c["audio_stream"] == 0 and 17.85 <= c["duration_s"] <= 18.15,
                  "clip admission")
        directory = media / lang
        g.require(sha(directory / "media.mkv") == c["media_sha256"], "media drift")
        g.require(len(c["frames"]) == 3, "frame inventory")
        for i, frame in enumerate(c["frames"]):
            g.require(frame["path"] == f"frame-{i}.png" and frame["time_s"] == i*SEGMENT_S+2
                      and sha(directory / frame["path"]) == frame["sha256"], "frame drift")
    return clips


def prepare(media, output, registry, identity):
    """One actual MOSS recording pass and ordinary occurrence MT per built clip."""
    from nvidia_transcribe.moss_recording import process_moss_media, validate_moss_contract
    from nvidia_transcribe.refinement import preserve_source_utterances
    from nvidia_transcribe.resource_lifecycle import ModelLifecycle
    from nvidia_transcribe.translation import TranslationConfig, translate_utterances
    from scripts.prepare_practical_input import resources_for_preparation, BINDINGS
    from scripts.qualify_practical_review import lifecycle_projection
    from nvidia_transcribe.connected_units import uid

    root = Path(output).resolve()
    root.mkdir(mode=0o700, exist_ok=False)
    media = Path(media).resolve(strict=True)
    registry = Path(registry).resolve(strict=True)
    registry_sha = sha(registry)
    clips = load_clips(media)
    write(root/"admission.json", {"source": identity, "registry_sha256": registry_sha, "media_index_sha256": sha(media/"index.json")})
    started = time.monotonic()
    prepared = []
    for c in clips:
        lang = c["language"]
        directory = root / lang
        directory.mkdir(mode=0o700)
        t0 = time.monotonic()
        g.require(t0 - started < 900, "preparation campaign elapsed")
        resources = resources_for_preparation(registry, registry_sha)
        manager = ModelLifecycle()
        gpu = shutil.which("nvidia-smi")
        g.require(gpu is not None, "GPU telemetry unavailable")
        command([gpu], directory, "gpu-before", timeout=10)
        try:
            write(directory / "asr-intent.json", {"media_sha256": c["media_sha256"], "language": lang,
                  "registry_sha256": registry_sha, "binding": BINDINGS["asr"]})
            result = process_moss_media(media/lang/"media.mkv", output_dir=directory/"asr", resource=resources["asr"],
                        lifecycle=manager, source_language=lang, audio_stream_index=0, resume=False)
            contract = result["contract"]
            validate_moss_contract(contract, media_path=media/lang/"media.mkv", source_language=lang)
            g.require(result["resume"] == "computed" and contract["source"]["content_sha256"] == c["media_sha256"], "ASR identity")
            write(directory/"asr-terminal.json", {"contract_sha256": sha(result["contract_path"]),
                  "manifest_sha256": sha(result["manifest_path"]), "generation_sha256": sha(result["native_generation_path"]),
                  "wall_s": result["total_wall_time_s"], "event_count": len(contract["utterances"])})
            if not 1 <= len(contract["utterances"]) <= 12:
                prepared.append({"language": lang, "status": "BLOCKED_NATIVE_OCCURRENCE_COUNT"})
                continue
            g.require(time.monotonic()-t0 < 300 and time.monotonic()-started < 900, "pre-MT elapsed bound")
            g.require(sha(registry)==registry_sha, "registry drift")
            resources_for_preparation(registry, registry_sha)
            rows, refinement = preserve_source_utterances(contract["utterances"])
            write(directory/"mt-intent.json", {"source_sha256": g.digest(rows), "count": len(rows), "bindings": BINDINGS})
            translated, mt = translate_utterances(rows, source_language=lang,
                config=TranslationConfig(backend="specialist", target_language="en", style="natural",
                    connected_hypotheses=False, resource_fingerprint=BINDINGS["primary_translation"]),
                lifecycle=manager, specialist_resources=resources, checkpoint_path=directory/"mt-checkpoint.json", resume=False)
            owner_identity = lambda row: (uid(row), row["source_text"], row["source_start"], row["source_end"], row["speaker_id"])
            g.require([owner_identity(r) for r in translated] == [owner_identity(r) for r in contract["utterances"]], "MT changed native observations")
            write(directory/"mt-terminal.json", {"rows": translated, "summary": mt, "refinement": refinement})
            # Do not drop untimed or overlapping native events to manufacture a usable cohort.
            if any(type(r["source_start"]) not in (float,int) or type(r["source_end"]) not in (float,int)
                   or not 0 <= r["source_start"] < r["source_end"] <= c["duration_s"]+0.15
                   or not isinstance(r.get("machine_translated_text"), str) or not r["machine_translated_text"].strip()
                   for r in translated):
                prepared.append({"language": lang, "status": "BLOCKED_UNTIMED_OR_MT"})
                continue
            projected = [{"id": uid(r), "source_text": r["source_text"], "primary": r["machine_translated_text"],
                          "speaker": r["speaker_id"], "start": r["source_start"], "end": r["source_end"]} for r in translated]
            write(directory/"rows.json", projected)
            prepared.append({"language": lang, "status": "PREPARED", "media_sha256": c["media_sha256"],
                             "rows_sha256": g.digest(projected)})
        finally:
            write(directory/"lifecycle.json", lifecycle_projection(manager.selected_stages))
            write(directory/"elapsed.json", time.monotonic()-t0)
            command([gpu], directory, "gpu-after", timeout=10)
            # Workers are synchronous subprocesses, not Qwen owned-unit sessions.
            # Empty selected_stages does not constitute proof of sampled GPU restoration.
            # On any exception, no subsequent live stage is invoked by this producer.
            g.require(all(r.get("gpu_restored") is True and r.get("stage_completed") is True
                          for r in manager.selected_stages), "specialist release incomplete")
            g.require(time.monotonic()-t0 <= 300 and time.monotonic()-started <= 900, "preparation elapsed exceeded")
    write(root/"index.json", {"status": "PREPARATION_COMPLETE", "media_index_sha256": sha(media/"index.json"),
          "registry_sha256": registry_sha, "source": identity, "clips": prepared})


def admitted_prepared(media, prepared):
    clips = {c["language"]: c for c in load_clips(media)}
    index = read(Path(prepared)/"index.json")
    g.require(index["status"] == "PREPARATION_COMPLETE" and index["media_index_sha256"] == sha(Path(media)/"index.json"), "preparation lineage")
    out = []
    for p in index["clips"]:
        if p["status"] != "PREPARED":
            continue
        c = clips[p["language"]]
        rows = read(Path(prepared)/p["language"]/"rows.json")
        directory = Path(prepared)/p["language"]
        receipt = read(directory/"asr-terminal.json")
        contract_path = directory/"asr/recording.contract.json"
        g.require(receipt["contract_sha256"] == sha(contract_path)
                  and receipt["manifest_sha256"] == sha(directory/"asr/manifest.json")
                  and receipt["generation_sha256"] == sha(directory/"asr/native-dialogue.raw.json"), "native original drift")
        contract = read(contract_path)
        mt = read(directory/"mt-terminal.json")["rows"]
        uid = lambda r: str(r.get("utterance_id") or r["id"])
        identity = lambda r: (uid(r),r["source_text"],r["source_start"],r["source_end"],r["speaker_id"])
        g.require(contract["source"]["content_sha256"] == c["media_sha256"]
                  and [identity(r) for r in mt] == [identity(r) for r in contract["utterances"]], "native owner join")
        expected = [{"id":uid(r),"source_text":r["source_text"],"primary":r["machine_translated_text"],"speaker":r["speaker_id"],
                     "start":r["source_start"],"end":r["source_end"]} for r in mt]
        g.require(p["media_sha256"] == c["media_sha256"] and p["rows_sha256"] == g.digest(rows) and rows == expected, "prepared row drift")
        out.append((c, rows))
    return out


def vision_plan(media, prepared):
    from nvidia_transcribe.ninfer_messages_client import image_content_block
    jobs = []
    for c, _ in admitted_prepared(media, prepared):
        for i, frame in enumerate(c["frames"]):
            data = (Path(media)/c["language"]/frame["path"]).read_bytes()
            g.require(hashlib.sha256(data).hexdigest()==frame["sha256"], "frame bytes drift")
            req = g.request([{"role": "user", "content": [image_content_block(data),
                             {"type": "text", "text": g.VISION_PROMPT}]}], g.VISION_SCHEMA)
            jobs.append({"case": "B-"+c["language"], "arm": "frame-"+str(i), "kind": "vision", "targets": [],
                         "source_sha256": frame["sha256"], "request": req, "request_sha256": g.digest(req)})
    return {"schema": "issue84-final-vision/v1", "jobs": jobs, "physical_count": len({j["request_sha256"] for j in jobs})}


def window_rows(rows, start, end):
    # Entire owner must be within one constructed time interval; no splitting/cropping.
    return [r for r in rows if start <= r["start"] < r["end"] <= end+0.05]


def bridge_cases(media, prepared, vision_results, *, group_rows=None):
    """No construction scripts/expected labels or source gold enter the projection."""
    observations = {(r["case"], r["arm"]): r for r in vision_results}
    cases, gaps = [], []
    for c, rows in admitted_prepared(media, prepared):
        lang = c["language"]
        identifier = "B-"+lang
        frame_results = [observations[(identifier,"frame-"+str(i))] for i in range(3)]
        if group_rows is None:
            target_rows = window_rows(rows, 2*SEGMENT_S, 3*SEGMENT_S)
            groups = [window_rows(rows,i*SEGMENT_S,(i+1)*SEGMENT_S) for i in range(3)]
        else:
            groups = group_rows(c, rows)
            target_rows = groups[2] if groups else []
        if sum(map(len,groups)) != len(rows) or not target_rows:
            gaps.append({"case": identifier, "status": "BLOCKED_CROSS_WINDOW_OR_NO_TARGET"})
            continue
        # Use only formally admitted observed markers for the bridge. Diagnostic-only vision is not authoritative.
        values = [r["payload"] if r["terminal_valid"] else None for r in frame_results]
        target = values[2]
        known = bool(target and target["readability"]=="clear" and target["domain"].strip() and target["link"].strip())
        hints = []
        for i, v in enumerate(values[:2]):
            if not v or not v["literal"].strip():
                continue
            known_anchor = v["readability"]=="clear" and bool(v["domain"].strip()) and bool(v["link"].strip())
            associated = known and known_anchor and v["link"]==target["link"]
            hints.append(g.hint("frame-"+str(i),v["literal"],"Observed printed marker and literal; not spoken-source authority.",
                domain=v["domain"] if known_anchor else None, scene="scene-"+str(i), status="supported" if known_anchor else "unknown",
                association="supported" if associated else "unknown", modality=v["modality"], readability=v["readability"],
                targets=tuple(r["id"] for r in target_rows)))
        # Common raw observations stay available. Frame-derived domain/association is explicitly a synthetic marker proxy.
        cases.append({"id": identifier, "language": lang, "rows": rows, "targets": [r["id"] for r in target_rows],
            "target_scopes": {r["id"]: g.scope(target["domain"] if known else None,"scene-2","supported" if known else "unknown") for r in target_rows},
            "hints": hints, "strict_comparator": False})
        if not any(h["association"] == "supported" and h["scope"]["domain"] == (target["domain"] if known else None)
                   and h["modality"] in g.ELIGIBLE for h in hints):
            gaps.append({"case": identifier, "status": "NO_ADMISSIBLE_POSITIVE_OBSERVATION"})
    return cases, gaps


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "prepare"))
    p.add_argument("--output", required=True)
    p.add_argument("--media")
    p.add_argument("--registry")
    p.add_argument("--root")
    p.add_argument("--commit")
    p.add_argument("--confirm-live", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        build(a.output)
    else:
        g.require(a.confirm_live and a.registry and a.media and a.root and a.commit, "explicit native preparation admission required")
        from scripts.qualify_issue84_final import source
        prepare(a.media, a.output, a.registry, source(a))


if __name__ == "__main__":
    main()
