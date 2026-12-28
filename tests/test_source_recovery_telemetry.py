"""Unit tests for #167 T1: baseline source-recovery instrumentation and reconciliation."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest

from nvidia_transcribe.reasoning_uses import BUILT_IN
from nvidia_transcribe import (
    moss_generation_control,
    moss_recording,
    source_assessment,
    source_recovery as policy,
    source_recovery_runtime as rt,
    source_track,
)
from nvidia_transcribe.media import compute_file_sha256


def _write_wav(path: Path, duration_s: float = 20.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(round(duration_s * policy.RATE))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(policy.RATE)
        f.writeframes(b"\x00\x00" * nframes)
    return path


class _FakeLifecycle:
    def __init__(self):
        self.leases: list[str] = []

    @contextmanager
    def worker(self, *, resource_name: str, min_free_vram_mb: int = 0):
        self.leases.append(resource_name)
        yield


def _make_resources(tmp_path: Path):
    py = tmp_path / "python"
    py.write_bytes(b"fake-python")
    overlap_ckpt = tmp_path / "overlap.ckpt"
    overlap_ckpt.write_bytes(b"overlap")
    whisper_dir = tmp_path / "whisper"
    whisper_dir.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (whisper_dir / name).write_bytes(b"whisper")
    moss_dir = tmp_path / "moss"
    moss_dir.mkdir()
    (moss_dir / "config.json").write_bytes(b"{}")
    (moss_dir / "model.safetensors").write_bytes(b"moss")
    speech_ckpt = tmp_path / "speech.ckpt"
    speech_ckpt.write_bytes(b"speech")

    def res(name, adapter, ckpt, device="cpu"):
        return SimpleNamespace(
            name=name,
            adapter=adapter,
            device=device,
            checkpoint_path=str(ckpt),
            worker_python=str(py),
            model=name,
            fingerprint=lambda n=name: f"fp-{n}",
        )

    return {
        "speech_activity": res("speech_vad", "firered_vad", speech_ckpt, "cpu"),
        "source_overlap": res("overlap_cuda", "pyannote_powerset", overlap_ckpt, "cuda:0"),
        "source_challenger": res("whisper_cuda", "whisper_challenger", whisper_dir, "cuda:0"),
        "asr": res("moss_asr", moss_recording.ADAPTER, moss_dir, "cuda:0"),
    }


def _make_recording(media_wav: Path, duration_s: float, utterances: list[dict], *, asr_identity: dict):
    media_sha = compute_file_sha256(media_wav)
    raw_text = "".join(
        f"[{u['source_start']:.2f}][{u['speaker_id']}]{u['source_text']}[{u['source_end']:.2f}]"
        for u in utterances
    )
    gen = {
        "text": raw_text,
        "prompt_len": 100,
        "generated_tokens": 32,
        "max_new_tokens": 4096,
        "max_input_tokens": 131072,
    }
    source = {
        "path": str(media_wav),
        "duration_s": duration_s,
        "selected_audio_stream": 0,
        "content_sha256": media_sha,
    }
    return moss_recording.build_native_recording(
        source, "zh", asr_identity, gen, duration_s, media_sha,
    )


def test_worker_metrics_fresh_and_reused(tmp_path, monkeypatch):
    py = tmp_path / "python"
    py.write_bytes(b"py")
    ckpt = tmp_path / "overlap.ckpt"
    ckpt.write_bytes(b"ckpt")
    audio = _write_wav(tmp_path / "audio.wav", 4.0)
    resource = SimpleNamespace(
        name="overlap_cuda",
        adapter="pyannote_powerset",
        device="cuda:0",
        checkpoint_path=str(ckpt),
        worker_python=str(py),
        fingerprint=lambda: "fp-overlap",
    )
    lifecycle = _FakeLifecycle()

    def fake_run(argv, **kwargs):
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        out = Path(argv[argv.index("--output") + 1])
        out.write_text(json.dumps({
            "device": "cuda:0",
            "load_s": 0.42,
            "inference_s": 0.18,
            "result": {"duration_s": 4.0, "intervals": []},
        }), encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="ok", returncode=0)

    monkeypatch.setattr(rt.subprocess, "run", fake_run)
    identity = rt.worker_identity(resource)
    out_file = tmp_path / "overlap.json"

    fresh_metrics: dict = {}
    res = rt.worker(resource, identity, {"audio": str(audio)}, out_file, resume=True,
                    lifecycle=lifecycle, metrics=fresh_metrics)
    assert res["duration_s"] == 4.0
    assert fresh_metrics["status"] == "fresh"
    assert fresh_metrics["model_loaded"] is True
    assert fresh_metrics["model_load_s"] == 0.42
    assert fresh_metrics["inference_s"] == 0.18
    assert fresh_metrics["device"] == "cuda:0"
    assert fresh_metrics["adapter"] == "pyannote_powerset"
    assert fresh_metrics["total_s"] >= 0.0

    # Resume must reuse without calling subprocess or loading model.
    monkeypatch.setattr(rt.subprocess, "run", lambda *a, **k: pytest.fail("should reuse"))
    reused_metrics: dict = {}
    res2 = rt.worker(resource, identity, {"audio": str(audio)}, out_file, resume=True,
                     lifecycle=lifecycle, metrics=reused_metrics)
    assert res2 == res
    assert reused_metrics["status"] == "reused"
    assert reused_metrics["model_loaded"] is False
    assert reused_metrics["model_load_s"] == 0.0
    assert reused_metrics["inference_s"] == 0.0
    assert reused_metrics["reused_from_prior_run"] is False


def _setup_recover_env(tmp_path, monkeypatch, *, duration_s=20.0, utterances=None,
                       activity_speech=None, moss_mode="normal", challenger_confidence=None):
    media_wav = _write_wav(tmp_path / "episode.wav", duration_s)
    resources = _make_resources(tmp_path)
    lifecycle = _FakeLifecycle()

    monkeypatch.setattr(rt, "probe_media", lambda p, **k: SimpleNamespace(
        path=str(p), duration_s=duration_s, to_dict=lambda: {"path": str(p), "duration_s": duration_s},
    ))
    monkeypatch.setattr(moss_recording, "probe_media", lambda p, **k: SimpleNamespace(
        path=str(p), duration_s=round(wave.open(str(p), "rb").getnframes() / policy.RATE, 6),
        to_dict=lambda: {"path": str(p)},
    ))

    def fake_extract(src, *, start_s, duration_s, out_wav, audio_stream_index=0):
        data = Path(src).read_bytes()
        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
        Path(out_wav).write_bytes(data)
        with wave.open(str(out_wav), "rb") as f:
            return round(f.getnframes() / policy.RATE, 6)

    monkeypatch.setattr(rt, "extract_wav_segment", fake_extract)
    monkeypatch.setattr(moss_recording, "extract_wav_segment", fake_extract)

    def fake_worker_run(argv, **kwargs):
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        adapter = argv[argv.index("--adapter") + 1]
        inp = json.loads(Path(argv[argv.index("--input") + 1]).read_text(encoding="utf-8"))
        out = Path(argv[argv.index("--output") + 1])
        device = argv[argv.index("--device") + 1]
        if adapter == "pyannote_powerset":
            payload = {"device": device, "load_s": 0.31, "inference_s": 0.19,
                       "result": {"duration_s": duration_s, "intervals": []}}
        elif adapter == "whisper_challenger":
            res = {}
            item_inf = {}
            for item in inp["items"]:
                with wave.open(item["path"], "rb") as f:
                    dur = round(f.getnframes() / policy.RATE, 6)
                res[item["id"]] = {
                    "language": inp["language"],
                    "duration_s": dur,
                    "segments": [{"id": "0", "source_text": "魔音", "source_start": 0.2, "source_end": min(dur, 1.2),
                                  **(challenger_confidence or {})}],
                }
                item_inf[item["id"]] = 0.05
            payload = {"device": device, "load_s": 0.55, "inference_s": round(0.05 * len(inp["items"]), 4),
                       "item_inference_s": item_inf, "result": res}
        else:
            raise AssertionError(f"Unexpected adapter {adapter}")
        out.write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    def fake_moss_run(argv, **kwargs):
        if "--identity" in argv:
            return SimpleNamespace(stdout=json.dumps({"python": "3.13"}), stderr="", returncode=0)
        if "--batch-input" in argv:
            spec = json.loads(Path(argv[argv.index("--batch-input") + 1]).read_text(encoding="utf-8"))
            batch_out = Path(argv[argv.index("--batch-output") + 1])
            hotwords = spec.get("hotwords", [])
            results = {}
            item_ids = []
            for item in spec["items"]:
                if moss_mode == "rejected":
                    text = "malformed unparseable output"
                else:
                    text = "[0.20][S01]魔音[1.00]"
                item_payload = {
                    "id": item["id"],
                    "audio_sha256": item["audio_sha256"],
                    "text": text,
                    "prompt_len": 100,
                    "generated_tokens": 32,
                    "max_new_tokens": int(item["max_new_tokens"]),
                    "generation_control": {"policy": moss_generation_control.POLICY, "status": "completed"},
                    "max_input_tokens": 131072,
                    "prompt": "p",
                    "hotwords": hotwords,
                    "device": "cuda:0",
                    "dtype": "torch.bfloat16",
                    "load_s": 0.0,
                    "inference_s": 0.44,
                }
                if item.get("output"):
                    Path(item["output"]).write_text(json.dumps(item_payload, ensure_ascii=False), encoding="utf-8")
                results[item["id"]] = item_payload
                item_ids.append(item["id"])
            batch_payload = {
                "device": "cuda:0",
                "dtype": "torch.bfloat16",
                "load_s": 1.11,
                "item_ids": item_ids,
                "results": results,
                "peak_allocated_bytes": 1024,
                "peak_reserved_bytes": 2048,
            }
            batch_out.write_text(json.dumps(batch_payload, ensure_ascii=False), encoding="utf-8")
            return SimpleNamespace(stdout="", stderr="", returncode=0)
        out = Path(argv[argv.index("--output") + 1])
        max_tok = int(argv[argv.index("--max-new-tokens") + 1])
        hotwords = json.loads(argv[argv.index("--hotwords") + 1])
        if moss_mode == "rejected":
            text = "malformed unparseable output"
            gen_ctrl = {"policy": moss_generation_control.POLICY, "status": "completed"}
        else:
            text = "[0.20][S01]魔音[1.00]"
            gen_ctrl = {"policy": moss_generation_control.POLICY, "status": "completed"}
        payload = {
            "text": text,
            "prompt_len": 100,
            "generated_tokens": 32,
            "max_new_tokens": max_tok,
            "generation_control": gen_ctrl,
            "max_input_tokens": 131072,
            "prompt": "p",
            "hotwords": hotwords,
            "device": "cuda:0",
            "dtype": "torch.bfloat16",
            "load_s": 1.11,
            "inference_s": 0.44,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    def fake_run(argv, **kwargs):
        if "--adapter" in argv:
            return fake_worker_run(argv, **kwargs)
        return fake_moss_run(argv, **kwargs)

    monkeypatch.setattr(rt.subprocess, "run", fake_run)

    asr_identity = moss_recording._resource_identity(resources["asr"])
    utts = utterances if utterances is not None else [
        {"id": "event-00001", "speaker_id": "S01", "source_start": 1.0, "source_end": 3.0, "source_text": "我们出发吧"},
    ]
    recording = _make_recording(media_wav, duration_s, utts, asr_identity=asr_identity)
    speech_ivs = activity_speech if activity_speech is not None else [[1.0, 3.0], [10.0, 13.0]]
    activity = {
        "schema": source_assessment.ACTIVITY_SCHEMA,
        "audio_sha256": recording["native_dialogue"]["audio_sha256"],
        "decoded_duration_s": duration_s,
        "resource_identity": {"model": "firered"},
        "event_intervals": {"speech": speech_ivs, "music": [], "singing": []},
    }

    def fake_assess(rec, *, media_path, resource, output_dir, resume=True, prior=None):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "speech-activity.raw.json").write_text(
            json.dumps({"activity": activity}), encoding="utf-8",
        )
        return source_assessment.assess_native_dialogue(rec, activity), "computed"

    monkeypatch.setattr(rt, "assess_recording_activity", fake_assess)
    return media_wav, resources, lifecycle, recording


@pytest.mark.parametrize("caption_text", ["魔音", "回家"])
def test_pending_caption_leaves_an_ordinary_recovered_occurrence_intact(tmp_path, monkeypatch, caption_text):
    from nvidia_transcribe.burned_caption_reader import READER_NAME, TEXT_POLICY

    media, resources, lifecycle, recording = _setup_recover_env(
        tmp_path, monkeypatch, activity_speech=[[.2, 1.0], [3.0, 5.0]],
        challenger_confidence={"avg_logprob": -.1, "no_speech_prob": .05},
        utterances=[{"speaker_id": "S01", "source_start": 3.0, "source_end": 5.0, "source_text": "我们出发吧"}],
    )
    out_dir = tmp_path / "job"
    out_dir.mkdir()
    reader = {
        "text_policy": TEXT_POLICY, "media_sha256": recording["source"]["content_sha256"], "captions": [
            {"id": "ordinary", "start_s": 3.0, "end_s": 5.0, "segment_kind": "dialogue_caption",
             "reading": {"kind": "dialogue", "status": "admitted", "text": "我们出发吧"}},
            {"id": "ordinary-gap", "start_s": 1.0, "end_s": 1.5, "segment_kind": "dialogue_caption",
             "reading": {"kind": "dialogue", "status": "admitted", "text": "带上钥匙"}},
            {"id": "pending", "start_s": .2, "end_s": 1.0, "segment_kind": "dialogue_caption",
             "reading": {"kind": "other", "status": "pending_corroboration", "text": caption_text}},
        ],
    }
    (out_dir / READER_NAME).write_text(json.dumps(reader), encoding="utf-8")
    alignment = source_track.align(recording["utterances"], [
        {"id": "ordinary", "start": 3.0, "end": 5.0, "text": "我们出发吧"},
        {"id": "ordinary-gap", "start": 1.0, "end": 1.5, "text": "带上钥匙"},
    ], "zh")
    alignment.update(recording_sha256=source_track.digest(recording), track={
        "origin": "burned_in_caption", "reader_path": READER_NAME, "reader_sha256": source_track.digest(reader),
    })

    result, report, _ = rt.recover_source(
        recording, media_path=media, resources=resources, lifecycle=lifecycle,
        output_dir=out_dir, track_alignment=alignment,
    )
    assert [r["source_text"] for r in recording["utterances"]] == ["我们出发吧"]
    missed = {c["cue_id"] for c in report["source_track"]["missed_lines"]}
    assert missed == {"ordinary-gap"}
    assert "alignment_artifact" not in report["source_track"]
    assert [r["source_text"] for r in result["utterances"]] == ["魔音", "我们出发吧"]
    assert "caption_cue_id" not in result["utterances"][0]["source_lineage"]["evidence"]


def test_burned_caption_handoff_reaches_review_delivery_and_resume(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from specialist_fakes import install_mt, resources as specialist_resources
    from test_burned_caption_reader import _StubClient, _detection, _make_segments
    from test_recording_review import Model, decisions

    from nvidia_transcribe import cli, presentation, recognition_hints, subtitle_pipeline
    from nvidia_transcribe import burned_caption_reader as reader
    from nvidia_transcribe.caption_context import CAPTION_FOCUS, CAPTION_QUESTION

    ordinary = ["门外有人", "我们出发吧", "马车到了", "把灯点上", "路上小心", "先吃点东西",
                "明天见面", "你来得正好", "我在这里等你", "把门关好"]
    utterances = [{"speaker_id": "S01", "source_text": text, "source_start": s, "source_end": e}
                  for text, s, e in [("闯关", .6, 1.), ("别担心", 2., 2.8),
                                    *[(text, 4. + 2*i, 5. + 2*i) for i, text in enumerate(ordinary)]]]
    media, bindings, lifecycle, native = _setup_recover_env(
        tmp_path, monkeypatch, duration_s=25.0, utterances=utterances, activity_speech=[
            [u["source_start"], u["source_end"]] for u in utterances
        ], challenger_confidence={"avg_logprob": -.1, "no_speech_prob": .05},
    )
    recording = tmp_path / "recording.contract.json"
    recording.write_text(json.dumps(native), encoding="utf-8")
    bindings.update(specialist_resources())
    monkeypatch.setattr(cli, "load_model_resources", lambda _: SimpleNamespace(
        roles=bindings, resolve=lambda role, **_: bindings[role],
        reasoning=BUILT_IN, check_reasoning_installed=lambda: None,
    ))
    monkeypatch.setattr(cli, "ModelLifecycle", lambda: lifecycle)
    monkeypatch.setattr(presentation, "observe_media", lambda *_a, **_k: None)
    monkeypatch.setattr(recognition_hints, "source_tracks", lambda *_a, **_k: [])
    monkeypatch.setattr(recognition_hints, "propose", lambda *_a, **_k: ([], {"status": "no_candidate"}))

    owner, unresolved = [u["id"] for u in native["utterances"][:2]]
    texts = ["魔音", "守住北门", *ordinary]
    caps = [f"cap-{i:02d}" for i in range(len(texts))]
    ordinary_gaps = [("gap-a", 7, 9, 0, "gap-a"), ("gap-b", 14, 18, 1, "gap-b")]
    crops = _make_segments(tmp_path, [*(
        (cid, round(u["source_start"]*5), round(u["source_end"]*5), i % 3, cid)
        for i, (cid, u) in enumerate(zip(caps, utterances, strict=True))
    ), *ordinary_gaps])
    caption_client = _StubClient({
        **{cid: {"text": text, "kind": "other" if i < 2 else "dialogue", "language": "zh"}
           for i, (cid, text) in enumerate(zip(caps, texts, strict=True))},
        "gap-a": {"text": "带上钥匙", "kind": "dialogue", "language": "zh"},
        "gap-b": {"text": "收拾行李", "kind": "dialogue", "language": "zh"},
    })

    def acquire(_media, *, output_dir, language, utterances, resume, **_kwargs):
        doc = reader.read_burned_captions(
            client=caption_client, media_sha256=native["source"]["content_sha256"],
            source_language=language, detection=_detection(), segments=crops, crop_root=tmp_path,
            checkpoint_path=output_dir / reader.CHECKPOINT_NAME, utterances=utterances, resume=resume,
        )
        rt.atomic(output_dir / reader.READER_NAME, doc)
        return {**doc, "path": reader.READER_NAME, "sha256": source_track.digest(doc)}

    monkeypatch.setattr(reader, "acquire_burned_captions", acquire)
    english = {u["id"]: f"Ordinary line {i}." for i, u in enumerate(native["utterances"])}
    english.update({owner: "An eerie voice.", unresolved: "Don't worry."})
    mt_calls = install_mt(monkeypatch, english)

    def propose(target, payload):
        uid = target["utterance_id"]
        if uid != owner:
            return {"corrected_text": english[uid]}
        if "supplementary_observations" not in payload:
            return {"corrected_text": "A strange voice.", "evidence_request": {
                "kind": "visual", "reference_id": owner, "question": CAPTION_QUESTION,
                "focus": CAPTION_FOCUS, "reason": "Check the literal subtitle.",
            }}
        return {"corrected_text": "An uncanny voice."}

    review_client = Model(propose, lambda payload, _: decisions(payload))
    monkeypatch.setattr(subtitle_pipeline, "managed_text_client", lambda *_a, **_k: nullcontext(review_client))
    out = tmp_path / "job"
    args = ["generate-subtitles", str(media), "--recording-contract", str(recording), "--output-dir", str(out),
            "--source-language", "zh", "--target-language", "en", "--translator", "specialist",
            "--translation-review", "balanced", "--adaptive-semantics", "off", "--signs", "off",
            "--series-glossary", "off", "--formats", "srt,ass"]
    assert cli.main(args) == 0
    selected = json.loads((out / "translated.contract.json").read_bytes())
    quality = selected["source_quality"]["source_track"]
    effective = json.loads((out / quality["alignment_artifact"]).read_bytes())
    initial = json.loads((out / source_track.NAME).read_bytes())
    assert source_track.digest(effective) == quality["alignment_sha256"] != source_track.digest(initial)
    assert effective["track"]["supplemental_cue_ids"] == [caps[0]]
    acquisition = selected["source_interpretation"]["acquisition"]
    investigated = {r["cue_id"] for w in acquisition["windows"] for r in w["reasons"]
                    if r["kind"] == "burned_caption_check"}
    assert investigated == set(caps[:2])
    assert {w["reasons"][0]["cue_id"] for w in acquisition["windows"]} == {"gap-a", "gap-b"}
    assert selected["source_quality"]["source_recovery"]["telemetry"]["reconciliation"]["audio_adjudication"]["status"] == "skipped_no_nominations"
    assert selected["source_interpretation"]["native_utterances"] == native["utterances"]
    selected_by_id = {u["id"]: u for u in selected["utterances"]}
    assert selected_by_id[owner]["source_text"] == "魔音"
    assert selected_by_id[unresolved]["source_text"] == "别担心"
    prompts = [p for p in review_client.calls if "target_utterances" in p and "supplementary_observations" in p]
    assert len(prompts) == 1
    review_input = json.dumps(review_client.calls, ensure_ascii=False)
    assert "守住北门" not in review_input
    observed, = prompts[0]["supplementary_observations"]
    literal, = observed["visible_text"]
    assert (observed["source_track_alignment_sha256"], literal["literal_text"], literal["cue_ids"]) == (
        quality["alignment_sha256"], "魔音", [caps[0]],
    )
    assert literal["authority"] == "editorial_source_track_not_speech"
    comparison, = [p for p in review_client.calls if "ordered_passage" in p]
    assert literal["caption_id"] in json.dumps(comparison)
    assert selected["translation_review"]["status"] == "completed"
    assert selected_by_id[owner]["translated_text"] == "An uncanny voice."
    assert selected_by_id[unresolved]["translated_text"] == "Don't worry."
    files = list(out.glob("*.srt")) + list(out.glob("*.ass"))
    assert len(files) == 2
    delivered = {p: p.read_bytes() for p in files}
    assert all(b"An uncanny voice." in data and b"Don't worry." in data for data in delivered.values())
    acquisition_count = (len(caption_client.calls), len(mt_calls), len(review_client.calls))

    assert cli.main(args) == 0
    assert (len(caption_client.calls), len(mt_calls), len(review_client.calls)) == acquisition_count
    assert {p: p.read_bytes() for p in files} == delivered
    resumed = json.loads((out / "translated.contract.json").read_bytes())
    assert resumed["utterances"] == selected["utterances"]
    assert resumed["source_quality"]["source_track"]["alignment_sha256"] == quality["alignment_sha256"]
    crops = resumed["source_quality"]["source_recovery"]["telemetry"]["items"]
    for stage in ("moss_crops", "challenger_crops"):
        assert crops[stage]["fresh"] == 0 and crops[stage]["reused"] > 0

    assert cli.main(["generate-subtitles", "--re-render", "--output-dir", str(out),
                     "--episode-stem", "episode", "--translation-review", "off", "--formats", "srt,ass"]) == 0
    assert (len(caption_client.calls), len(mt_calls), len(review_client.calls)) == acquisition_count
    assert {p: p.read_bytes() for p in files} == delivered


def test_recover_source_telemetry_windows_items_and_resume(tmp_path, monkeypatch):
    utts = [
        {"id": "event-00001", "speaker_id": "S01", "source_start": 1.0, "source_end": 3.0, "source_text": "印性很烈"},
    ]
    media_wav, resources, lifecycle, recording = _setup_recover_env(
        tmp_path, monkeypatch, duration_s=20.0, utterances=utts,
        activity_speech=[[1.0, 3.0], [10.0, 14.0]],
    )
    cues = [
        {"id": "cue-00001", "start": 1.0, "end": 3.0, "text": "阴险狠毒", "card": False},
        {"id": "cue-00002", "start": 10.0, "end": 14.0, "text": "这里有一句漏掉的台词", "card": False},
    ]
    alignment = source_track.align(recording["utterances"], cues, "zh")
    alignment["recording_sha256"] = source_track.digest(recording)
    alignment["track"] = {"origin": "burned_in_caption"}

    out_dir = tmp_path / "job"
    result, report, _ = rt.recover_source(
        recording, media_path=media_wav, resources=resources, lifecycle=lifecycle,
        output_dir=out_dir, resume=True, track_alignment=alignment,
    )
    sr_report = report["source_recovery"]
    tel = sr_report["telemetry"]
    assert tel["schema"] == rt.TELEMETRY_SCHEMA

    # Timing attribution covers all required buckets.
    timings = tel["timings_s"]
    for key in ("extract_decode_s", "lifecycle_admission_s", "worker_start_s",
                "model_load_s", "worker_start_model_load_s", "inference_s",
                "validation_s", "adjudication_s", "write_s", "total_wall_s"):
        assert key in timings and timings[key] >= 0.0
    assert timings["model_load_s"] >= 1.11  # at least one MOSS load + overlap/challenger
    assert timings["inference_s"] >= 0.44

    # Window accounting distinguishes track-funded vs shared windows.
    win = tel["windows"]
    assert win["track_funded"] == 1
    assert win["shared"] == 1
    assert win["total"] == 2
    assert win["shared_budget"] == policy.MAX_WINDOWS
    assert win["shared_remaining"] == policy.MAX_WINDOWS - 1

    # Item totals track fresh, reused, deferred, and unavailable items.
    # Under T3, event-00001's existing track-window observation is already undecisive on the
    # same geometry ([0.0, 4.0] vs [0.5, 3.5], delta 0.5s < 0.75s), so no redundant requery occurs.
    items = tel["items"]
    assert items["moss_crops"] == {"total": 2, "fresh": 2, "reused": 0, "deferred": 0, "unavailable": 0}
    assert items["challenger_crops"] == {"total": 2, "fresh": 2, "reused": 0, "deferred": 0, "unavailable": 0}
    assert items["adjudication_disputes"]["selected"] == 0
    assert items["adjudication_disputes"]["fresh"] == 0
    assert items["totals"]["fresh"] == 4
    assert items["totals"]["reused"] == 0
    assert report["source_track"]["audio_adjudication"]["disposition_counts"]["no_useful_further_check"] == 1

    # Reconciliation confirms selected runtime, scheduling, and audio-adjudication file/report parity.
    rec = tel["reconciliation"]
    assert rec["reconciled"] is True
    assert rec["audio_adjudication"] == {
        "status": "ran",
        "artifact_present": True,
        "report_present": True,
        "reconciled": True,
    }
    assert rec["selected_runtime"]["source_challenger"]["device"] == "cuda:0"
    assert rec["selected_runtime"]["asr"]["adapter"] == moss_recording.ADAPTER

    # Durable telemetry.json exists and includes per-crop MOSS attribution.
    run_dirs = [p for p in (out_dir / "source-recovery").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    tel_file = run_dirs[0] / rt.TELEMETRY_NAME
    assert tel_file.is_file()
    persisted = json.loads(tel_file.read_text(encoding="utf-8"))
    assert len(persisted["per_crop_moss"]) == 2
    assert {c["budget"] for c in persisted["per_crop_moss"]} == {"track", "shared"}

    # Second run with resume=True reuses all crops and loads zero models.
    _, report2, _ = rt.recover_source(
        recording, media_path=media_wav, resources=resources, lifecycle=lifecycle,
        output_dir=out_dir, resume=True, track_alignment=alignment,
    )
    tel2 = report2["source_recovery"]["telemetry"]
    assert tel2["model_load_counts"]["total"] == 0
    assert tel2["items"]["moss_crops"]["reused"] == 2
    assert tel2["items"]["moss_crops"]["fresh"] == 0
    assert tel2["items"]["challenger_crops"]["reused"] == 2
    assert tel2["items"]["totals"]["fresh"] == 0
    assert tel2["items"]["totals"]["reused"] == 4
    assert tel2["reconciliation"]["reconciled"] is True


def test_reconciliation_explains_missing_adjudication_when_shared_budget_exhausted(tmp_path, monkeypatch):
    # Create MAX_WINDOWS + 2 uncovered speech gaps so shared budget is completely exhausted.
    duration_s = 120.0
    utts = [
        {"id": "event-00001", "speaker_id": "S01", "source_start": 1.0, "source_end": 3.0, "source_text": "印性很烈"},
    ]
    speech = [[1.0, 3.0]] + [[float(6 + i * 7), float(9 + i * 7)] for i in range(policy.MAX_WINDOWS + 2)]
    media_wav, resources, lifecycle, recording = _setup_recover_env(
        tmp_path, monkeypatch, duration_s=duration_s, utterances=utts, activity_speech=speech,
    )
    cues = [{"id": "cue-00001", "start": 1.0, "end": 3.0, "text": "阴险狠毒", "card": False}] + [
        {"id": f"cue-{i + 2:05d}", "start": float(6 + i * 7), "end": float(9 + i * 7),
         "text": f"漏掉的台词第{i}句", "card": False}
        for i in range(policy.MAX_WINDOWS + 2)
    ]
    alignment = source_track.align(recording["utterances"], cues, "zh")
    alignment["recording_sha256"] = source_track.digest(recording)
    alignment["track"] = {"origin": "burned_in_caption"}

    out_dir = tmp_path / "job"
    _, report, _ = rt.recover_source(
        recording, media_path=media_wav, resources=resources, lifecycle=lifecycle,
        output_dir=out_dir, resume=True, track_alignment=alignment,
    )
    tel = report["source_recovery"]["telemetry"]
    assert tel["windows"]["track_funded"] == 1
    assert tel["windows"]["shared"] == policy.MAX_WINDOWS
    assert tel["windows"]["shared_remaining"] == 0
    assert tel["windows"]["deferred"] >= 2
    # Under T3/X1, adjudication reuses existing tight-crop evidence (0 new crops needed).
    assert tel["reconciliation"]["audio_adjudication"] == {
        "status": "ran",
        "artifact_present": True,
        "report_present": True,
        "reconciled": True,
    }
    assert tel["items"]["adjudication_disputes"]["fresh"] == 0
    assert tel["model_load_counts"]["audio_adjudication"] == 0
    assert tel["reconciliation"]["reconciled"] is True
    assert tel["reconciliation"]["artifacts"]["audio-adjudication.json"] == {"present": True, "expected": True}


def test_dedicated_adjudication_budget_prevents_starvation_when_shared_budget_exhausted(tmp_path, monkeypatch):
    from nvidia_transcribe import audio_adjudication

    # Exhaust shared_window_budget with MAX_WINDOWS + 2 uncovered speech gaps, while
    # also having a disputed nomination flanked by neighbors 4s away so it needs a
    # wider neighbor crop (delta >= MIN_GEOMETRY_DELTA_S) rather than reusing the tight track crop.
    duration_s = 140.0
    utts = [
        {"id": "event-00001", "speaker_id": "S01", "source_start": 1.0, "source_end": 2.0, "source_text": "你好"},
        {"id": "event-00002", "speaker_id": "S01", "source_start": 5.5, "source_end": 7.0, "source_text": "印性很烈"},
        {"id": "event-00003", "speaker_id": "S01", "source_start": 10.5, "source_end": 11.5, "source_text": "再见"},
    ]
    speech = [[1.0, 2.0], [5.5, 7.0], [10.5, 11.5]] + [
        [float(16 + i * 7), float(19 + i * 7)] for i in range(policy.MAX_WINDOWS + 2)
    ]
    media_wav, resources, lifecycle, recording = _setup_recover_env(
        tmp_path, monkeypatch, duration_s=duration_s, utterances=utts, activity_speech=speech,
    )
    cues = [
        {"id": "cue-00001", "start": 1.0, "end": 2.0, "text": "你好", "card": False},
        {"id": "cue-00002", "start": 5.5, "end": 7.0, "text": "阴险狠毒", "card": False},
        {"id": "cue-00003", "start": 10.5, "end": 11.5, "text": "再见", "card": False},
    ] + [
        {"id": f"cue-{i + 4:05d}", "start": float(16 + i * 7), "end": float(19 + i * 7),
         "text": f"漏掉的台词第{i}句", "card": False}
        for i in range(policy.MAX_WINDOWS + 2)
    ]
    alignment = source_track.align(recording["utterances"], cues, "zh")
    alignment["recording_sha256"] = source_track.digest(recording)
    alignment["track"] = {"origin": "burned_in_caption"}

    out_dir = tmp_path / "job"
    _, report, _ = rt.recover_source(
        recording, media_path=media_wav, resources=resources, lifecycle=lifecycle,
        output_dir=out_dir, resume=True, track_alignment=alignment,
    )
    tel = report["source_recovery"]["telemetry"]
    assert tel["windows"]["shared"] == policy.MAX_WINDOWS
    assert tel["windows"]["shared_remaining"] == 0
    assert tel["windows"]["adjudication_budget"] == audio_adjudication.DEDICATED_ADJUDICATION_BUDGET
    assert tel["reconciliation"]["scheduling"]["remaining_adjudication_budget"] == (
        audio_adjudication.DEDICATED_ADJUDICATION_BUDGET
    )
    assert tel["items"]["adjudication_disputes"]["fresh"] == 1
    assert tel["reconciliation"]["reconciled"] is True


def test_telemetry_counts_rejected_moss_crop_as_unavailable_and_no_track_reconciles(tmp_path, monkeypatch):
    media_wav, resources, lifecycle, recording = _setup_recover_env(
        tmp_path, monkeypatch, duration_s=20.0, moss_mode="rejected",
    )
    out_dir = tmp_path / "job"
    _, report, _ = rt.recover_source(
        recording, media_path=media_wav, resources=resources, lifecycle=lifecycle,
        output_dir=out_dir, resume=True, track_alignment=None,
    )
    tel = report["source_recovery"]["telemetry"]
    assert tel["windows"]["track_funded"] == 0
    assert tel["windows"]["shared"] == 1
    assert tel["items"]["moss_crops"] == {"total": 1, "fresh": 0, "reused": 0, "deferred": 0, "unavailable": 1}
    assert tel["items"]["totals"]["unavailable"] == 1
    assert tel["items"]["totals"]["fresh"] == 1  # challenger only; rejected MOSS is not double-counted
    assert tel["reconciliation"]["audio_adjudication"] == {
        "status": "skipped_no_source_track",
        "artifact_present": False,
        "report_present": False,
        "reconciled": True,
    }
    assert tel["reconciliation"]["reconciled"] is True
