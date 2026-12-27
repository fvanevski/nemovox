"""CPU-only Studio API checks; no model, FFmpeg, or network service needed."""
from __future__ import annotations

import json
from pathlib import Path
import os
import signal
import subprocess
import sys
import time
from urllib.parse import unquote, urlsplit

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from nvidia_transcribe.studio_api import JobRunner, Options, StudioConfig, _remote_url, _srt_cues, create_app
from nvidia_transcribe.media import MediaInspectionError


@pytest.fixture(autouse=True)
def fake_media_probe(monkeypatch: pytest.MonkeyPatch):
    # Studio startup now reconciles real systemd units. This is a CPU-only
    # TestClient suite: no test may query or mutate host systemd resources.
    # Individual supervisor-wiring tests override the stub explicitly.
    monkeypatch.setattr(JobRunner, "_reconcile_idle_models",
                        staticmethod(lambda: None))
    # Asset availability is a host boundary; the route still resolves the
    # actual selected registry and validates language and request ownership.
    from nvidia_transcribe.model_resources import load_model_resources
    registry = load_model_resources(environ={})
    class InstalledRegistry:
        check_reasoning_installed = staticmethod(lambda: None)

        def resolve(self, role, **kwargs):
            return registry.resolve(role)
    monkeypatch.setattr("nvidia_transcribe.studio_api.load_model_resources", lambda: InstalledRegistry())
    # The existing Studio tests use synthetic files. Explicit media-probe tests
    # below independently exercise the real ffprobe parser and API validation.
    monkeypatch.setattr(
        "nvidia_transcribe.studio_api.inspect_audio_streams",
        lambda path: [{"index": 0, "codec": "aac", "channels": 2, "sample_rate_hz": 48000,
                       "container_index": 1, "language": "eng", "title": "Main"}],
    )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    media = tmp_path / "allowed"
    media.mkdir()
    (media / "sample.webm").write_bytes(b"synthetic media placeholder")
    (media / "recording.contract.json").write_text('{"utterances": []}', encoding="utf-8")
    secret = tmp_path / "outside"
    secret.mkdir()
    (secret / "private.webm").write_bytes(b"not allowed")
    settings = StudioConfig(job_root=tmp_path / "jobs", upload_root=tmp_path / "uploads",
                            media_roots=(media,), python="python")
    app = create_app(settings)
    monkeypatch.setattr(app.state.runner.executor, "submit", lambda *a, **kw: None)
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request": "1"}) as c:
        yield c, media, secret, settings
    app.state.runner.executor.shutdown(wait=False, cancel_futures=True)


def test_health_and_media_roots(client):
    c, media, _secret, _ = client
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/media").json()["items"][0]["path"] == str(media)
    paths = {x["name"] for x in c.get("/api/media", params={"path": str(media)}).json()["items"]}
    assert {"sample.webm", "recording.contract.json"}.issubset(paths)


def test_path_traversal_is_denied(client):
    c, _media, secret, _ = client
    assert c.get("/api/media", params={"path": str(secret)}).status_code == 403
    assert c.post("/api/jobs", json={"source": {"kind": "path", "value": str(secret / "private.webm")},
                                      "task": "transcription", "options": {"source_language": "en"}}).status_code == 403


def test_job_submission_and_preview(client):
    c, media, _secret, settings = client
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles",
        "options": {"source_language": "zh", "translator": "specialist", "translation_review": "off"},
    })
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["state"] == "queued"
    root = settings.job_root / job["id"]
    output = root / "output"
    output.mkdir()
    (output / "demo.en.srt").write_text(
        "1\n00:00:01,200 --> 00:00:03,400\nHello from the demo!\n", encoding="utf-8"
    )
    cues = c.get("/api/jobs/" + job["id"] + "/preview").json()["cues"]
    assert cues == [{"start": 1.2, "end": 3.4, "text": "Hello from the demo!"}]
    artifacts = c.get("/api/jobs/" + job["id"] + "/artifacts").json()
    assert any(x["name"] == "demo.en.srt" for x in artifacts)
    assert c.get("/api/jobs/" + job["id"] + "/artifact/output/demo.en.srt").status_code == 200
    assert c.get("/api/jobs/" + job["id"] + "/artifact/../../outside/private.webm").status_code in (403, 404)


@pytest.mark.parametrize("extension", [".srt", ".ass"])
def test_artifact_links_url_encode_reserved_and_unicode_filenames(client, extension):
    """Export and ASS URLs must survive URL delimiters in original media stems."""
    c, media, _secret, settings = client
    # The default specialist route now requires a known spoken language.
    # Use an English contract to exercise the actual same-language bypass
    # without acquiring translation resources; leave the default backend intact.
    (media / "recording.contract.json").write_text(
        json.dumps({"source_language": "en", "utterances": []}), encoding="utf-8")
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles",
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    output = settings.job_root / job_id / "output"
    output.mkdir()
    filename = "Episode #1? 50% 日本語.en" + extension
    payload = b"1\n00:00:00,000 --> 00:00:02,000\nSynthetic cue\n"
    (output / filename).write_bytes(payload)

    items = c.get(f"/api/jobs/{job_id}/artifacts").json()
    artifact = next(a for a in items if a["name"] == filename)
    assert artifact["path"] == "output/" + filename  # display/path metadata stays unescaped
    url = artifact["url"]
    parsed = urlsplit(url)
    assert not parsed.query and not parsed.fragment
    assert unquote(parsed.path).endswith("/artifact/output/" + filename)
    for token in ("%20", "%23", "%3F", "%25", "%E6%97%A5"):
        assert token in url
    downloaded = c.get(url)
    assert downloaded.status_code == 200, downloaded.text
    assert downloaded.content == payload


def test_invalid_options_and_bad_url(client):
    c, media, *_ = client
    assert c.post("/api/jobs", json={
        "source": {"kind": "path", "value": str(media / "sample.webm")},
        "task": "subtitles", "options": {"translator": "none"},
    }).status_code == 422
    assert c.post("/api/jobs", json={
        "source": {"kind": "url", "value": "http://127.0.0.1:8000/admin"},
        "task": "transcription", "options": {"source_language": "en"},
    }).status_code == 422


def test_parse_srt():
    assert _srt_cues("1\n00:00:02,000 --> 00:00:04,125\nLine one\nLine two\n")[0] == {
        "start": 2.0, "end": 4.125, "text": "Line one\nLine two",
    }


def test_upload_and_extension_rejection(client):
    c, _media, _secret, settings = client
    bad = c.post("/api/media/upload", files={"media_file": ("notes.txt", b"hello", "text/plain")})
    assert bad.status_code == 422

    ok = c.post("/api/media/upload", files={"media_file": ("clip.webm", b"synthetic-webm-bytes", "video/webm")})
    assert ok.status_code == 200
    payload = ok.json()
    uploaded = Path(payload["path"])
    assert uploaded.is_file()
    assert uploaded.parent == settings.upload_root.resolve()
    assert payload["size_bytes"] == len(b"synthetic-webm-bytes")

    sub = c.post("/api/jobs", json={"source": {"kind": "upload", "value": str(uploaded)}, "task": "transcription", "options": {"source_language": "en"}})
    assert sub.status_code == 202


def test_interrupted_job_persistence_and_contract_media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    media = tmp_path / "allowed"
    media.mkdir()
    clip = media / "clip.webm"
    clip.write_bytes(b"synthetic-clip")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_clip = outside / "secret.webm"
    secret_clip.write_bytes(b"secret-clip")

    contract_ok = media / "recording.contract.json"
    contract_ok.write_text(json.dumps({"source": {"path": str(clip)}, "utterances": []}), encoding="utf-8")
    contract_bad_dir = media / "sub"
    contract_bad_dir.mkdir()
    contract_bad = contract_bad_dir / "recording.contract.json"
    contract_bad.write_text(json.dumps({"source": {"path": str(secret_clip)}, "utterances": []}), encoding="utf-8")

    job_root = tmp_path / "jobs"
    for jid, state in [("a" * 32, "running"), ("b" * 32, "queued"), ("c" * 32, "complete")]:
        jdir = job_root / jid
        jdir.mkdir(parents=True)
        (jdir / "job.json").write_text(json.dumps({
            "id": jid,
            "state": state,
            "stage": "Working",
            "progress": 50,
            "request": {"source": {"kind": "path", "value": str(clip)}, "task": "transcription", "options": {}},
            "source_path": str(clip),
            "created_at": 100.0,
            "updated_at": 100.0,
            "error": None,
        }), encoding="utf-8")

    settings = StudioConfig(job_root=job_root, upload_root=tmp_path / "uploads", media_roots=(media,), python="python")
    app = create_app(settings)
    monkeypatch.setattr(app.state.runner.executor, "submit", lambda *a, **kw: None)
    try:
        with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request": "1"}) as c:
            assert c.get("/api/jobs/" + ("a" * 32)).json()["state"] == "interrupted"
            assert c.get("/api/jobs/" + ("b" * 32)).json()["state"] == "interrupted"
            assert c.get("/api/jobs/" + ("c" * 32)).json()["state"] == "complete"
            assert len(c.get("/api/jobs").json()) == 3

            r1 = c.post("/api/jobs", json={"source": {"kind": "contract", "value": str(contract_ok)}, "task": "subtitles", "options": {"translator": "specialist", "source_language": "en", "translation_review": "off"}})
            assert r1.status_code == 202
            j1 = r1.json()["id"]
            assert c.get(f"/api/jobs/{j1}/media").status_code == 200

            (job_root / j1 / "asr").mkdir()
            (job_root / j1 / "asr" / "transcript.txt").write_text("hello", encoding="utf-8")
            (job_root / j1 / "asr" / "recording.contract.json").write_text("{}", encoding="utf-8")
            art_names = {x["name"] for x in c.get(f"/api/jobs/{j1}/artifacts").json()}
            assert {"transcript.txt", "recording.contract.json"}.issubset(art_names)

            r2 = c.post("/api/jobs", json={"source": {"kind": "contract", "value": str(contract_bad)}, "task": "subtitles", "options": {"translator": "specialist", "source_language": "en", "translation_review": "off"}})
            assert r2.status_code == 202
            assert c.get(f"/api/jobs/{r2.json()['id']}/media").status_code == 404
    finally:
        app.state.runner.executor.shutdown(wait=False, cancel_futures=True)


def test_cancel_process_group_and_env_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os
    import signal
    import sys
    import time

    media = tmp_path / "allowed"
    media.mkdir()
    clip = media / "clip.webm"
    clip.write_bytes(b"synthetic-clip")

    # Fake CLI script that spawns a child sleeper process, captures args, and sleeps until SIGTERM.
    fake_cli_dir = tmp_path / "fake_pkg" / "nvidia_transcribe"
    fake_cli_dir.mkdir(parents=True)
    (fake_cli_dir / "__init__.py").write_text("", encoding="utf-8")
    pid_file = tmp_path / "child.pid"
    args_file = tmp_path / "args.json"
    (fake_cli_dir / "cli.py").write_text(
        "import json, os, pathlib, subprocess, sys, time\n"
        f"pathlib.Path({str(args_file)!r}).write_text(json.dumps(dict(args=sys.argv[1:], asr=os.getenv('ASR_BASE_URL'), text_url=os.getenv('TEXT_BASE_URL'), resource_config=os.getenv('NEMOVOX_MODEL_RESOURCES'))))\n"
        "if sys.argv[1] == 'process-media':\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"    pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake_pkg"))
    monkeypatch.setenv("ASR_BASE_URL", "http://127.0.0.1:9190/v1")
    monkeypatch.setenv("TEXT_BASE_URL", "http://127.0.0.1:9788/v1")
    monkeypatch.setenv("NEMOVOX_MODEL_RESOURCES", str(tmp_path / "model-resources.local.json"))

    settings = StudioConfig(
        job_root=tmp_path / "jobs",
        upload_root=tmp_path / "uploads",
        media_roots=(media,),
        python=sys.executable,
    )
    app = create_app(settings)
    try:
        with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request": "1"}) as c:
            res = c.post("/api/jobs", json={"source": {"kind": "path", "value": str(clip)}, "task": "transcription", "options": {"source_language": "en"}})
            assert res.status_code == 202
            job_id = res.json()["id"]

            for _ in range(40):
                if pid_file.exists():
                    break
                time.sleep(0.05)
            assert pid_file.exists()
            child_pid = int(pid_file.read_text())
            recorded_args = json.loads(args_file.read_text())
            assert "--base-url" not in recorded_args["args"]
            assert "--text-url" not in recorded_args["args"]
            assert recorded_args["text_url"] == "http://127.0.0.1:9788/v1"
            assert recorded_args["asr"] == "http://127.0.0.1:9190/v1"
            assert recorded_args["resource_config"] == str(tmp_path / "model-resources.local.json")

            cancel_res = c.post(f"/api/jobs/{job_id}/cancel")
            assert cancel_res.status_code == 200

            state = None
            for _ in range(40):
                state = c.get(f"/api/jobs/{job_id}").json()["state"]
                if state == "cancelled":
                    break
                time.sleep(0.1)
            assert state == "cancelled"

            # A killed orphan can remain a zombie under a non-reaping PID 1.
            # Require termination, not reaping by an unrelated init process.
            # A live (including stopped or sleeping) child still fails.
            terminated = False
            for _ in range(20):
                try:
                    stat = Path(f"/proc/{child_pid}/stat").read_text()
                except FileNotFoundError:
                    terminated = True
                    break
                if stat.rsplit(")", 1)[1].split()[0] == "Z":
                    terminated = True
                    break
                time.sleep(0.05)
            assert terminated
            log_lines = c.get(f"/api/jobs/{job_id}/logs").json()["lines"]
            assert any("STAGE: Transcribing audio and speakers" in line for line in log_lines)
    finally:
        app.state.runner.executor.shutdown(wait=False, cancel_futures=True)


@pytest.mark.parametrize("text,count",[
    ("[1][S01]测试对话[2]",100),
    ("[1][S01][2]",100),
    ("[1][S01]测试对话[2][3][S01",4096),
])
def test_contract_import_rejects_supplementary_recording(client,text,count):
    from nvidia_transcribe.moss_recording import build_native_recording
    c,media,_secret,settings=client
    g={"text":text,"generated_tokens":count,"max_new_tokens":4096,
       "prompt_len":200,"max_input_tokens":131072}
    observation=build_native_recording({"path":"crop.wav"},"zh",{"model":"test"},
                                      g,30.,"audio",supplementary=True)
    path=media/"recording.contract.json"
    path.write_text(json.dumps(observation))
    response=c.post("/api/jobs",json={
        "source":{"kind":"contract","value":str(path)},"task":"transcription"})
    assert response.status_code==422,response.text
    assert "Supplementary MOSS observation" in response.json()["detail"]


@pytest.mark.parametrize("metadata",[
    {"source_interpretation":{}},
    {"native_dialogue":42},
    {"model_provenance":[]},
])
def test_invalid_contract_authority_is_a_client_error(client,metadata):
    c,media,_secret,_settings=client
    path=media/"recording.contract.json"
    path.write_text(json.dumps({"utterances":[],**metadata}))
    response=c.post("/api/jobs",json={
        "source":{"kind":"contract","value":str(path)},"task":"transcription"})
    assert response.status_code==422,response.text


def test_contract_transcription_import_and_empty_contract(client):
    c, media, _secret, settings = client
    contract = media / "recording.contract.json"
    original = {
        "source": {"path": str(media / "sample.webm")},
        "source_language": "zh",
        "language_provenance": "explicit",
        "utterances": [
            {"id": "utt-1", "source_text": "你好", "speaker_id": "SPK_0",
             "source_start": 1.0, "source_end": 2.5},
            {"id": "utt-2", "source_text": "没有时间", "speaker_id": "SPK_1",
             "source_start": None, "source_end": None},
        ],
    }
    contract.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(contract)}, "task": "transcription"
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    c.app.state.runner._run(job_id)
    assert c.get(f"/api/jobs/{job_id}").json()["state"] == "complete"
    imported = settings.job_root / job_id / "asr" / "recording.contract.json"
    assert json.loads(imported.read_text(encoding="utf-8")) == original
    assert imported.read_bytes() == contract.read_bytes()  # faithful, unmodified import
    transcript = (settings.job_root / job_id / "asr" / "transcript.txt").read_text(encoding="utf-8")
    assert "你好" in transcript and "没有时间" in transcript and "[untimed -> untimed]" in transcript
    preview = c.get(f"/api/jobs/{job_id}/preview").json()
    assert preview["kind"] == "transcript"
    assert [(x["utterance_id"], x["text"]) for x in preview["cues"]] == [
        ("utt-1", "你好"), ("utt-2", "没有时间")
    ]
    artifacts = c.get(f"/api/jobs/{job_id}/artifacts").json()
    assert {x["name"] for x in artifacts} >= {"recording.contract.json", "transcript.txt"}
    for item in artifacts:
        assert c.get(item["url"]).status_code == 200
    assert json.loads(contract.read_text(encoding="utf-8")) == original

    contract.write_text('{"utterances": []}', encoding="utf-8")
    empty_response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(contract)}, "task": "transcription"
    })
    assert empty_response.status_code == 202
    empty_job = empty_response.json()["id"]
    c.app.state.runner._run(empty_job)
    assert c.get(f"/api/jobs/{empty_job}").json()["state"] == "complete"
    assert c.get(f"/api/jobs/{empty_job}/preview").json() == {"kind": "transcript", "cues": []}
    assert "No utterances in source contract" in (
        settings.job_root / empty_job / "asr" / "transcript.txt"
    ).read_text(encoding="utf-8")

    contract.write_text('{"utterances": [{"id":"broken"}]}', encoding="utf-8")
    invalid = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(contract)}, "task": "transcription"
    })
    assert invalid.status_code == 422


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="Linux process-group inspection required")
def test_cancel_cleans_descendant_after_group_leader_exits(tmp_path: Path):
    """A reaped Popen leader is not proof that its SIGTERM-resistant child exited."""
    ready = tmp_path / "ready.pid"
    child_script = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(ready)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    leader_script = (
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', {child_script!r}],"
        " stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,"
        " stderr=subprocess.DEVNULL)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", leader_script],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.025)
        assert ready.is_file()
        process.wait(timeout=3)
        assert process.poll() is not None  # Regression: the old code returned early.
        assert JobRunner._group_has_live_members(process.pid)
        JobRunner._terminate_process_group(process)
        assert not JobRunner._group_has_live_members(process.pid)
    finally:
        if JobRunner._group_has_live_members(process.pid):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=3)



def test_app_creation_does_not_reconcile_another_running_server(tmp_path: Path):
    """Import/app construction is read-only; exclusive startup owns reconciliation."""
    root = tmp_path / "jobs"
    job_dir = root / ("d" * 32)
    job_dir.mkdir(parents=True)
    record = {
        "id": "d" * 32, "state": "running", "stage": "Transcribing", "progress": 25,
        "request": {"source": {"kind": "path", "value": str(tmp_path / "sample.webm")},
                    "task": "transcription", "options": {}},
        "source_path": str(tmp_path / "sample.webm"),
        "created_at": 1.0, "updated_at": 1.0, "error": None,
    }
    record_file = job_dir / "job.json"
    record_file.write_text(json.dumps(record), encoding="utf-8")
    settings = StudioConfig(
        job_root=root, upload_root=tmp_path / "uploads", media_roots=(tmp_path,),
        python=sys.executable,
    )
    first = create_app(settings)
    second = create_app(settings)
    # Constructing a second app, including during a separate module import,
    # cannot change the running owner's persisted job record.
    assert json.loads(record_file.read_text(encoding="utf-8")) == record
    try:
        with TestClient(first, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request": "1"}) as owner_client:
            assert owner_client.get(f"/api/jobs/{record['id']}").json()["state"] == "interrupted"
            with pytest.raises(RuntimeError, match="already owned"):
                with TestClient(second, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request": "1"}):
                    pass
            assert owner_client.get(f"/api/jobs/{record['id']}").json()["state"] == "interrupted"
    finally:
        # A rejected lifespan never entered shutdown, so close its idle pool.
        second.state.runner.executor.shutdown(wait=True)



def test_cancel_and_completion_have_serialized_terminal_state(client):
    c, media, _secret, settings = client
    runner = c.app.state.runner

    def new_running_job():
        response = c.post("/api/jobs", json={
            "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
            "task": "transcription", "options": {"source_language": "en"},
        })
        assert response.status_code == 202
        job_id = response.json()["id"]
        runner.update(job_id, state="running", stage="Preparing media")
        return job_id

    cancelled = new_running_job()
    response = c.post(f"/api/jobs/{cancelled}/cancel")
    assert response.status_code == 200
    with pytest.raises(InterruptedError, match="Cancelled"):
        runner._complete_if_not_cancelled(cancelled)
    assert runner.get(cancelled)["state"] == "running"
    assert runner.get(cancelled)["stage"] == "Cancelling"

    completed = new_running_job()
    runner._complete_if_not_cancelled(completed)
    after = c.post(f"/api/jobs/{completed}/cancel")
    assert after.status_code == 200
    assert after.json()["state"] == "complete"
    assert after.json()["stage"] == "Complete"
    assert runner.get(completed)["state"] == "complete"



@pytest.mark.parametrize("transition", ["update", "complete", "cancel", "stage"])
def test_job_status_snapshot_serialized_against_atomic_replacement(client, monkeypatch, transition):
    """Pause after opening the real inode; writers must wait until the read ends."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from nvidia_transcribe import studio_review

    c, media, _, settings = client
    runner = c.app.state.runner
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "transcription", "options": {"source_language": "en"},
    })
    assert response.status_code == 202
    job_id = response.json()["id"]
    runner.update(job_id, state="running", stage="Preparing media", progress=2)
    job_file = settings.job_root / job_id / "job.json"
    opened = Event()
    release = Event()

    class GatedOS:
        def __getattr__(self, name):
            return getattr(os, name)

        def open(self, path, *args, **kwargs):
            fd = os.open(path, *args, **kwargs)
            if Path(path) == job_file and not opened.is_set():
                opened.set()
                if not release.wait(10):
                    os.close(fd)
                    raise AssertionError("Test did not release the status reader")
            return fd

    # Patch only the reader's os binding, not the process-global os.open.
    # read_owned still performs its original regular-file/link/ctime checks.
    monkeypatch.setattr(studio_review, "os", GatedOS())

    def write():
        if transition == "update":
            runner.update(job_id, progress=8)
        elif transition == "complete":
            runner._complete_if_not_cancelled(job_id)
        elif transition == "cancel":
            runner.cancel(job_id)
        else:
            runner._stage_event(job_id, "asr", "running")

    with ThreadPoolExecutor(max_workers=2) as pool:
        snapshot = pool.submit(c.get, "/api/jobs/" + job_id)
        try:
            assert opened.wait(10), "Status read did not open the real job inode"
            # This is a deterministic concurrency assertion, not a sleep or
            # probabilistic stress test. On the old implementation it fails.
            acquired = runner._lock.acquire(blocking=False)
            if acquired:
                runner._lock.release()
            assert not acquired, "Job reader must hold the writer lock across the open inode"
            writer = pool.submit(write)
        finally:
            release.set()
        old = snapshot.result(timeout=10)
        writer.result(timeout=10)
    assert old.status_code == 200
    assert old.json()["state"] == "running"
    assert old.json()["stage"] == "Preparing media"
    assert old.json()["progress"] == 2
    current = c.get("/api/jobs/" + job_id)
    assert current.status_code == 200
    if transition == "update":
        assert current.json()["progress"] == 8
    elif transition == "complete":
        assert current.json()["state"] == "complete"
    elif transition == "cancel":
        assert current.json()["stage"] == "Cancelling"
    else:
        assert current.json()["stage_history"][-1]["id"] == "asr"
        assert current.json()["stage_history"][-1]["status"] == "running"


def test_job_status_still_rejects_linked_metadata(client):
    c, media, _, settings = client
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "transcription", "options": {"source_language": "en"},
    })
    assert response.status_code == 202
    job_id = response.json()["id"]
    job_file = settings.job_root / job_id / "job.json"
    link = settings.job_root / "linked-metadata"
    os.link(job_file, link)
    try:
        assert c.get("/api/jobs/" + job_id).status_code == 404
    finally:
        link.unlink()
    assert c.get("/api/jobs/" + job_id).status_code == 200


def test_audio_inspection_authorization_and_stream_index_validation(client, monkeypatch):
    c, media, secret, _ = client
    source = {"kind": "path", "value": str(media / "sample.webm")}
    tracks = [
        {"index": 0, "container_index": 1, "codec": "aac",
         "channels": 2, "sample_rate_hz": 48000, "language": "fra", "title": "French"},
        {"index": 1, "container_index": 3, "codec": "eac3",
         "channels": 6, "sample_rate_hz": 48000, "language": "eng", "title": "English"},
    ]
    monkeypatch.setattr("nvidia_transcribe.studio_api.inspect_audio_streams",
                        lambda path: tracks)
    response = c.post("/api/media/inspect", json=source)
    assert response.status_code == 200, response.text
    assert response.json() == {"audio_streams": tracks}
    assert c.post("/api/media/inspect", json={
        "kind": "path", "value": str(secret / "private.webm")}).status_code == 403
    assert c.post("/api/media/inspect", json={
        "kind": "contract", "value": str(media / "recording.contract.json")}).status_code == 422
    allowed = c.post("/api/jobs", json={
        "source": source, "task": "transcription", "options": {"source_language": "fr", "audio_stream": 1}})
    assert allowed.status_code == 202, allowed.text
    rejected = c.post("/api/jobs", json={
        "source": source, "task": "transcription", "options": {"source_language": "fr", "audio_stream": 2}})
    assert rejected.status_code == 422


def test_glossary_metadata_explains_series_specific_examples(client):
    c, _media, _secret, _settings = client
    entries = c.get("/api/glossaries").json()
    assert any("A Will Eternal" in e["name"] and e["characters"] and e["terms"]
               for e in entries)
    assert any("French example" in e["name"] and e["notes"] for e in entries)
    assert all("path" in e and "notes" in e for e in entries)


def test_audio_stream_parser_uses_audio_only_indices(monkeypatch, tmp_path):
    from nvidia_transcribe import media as media_module
    clip = tmp_path / "episode.mkv"
    clip.write_bytes(b"synthetic media")
    payload = {"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "hevc"},
        {"index": 1, "codec_type": "audio", "codec_name": "aac",
         "channels": 2, "sample_rate": "48000",
         "tags": {"language": "fra", "title": "French"}},
        {"index": 2, "codec_type": "subtitle", "codec_name": "ass"},
        {"index": 3, "codec_type": "audio", "codec_name": "eac3",
         "channels": 6, "sample_rate": "48000", "tags": {"language": "eng"}},
    ]}
    monkeypatch.setattr(media_module.subprocess, "check_output",
                        lambda *args, **kwargs: json.dumps(payload))
    records = media_module.inspect_audio_streams(clip)
    assert [x["index"] for x in records] == [0, 1]
    assert [x["container_index"] for x in records] == [1, 3]
    assert records[0]["language"] == "fra"



@pytest.mark.parametrize("options", [
    {"translator": "openai_chat", "translation_review": "balanced"},
    {"translator": "openai_chat", "translation_review": "off"},
    {"refinement": "balanced"}, {"refinement": "off"},
    {"text_url": "http://localhost:9999/v1"}, {"text_model": "foreign"},
    {"translation_review_resource": "foreign"}, {"visual_inspection_resource": "foreign"},
])
def test_studio_rejects_retired_reasoning_options(client, options):
    c, media, _, settings = client
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles", "options": options,
    })
    assert response.status_code == 422
    assert not list(settings.job_root.glob("*/job.json"))


def test_adaptive_layout_defaults_and_retired_condensation_rejection(client):
    from nvidia_transcribe.studio_api import JobRequest, Options
    from pydantic import ValidationError
    assert Options().ass_layout == "auto"
    assert Options(ass_layout="standard").ass_layout == "standard"
    assert Options(ass_layout="raised_main").ass_layout == "raised_main"
    with pytest.raises(ValidationError, match="condensation has been removed"):
        Options(condense_high_cps=True)
    c, media, _secret, settings = client
    request = {"source":{"kind":"contract","value":str(media/"recording.contract.json")},
               "task":"subtitles","options":{"translator":"specialist","source_language":"en","translation_review":"off"}}
    assert JobRequest.model_validate(request).options.ass_layout == "auto"
    response = c.post("/api/jobs",json=request)
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    persisted = json.loads((settings.job_root/job_id/"job.json").read_text())
    assert persisted["request"]["options"]["ass_layout"] == "auto"
    assert "condense_high_cps" not in persisted["request"]["options"]
    output = settings.job_root/job_id/"output"
    output.mkdir()
    (output/"demo.en.ass").write_text("[Script Info]\n")
    (output/"presentation.observations.json").write_text("{}")
    row = {"occurrence_id":"one","display_event_id":3,"display_interval":[1.2,3.4],
           "disposition":"displayed","text":"Selected text","lane":1}
    (output/"subtitles.metadata.json").write_text(json.dumps({
        "files":{"ass":str(output/"demo.en.ass"),
                 "presentation_observations":str(output/"presentation.observations.json")},
        "cue_lineage":[row,{**row,"occurrence_id":"two"}],
        "presentation":{"layout":"auto","status":"measured"},
        "subtitles":{"ass_overflow_cues":0}}))
    preview = c.get(f"/api/jobs/{job_id}/preview").json()
    assert preview["kind"] == "subtitles"
    assert preview["cues"] == [{"start":1.2,"end":3.4,"text":"Selected text","utterance_id":"one","lane":1}]
    assert preview["presentation"]["status"] == "measured"
    assert any(a["name"]=="presentation.observations.json"
               for a in c.get(f"/api/jobs/{job_id}/artifacts").json())


@pytest.mark.parametrize("current_metadata", [False, True])
def test_preview_preserves_srt_fallback_without_complete_ass_event_identity(client, current_metadata):
    """Existing archived ASS/SRT jobs and incomplete current ledgers remain previewable."""
    c, media, _secret, settings = client
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles", "options": {"translator": "specialist", "source_language": "en", "translation_review": "off"},
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    output = settings.job_root / job_id / "output"
    output.mkdir()
    (output / "demo.en.ass").write_text("[Script Info]\n", encoding="utf-8")
    (output / "demo.en.srt").write_text(
        "1\n00:00:01,200 --> 00:00:03,400\nRetained dialogue.\n", encoding="utf-8")
    # The base renderer emitted occurrence lineage without display_event_id.
    row = {"occurrence_id": "one", "display_interval": [1.0, 3.8],
           "disposition": "displayed", "text": "Retained dialogue.", "lane": 0}
    metadata = {"cue_lineage": [row], "subtitles": {"ass_displayed_cues": 1}}
    if current_metadata:
        metadata["presentation"] = {"layout": "auto", "status": "measured"}
        metadata["files"] = {"ass":str(output/"demo.en.ass"), "srt":str(output/"demo.en.srt")}
        metadata["cue_lineage"].insert(0, {**row, "occurrence_id": "other", "display_event_id": 0})
    (output / "subtitles.metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    preview = c.get(f"/api/jobs/{job_id}/preview")
    assert preview.status_code == 200, preview.text
    payload = preview.json()
    assert payload["kind"] == "subtitles"
    assert payload["cues"] == [{"start": 1.2, "end": 3.4, "text": "Retained dialogue."}]
    assert payload["ass_cues"] is None


@pytest.mark.parametrize("formats", [("srt","ass"), ("srt",)])
def test_preview_and_artifacts_follow_latest_render_not_stale_files(client, formats):
    from nvidia_transcribe.subtitle_pipeline import SubtitlePipelineConfig, generate_subtitles
    from nvidia_transcribe.subtitles import SubtitleConfig

    c, media, _secret, settings = client
    response = c.post("/api/jobs", json={
        "source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles", "options": {"translator": "specialist", "source_language": "en", "translation_review": "off"},
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    output = settings.job_root/job_id/"output"
    output.mkdir()
    (output/"translated.contract.json").write_text(json.dumps({
        "source":{"duration_s":10.0},
        "utterances":[{"id":"one","source_start":1.0,"source_end":1.2,
                        "translated_text":"Hello."}]}))
    generate_subtitles(output_dir=output,config=SubtitlePipelineConfig(
        re_render_only=True,episode_stem="a-old",
        subtitles=SubtitleConfig(ass_layout="standard")))
    current = generate_subtitles(output_dir=output,config=SubtitlePipelineConfig(
        re_render_only=True,episode_stem="z-current",formats=formats,
        subtitles=SubtitleConfig(ass_layout="raised_main",min_display_s=2.0)))
    assert (output/"a-old.en.ass").is_file() and (output/"a-old.en.srt").is_file()
    preview = c.get(f"/api/jobs/{job_id}/preview")
    assert preview.status_code == 200, preview.text
    payload = preview.json()
    assert payload["cues"] == [{"start":1.0,"end":3.0,"text":"Hello."}]
    assert payload["adaptive_admission"] == current["adaptive_admission"]
    assert payload["adaptive_admission"]["constituent_srt_lines"]["applied"] == 0
    assert payload["adaptive_admission"]["schedule_aware_dwell"]["state"] == (
        "no_guarded_gain" if "ass" in formats else "requires_both_formats")
    if "ass" in formats:
        assert payload["ass_cues"] == [{"start":1.0,"end":3.0,"text":"Hello.",
                                        "utterance_id":"one","lane":0}]
    else:
        assert payload["ass_cues"] is None
        assert current["cue_lineage"] == []
        assert current["subtitles"]["ass_displayed_cues"] == 0
    artifacts = c.get(f"/api/jobs/{job_id}/artifacts").json()
    names = {a["name"] for a in artifacts if a["name"].endswith((".srt",".ass"))}
    assert names == {f"z-current.en.{fmt}" for fmt in formats}


def test_yaml_glossary_dependency_is_declared_for_cli_and_studio():
    """Clean installs must supply the YAML reader used by both runtime surfaces."""
    import tomllib

    manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
    metadata = tomllib.loads(manifest.read_text(encoding="utf-8"))
    requirements = metadata["project"]["dependencies"]
    assert any(item.lower().replace("-", "").startswith("pyyaml") for item in requirements)


def test_english_studio_subtitles_do_not_require_specialist_checkpoint(client, monkeypatch):
    """Same-language subtitles do not depend on an unused specialist resource."""
    c, media, _secret, _settings = client

    def forbidden_resource_probe():
        raise AssertionError("English-to-English job does not require specialist MT")

    monkeypatch.setattr("nvidia_transcribe.studio_api.load_model_resources", forbidden_resource_probe)
    result = c.post("/api/jobs", json={
        "source": {"kind": "path", "value": str(media / "sample.webm")},
        "task": "subtitles",
        "options": {"source_language": "en", "target_language": "en",
                    "translator": "specialist", "translation_review": "balanced"},
    })
    assert result.status_code == 202, result.text


def test_invalid_glossaries_do_not_disable_valid_entries(client, monkeypatch, tmp_path):
    """One malformed optional glossary must not turn all discovery into HTTP 500."""
    from nvidia_transcribe import studio_api
    from nvidia_transcribe.refinement import load_glossary

    root = tmp_path / "configs" / "glossaries"
    root.mkdir(parents=True)
    (root / "good.json").write_text(json.dumps({
        "title": "Valid Example", "characters": ["Esteban"],
        "terms": ["Golden Condor"], "notes": "A valid example",
    }), encoding="utf-8")
    (root / "bad-null.json").write_text("null", encoding="utf-8")
    (root / "bad-scalar.json").write_text("42", encoding="utf-8")
    (root / "bad-list-shape.yaml").write_text("characters: not-a-list\n", encoding="utf-8")
    (root / "bad-syntax.yaml").write_text("characters: [unfinished\n", encoding="utf-8")
    monkeypatch.setattr(studio_api, "PROJECT", tmp_path)

    c, _media, _secret, _settings = client
    response = c.get("/api/glossaries")
    assert response.status_code == 200, response.text
    records = response.json()
    assert len(records) == 1 and records[0]["name"] == "Valid Example"
    assert records[0]["characters"] == ["Esteban"]
    with pytest.raises(ValueError, match="must contain a mapping or list"):
        load_glossary(root / "bad-null.json")
    with pytest.raises(ValueError, match="character and term fields must be lists"):
        load_glossary(root / "bad-list-shape.yaml")



def test_studio_reconciliation_occurs_only_after_owner_start(tmp_path, monkeypatch):
    """Constructing a secondary app must not mutate model service state."""
    observed = []
    monkeypatch.setattr(JobRunner, "_reconcile_idle_models",
                        staticmethod(lambda: observed.append("recover")))
    settings = StudioConfig(job_root=tmp_path / "jobs", upload_root=tmp_path / "uploads",
                            media_roots=(tmp_path,), python=sys.executable)
    app = create_app(settings)
    assert observed == []
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request": "1"}) as c:
        assert c.get("/api/health").status_code == 200
        assert observed == ["recover"]
    app.state.runner.executor.shutdown(wait=True)


def test_studio_reconciles_owned_units_after_abrupt_cli_exit(tmp_path, monkeypatch):
    """SIGKILLed child leaves its own unit; supervisor must reconcile."""
    from nvidia_transcribe import studio_api

    observed = []
    monkeypatch.setattr(JobRunner, "_reconcile_idle_models",
                        staticmethod(lambda: observed.append("recover")))
    monkeypatch.setattr(JobRunner, "_terminate_process_group",
                        staticmethod(lambda _process: observed.append("group_cleaned")))

    class DeadCLI:
        pid = 424242
        returncode = -signal.SIGKILL
        def poll(self):
            return self.returncode

    monkeypatch.setattr(studio_api.subprocess, "Popen", lambda *a, **kw: DeadCLI())
    settings = StudioConfig(job_root=tmp_path / "jobs", upload_root=tmp_path / "uploads",
                            media_roots=(tmp_path,), python=sys.executable)
    runner = JobRunner(settings)
    job_id = "a" * 32
    root = settings.job_root / job_id
    root.mkdir()
    (root / "job.json").write_text(json.dumps({
        "id": job_id, "state": "running", "stage": "ASR", "progress": 8,
        "error": None, "created_at": 0.0, "updated_at": 0.0,
    }), encoding="utf-8")
    try:
        with pytest.raises(RuntimeError, match="failed \\(exit -9\\)"):
            runner._command(job_id, ["process-media", "synthetic.wav"],
                            "Transcribing audio and speakers", 8)
        assert observed == ["group_cleaned", "recover"]
        assert runner._processes == {}
    finally:
        runner.executor.shutdown(wait=True)



def test_normal_api_defaults_match_cli_and_preserve_explicit_backend_choice():
    from nvidia_transcribe.studio_api import Options
    defaults=Options()
    assert (defaults.translator,defaults.translation_review)==("specialist","balanced")
    assert defaults.source_language == "auto"
    assert "refinement" not in defaults.model_dump() and defaults.ass_layout == "auto"
    assert not {"chunk_policy","chunk_seconds","context_seconds","alignment_fallback","speaker_embeddings","asr_mode"}.intersection(defaults.model_dump())
    assert Options(translator="none").translation_review=="off"
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Options(translator="swiftu")
    with pytest.raises(ValidationError):
        Options(translator="openai_chat",translation_review="balanced")
    assert Options(translation_review="off").translation_review=="off"

def test_a_missing_reasoning_resource_is_refused_before_the_job_starts(client, monkeypatch, tmp_path):
    from nvidia_transcribe.model_resources import load_model_resources
    config = tmp_path / "resources.json"
    config.write_text(json.dumps({"version": 1, "reasoning": {"comparison": {"resource": "other"}},
        "resources": {"other": {"adapter": "basalt", "endpoint": "http://127.0.0.1:18082/v1", "model": "chat",
            "engine_path": "/missing/b", "runtime_config_path": "/missing/c", "runtime_cwd": "/missing",
            "checkpoint_path": "/missing/m"}}}))
    registry = load_model_resources(config, environ={})
    class Registry:
        check_reasoning_installed = staticmethod(registry.check_reasoning_installed)

        def resolve(self, role, **kwargs):
            return registry.resolve(role)
    monkeypatch.setattr("nvidia_transcribe.studio_api.load_model_resources", lambda: Registry())
    c, media, _, _ = client
    response = c.post("/api/jobs", json={"source": {"kind": "path", "value": str(media/"sample.webm")},
                                         "task": "subtitles", "options": {"source_language": "ja"}})
    assert response.status_code == 422 and "other" in response.json()["detail"]


def test_new_media_requires_explicit_language(client):
    c, media, _, _ = client
    source = {"kind": "path", "value": str(media / "sample.webm")}
    rejected = c.post("/api/jobs", json={"source": source, "task": "transcription"})
    assert rejected.status_code == 422
    assert "language" in rejected.json()["detail"].lower()

def test_selected_studio_admission_and_language_boundary(client, monkeypatch):
    c, media, _, _ = client
    calls = []
    from nvidia_transcribe.model_resources import load_model_resources
    registry = load_model_resources(environ={})
    class Registry:
        check_reasoning_installed = staticmethod(lambda: None)

        def resolve(self, role, **kwargs):
            calls.append((role, kwargs))
            return registry.resolve(role)
    monkeypatch.setattr("nvidia_transcribe.studio_api.load_model_resources", lambda: Registry())
    src={"kind":"path","value":str(media/"sample.webm")}
    assert c.post("/api/jobs",json={"source":src,"task":"subtitles","options":{"source_language":"ja"}}).status_code==202
    assert [role for role, _ in calls]==["primary_translation","fallback_translation","translation_review"]
    assert all(kw=={"require_local_paths":True} for _,kw in calls)
    calls.clear()
    unsupported=c.post("/api/jobs",json={"source":src,"task":"subtitles","options":{"source_language":"ko"}})
    assert unsupported.status_code==422
    assert calls==[]
    assert c.post("/api/jobs",json={"source":src,"task":"subtitles","options":{"source_language":"ko","translator":"riva"}}).status_code==422
    assert calls==[]


@pytest.mark.parametrize("practical", [False, True])
def test_optional_narrative_json_reaches_child_cli_without_resource_substitution(client, monkeypatch, practical):
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig

    c, media, _, settings = client
    registry = load_model_resources(environ={})
    resources = []
    class Registry:
        check_reasoning_installed = staticmethod(lambda: None)

        def resolve(self, role, **kwargs):
            resources.append((role, kwargs))
            return registry.resolve(role)
    monkeypatch.setattr("nvidia_transcribe.studio_api.load_model_resources", lambda: Registry())
    path = media / "recording.contract.json"
    path.write_text(json.dumps({"source_language": "fr", "utterances": []}), encoding="utf-8")
    controls = ({"version": 1, "staged_selection": True, "comparison_context": "practical"}
        if practical else {"version": 1, "narrative_context": "progressive", "narrative_reconcile": True,
            "staged_selection": True, "comparison_context": "source", "continuity_smoothing": True})
    request = {"source": {"kind": "contract", "value": str(path)}, "task": "subtitles",
               "options": {"source_language": "fr", "semantic_processing": controls}}
    bad = {**request, "options": {**request["options"], "semantic_processing":
        {**controls, "staged_selection": False}}}
    assert c.post("/api/jobs", json=bad).status_code == 422
    assert not resources
    result = c.post("/api/jobs", json=request)
    assert result.status_code == 202, result.text
    assert resources == [(role, {"require_local_paths": True}) for role in
                         ("primary_translation", "fallback_translation", "translation_review")]
    job = result.json()
    job_id = job["id"]
    effective = SemanticProcessingConfig.from_mapping(controls)
    assert job["request"]["options"]["semantic_processing"] == effective.as_dict()
    commands = []
    def command(actual_job_id, args, stage, progress):
        assert actual_job_id == job_id
        commands.append(args)
        config_path = Path(args[args.index("--semantic-config") + 1])
        assert config_path == settings.job_root / job_id / "semantic-processing.json"
        assert config_path.stat().st_mode & 0o777 == 0o600
        assert SemanticProcessingConfig.from_file(config_path) == effective
        assert args[args.index("--translator") + 1] == "specialist"
    monkeypatch.setattr(c.app.state.runner, "_command", command)
    c.app.state.runner._run(job_id)
    assert c.get(f"/api/jobs/{job_id}").json()["state"] == "complete"
    assert len(commands) == 1 and commands[0][0] == "generate-subtitles"


def test_default_specialist_contract_requires_known_language_and_resolves_bound_roles(client, monkeypatch):
    """A missing contract language cannot silently select an MT direction."""
    from nvidia_transcribe.model_resources import load_model_resources

    c, media, _, _ = client
    path = media / "recording.contract.json"
    registry = load_model_resources(environ={})
    calls = []

    class Registry:
        check_reasoning_installed = staticmethod(lambda: None)

        def resolve(self, role, **kwargs):
            calls.append((role, kwargs))
            return registry.resolve(role)

    monkeypatch.setattr("nvidia_transcribe.studio_api.load_model_resources", lambda: Registry())
    request = {"source": {"kind": "contract", "value": str(path)}, "task": "subtitles"}
    invalid = c.post("/api/jobs", json=request)
    assert invalid.status_code == 422
    assert "admitted only" in invalid.json()["detail"]
    assert calls == []

    path.write_text(json.dumps({"source_language": "fr", "utterances": []}), encoding="utf-8")
    assert c.post("/api/jobs", json=request).status_code == 202
    assert calls == [(role, {"require_local_paths": True}) for role in
                     ("primary_translation", "fallback_translation", "translation_review")]


@pytest.mark.parametrize("host", ["rebind.evil.example", "localhost.evil.example", "127.0.0.1.evil.example"])
def test_untrusted_host_denied_before_routes(client, host):
    c, _, _, settings = client
    assert c.get("/api/media", headers={"Host": host}).status_code == 400
    assert c.post("/api/media/upload", headers={"Host": host},
                  files={"media_file": ("clip.webm", b"x", "video/webm")}).status_code == 400
    assert list(settings.upload_root.iterdir()) == []


@pytest.mark.parametrize("origin", ["https://evil.example", "http://localhost:9999", "null", ""])
def test_foreign_origin_mutations_denied(client, origin):
    c, _, _, settings = client
    before = list(settings.job_root.glob("*/job.json"))
    for path, kwargs in [
        ("/api/media/upload", {"files": {"media_file": ("clip.webm", b"x", "video/webm")}}),
        ("/api/jobs", {"json": {}}),
        ("/api/jobs/" + "a" * 32 + "/cancel", {}),
        ("/api/media/inspect", {"json": {}}),
    ]:
        assert c.post(path, headers={"Origin": origin}, **kwargs).status_code == 403
    assert list(settings.upload_root.iterdir()) == []
    assert list(settings.job_root.glob("*/job.json")) == before


def test_missing_mutation_header_rejects_simple_upload(client):
    c, _, _, settings = client
    del c.headers["X-Nemovox-Request"]
    response = c.post("/api/media/upload",
                      files={"media_file": ("clip.webm", b"x", "video/webm")})
    assert response.status_code == 403
    assert list(settings.upload_root.iterdir()) == []
    assert c.get("/api/health").status_code == 200


@pytest.mark.parametrize("host,origin", [
    ("127.0.0.1:8765", "http://127.0.0.1:8765"),
    ("localhost:8765", "http://localhost:8765"),
    ("127.0.0.1:5173", "http://127.0.0.1:5173"),
    ("127.0.0.1:8765", "http://localhost:5173"),
])
def test_local_origin_mutation_admitted(client, host, origin):
    c, _, _, settings = client
    response = c.post("/api/media/upload", headers={"Host": host, "Origin": origin},
                      files={"media_file": ("clip.webm", b"x", "video/webm")})
    assert response.status_code == 200
    assert Path(response.json()["path"]).read_bytes() == b"x"


def test_mutation_preflight_origin_and_host_admission(client):
    c, _, _, _ = client
    headers = {"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST",
               "Access-Control-Request-Headers": "X-Nemovox-Request"}
    allowed = c.options("/api/media/upload", headers=headers)
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == headers["Origin"]
    denied = c.options("/api/media/upload", headers={**headers, "Origin": "https://evil.example"})
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers
    assert c.options("/api/media/upload", headers={**headers, "Host": "rebind.evil.example"}).status_code == 400


def test_upload_declared_envelope_limit_precedes_multipart(client, monkeypatch):
    c, _, _, settings = client
    monkeypatch.setattr("nvidia_transcribe.studio_api.MAX_UPLOAD_ENVELOPE_BYTES", 10)
    response = c.post("/api/media/upload", content=b"not multipart",
                      headers={"Content-Length": "11", "Content-Type": "multipart/form-data"})
    assert response.status_code == 413
    assert list(settings.upload_root.iterdir()) == []


def test_upload_malformed_declared_length(client):
    c, _, _, settings = client
    response = c.post("/api/media/upload", content=b"x", headers={"Content-Length": "-1"})
    assert response.status_code == 400
    assert list(settings.upload_root.iterdir()) == []


def test_upload_understated_body_rejected_before_copy(client):
    c, _, _, settings = client
    # The ASGI test transport can deliberately supply a mismatched header.
    response = c.post("/api/media/upload", headers={"Content-Length": "1"},
                      files={"media_file": ("clip.webm", b"synthetic media", "video/webm")})
    assert response.status_code == 400
    assert list(settings.upload_root.iterdir()) == []


def test_unknown_length_upload_rejected_before_multipart(client):
    c, _, _, settings = client
    response = c.post("/api/media/upload", content=iter([b"unknown-length"]),
                      headers={"Content-Type": "multipart/form-data; boundary=fixture"})
    assert response.status_code == 411
    assert list(settings.upload_root.iterdir()) == []


def test_review_missing_checkpoint_rerender_and_artifact_protection(client):
    from nvidia_transcribe.studio_review import sha
    c, media, secret, settings = client
    job = c.post("/api/jobs", json={"source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles", "options": {"source_language": "en", "translation_review": "off"}}).json()
    root = settings.job_root / job["id"]
    record = json.loads((root / "job.json").read_text())
    record["state"] = "complete"
    (root / "job.json").write_text(json.dumps(record))
    output = root / "output"
    output.mkdir()
    raw = json.dumps({"target_language":"en", "source_language":"en",
        "source":{"duration_s":5}, "utterances":[{"id":"u1","source_text":"Hello",
        "translated_text":"Hello","source_start":1,"source_end":3}]}).encode()
    (output / "translated.contract.json").write_bytes(raw)
    from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
    rendered = render_subtitles(json.loads(raw), output_dir=output, episode_stem="fixture",
                                config=SubtitleConfig(ass_layout="standard"))
    (output / "subtitles.metadata.json").write_text(json.dumps({
        "files":rendered["outputs"], "subtitles":rendered["stats"], "cue_lineage":rendered["cue_lineage"],
        "srt_cue_lineage":rendered["srt_cue_lineage"]}))
    route = "/api/jobs/" + job["id"]
    result = c.get(route + "/review").json()
    assert result["state"] == "missing" and result["contract_sha256"] == sha(raw)
    (output / "translation-review.checkpoint.json").write_text('{"schema":"historical"}')
    assert c.get(route + "/review").json()["state"] == "incompatible"
    assert c.get(route + "/artifact/output/translation-review.checkpoint.json").status_code == 404
    assert c.post(route + "/rerender", json={"contract_sha256":"0"*64}).status_code == 409
    response = c.post(route + "/rerender", json={"contract_sha256":sha(raw),
        "options":{"target_cps":16,"min_display":1.4}})
    assert response.status_code == 202, response.text
    child = response.json()
    assert child["id"] != job["id"]
    assert child["rerender"]["contract_sha256"] == sha(raw)
    assert (settings.job_root / child["id"] / "output/translated.contract.json").read_bytes() == raw
    assert (output / "translated.contract.json").read_bytes() == raw
    assert child["request"]["options"]["target_cps"] == 16
    assert c.get(route + "/retention").json()["deletion_authorized"] is False
    physical = Path(rendered["outputs"]["srt"])
    physical.write_text(physical.read_text().replace("Hello", "Forged"))
    assert c.post(route + "/rerender", json={"contract_sha256":sha(raw)}).status_code == 422


def test_review_rejects_linked_job(client):
    c, media, secret, settings = client
    fake = "a" * 32
    (secret / "job.json").write_text("{}")
    (settings.job_root / fake).symlink_to(secret, target_is_directory=True)
    assert c.get("/api/jobs/" + fake + "/review").status_code == 404


def test_render_option_validation_and_cli_parity():
    from nvidia_transcribe.cli import build_parser, _subtitle_config
    opt = Options(target_cps=16, min_display=1.4, max_chars=36, ass_opaque_box=True)
    args = build_parser().parse_args(["generate-subtitles","--output-dir","/tmp/unused", *opt.render_args()])
    cfg = _subtitle_config(args)
    assert (cfg.target_cps, cfg.min_display_s, cfg.max_chars, cfg.ass_opaque_box) == (16,1.4,36,True)
    with pytest.raises(ValueError):
        Options(min_display=5, max_display=2)


def test_review_pagination_requires_receipt_and_render_rejects_nonpresentation(client):
    c, media, _, settings = client
    job = c.post("/api/jobs", json={"source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "transcription"}).json()
    route = "/api/jobs/" + job["id"]
    assert c.get(route + "/review?offset=1").status_code == 409
    assert c.post(route + "/rerender", json={"contract_sha256":"0"*64, "options":{"translator":"openai_chat"}}).status_code == 422
    assert c.get(route + "/retention").json()["items"] == []


def test_upload_budget_admission(tmp_path, monkeypatch):
    monkeypatch.setattr(JobRunner, "_reconcile_idle_models", staticmethod(lambda: None))
    settings = StudioConfig(job_root=tmp_path/"jobs", upload_root=tmp_path/"uploads",
                            media_roots=(tmp_path,), upload_budget=1024)
    app = create_app(settings)
    with TestClient(app, base_url="http://127.0.0.1", headers={"X-Nemovox-Request":"1"}) as client:
        result = client.post("/api/media/upload", files={"media_file":("large.wav", b"x"*1024)})
        assert result.status_code == 413
        assert not list(settings.upload_root.iterdir())


def test_offline_queue_runs_canonical_cli_and_checks_physical_receipt(tmp_path, monkeypatch):
    from nvidia_transcribe import cli
    from nvidia_transcribe.studio_review import sha
    def forbidden(*a, **kw):
        pytest.fail("Offline Studio job entered model resolution")
    monkeypatch.setattr(cli, "load_model_resources", forbidden)
    monkeypatch.setattr(cli, "ModelLifecycle", forbidden)
    config = StudioConfig(job_root=tmp_path/"jobs", upload_root=tmp_path/"uploads", media_roots=(tmp_path,))
    runner = JobRunner(config)
    monkeypatch.setattr(runner.executor, "submit", lambda *a, **kw: None)
    from nvidia_transcribe.studio_api import JobRequest, Source
    raw = json.dumps({"source_language":"en", "target_language":"en", "source":{"duration_s":5},
        "utterances":[{"id":"u1","source_text":"Hello","translated_text":"Hello","source_start":1,"source_end":3}]}).encode()
    spec = JobRequest(source=Source(kind="contract",value="synthetic"), options=Options(translation_review="off"))
    parent = "a"*32
    child = runner.submit(spec, None, snapshot=(raw,None,parent,None))
    def command(job_id, args, stage, progress):
        assert "--re-render" in args and args[0] == "generate-subtitles"
        assert cli.main(args) == 0
    monkeypatch.setattr(runner, "_command", command)
    runner._run(child["id"])
    assert runner.get(child["id"])["state"] == "complete"
    output = config.job_root / child["id"] / "output"
    assert (output/"translated.contract.json").read_bytes() == raw
    metadata = json.loads((output/"subtitles.metadata.json").read_text())
    assert metadata["offline_render_receipt"]["input_contract_sha256"] == sha(raw)
    child2 = runner.submit(spec, None, snapshot=(raw,None,parent,None))
    runner.cancel(child2["id"])
    runner._run(child2["id"])
    assert runner.get(child2["id"])["state"] == "cancelled"
    child3 = runner.submit(spec, None, snapshot=(raw,None,parent,None))
    def forged(job_id, args, stage, progress):
        command(job_id,args,stage,progress)
        (config.job_root/job_id/"output/subtitles.en.srt").write_text("forged")
    monkeypatch.setattr(runner,"_command",forged)
    runner._run(child3["id"])
    assert runner.get(child3["id"])["state"] == "failed"
    runner.executor.shutdown()


def test_offline_receipt_rejects_changed_missing_or_unexpected_observations(tmp_path):
    from nvidia_transcribe import cli, presentation
    from nvidia_transcribe.studio_review import sha, verify_offline_delivery

    output = tmp_path / "output"
    output.mkdir()
    raw = json.dumps({"source_language": "en", "target_language": "en",
        "source": {"duration_s": 5, "fingerprint_sha256": "a" * 64},
        "utterances": [{"id": "u1", "source_text": "Hello", "translated_text": "Hello",
                        "source_start": 1, "source_end": 3}]}).encode()
    (output / "translated.contract.json").write_bytes(raw)
    observed = {"schema": presentation.SCHEMA, "media_fingerprint_sha256": "a" * 64,
                "duration_s": 5, "frame_size": [1920, 1080], "active_picture": None,
                "samples": [], "known_scene_boundaries_s": [], "status": "sampled",
                "caption_status": "unknown"}
    obs_path = output / "presentation.observations.json"
    original = json.dumps(observed).encode()
    obs_path.write_bytes(original)
    binding = {"contract_sha256": sha(raw), "observations_sha256": sha(original)}
    assert cli.main(["generate-subtitles", "--re-render", "--output-dir", str(output)]) == 0
    assert verify_offline_delivery(tmp_path, binding, ["srt", "ass"])["observations_sha256"] == sha(original)
    # A different, still source-admissible observation must not be accepted
    # by comparing only the two retained digest fields.
    observed["known_scene_boundaries_s"] = [2.5]
    obs_path.write_text(json.dumps(observed))
    with pytest.raises(ValueError, match="Offline presentation snapshot changed"):
        verify_offline_delivery(tmp_path, binding, ["srt", "ass"])
    obs_path.unlink()
    with pytest.raises(ValueError, match="Offline presentation snapshot changed"):
        verify_offline_delivery(tmp_path, binding, ["srt", "ass"])
    obs_path.write_bytes(original)
    with pytest.raises(ValueError, match="Offline presentation snapshot changed"):
        verify_offline_delivery(tmp_path, {**binding, "observations_sha256": None}, ["srt", "ass"])
    assert verify_offline_delivery(tmp_path, binding, ["srt", "ass"])["input_contract_sha256"] == sha(raw)


def test_scope80_independent_gap_and_pressure_config():
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    default=SemanticProcessingConfig().as_dict()
    assert "advisory_gap_nomination" not in default and "primary_pressure_conditioning" not in default
    gap=Options(source_language="zh",semantic_processing={"advisory_gap_nomination":True})
    assert gap.semantic_processing["advisory_gap_nomination"] is True
    assert not gap.semantic_processing.get("primary_pressure_conditioning")
    with pytest.raises(ValueError):
        Options(source_language="zh",translation_review="off",semantic_processing={"advisory_gap_nomination":True})
    with pytest.raises(ValueError):
        SemanticProcessingConfig.from_mapping({"advisory_gap_nomination":"true"})
    with pytest.raises(ValueError):
        SemanticProcessingConfig.from_mapping({"evidence_projection":"compact"})
    sem={"staged_selection":True,"comparison_context":"practical","primary_pressure_conditioning":True}
    assert Options(source_language="zh",semantic_processing=sem).semantic_processing["primary_pressure_conditioning"] is True
    with pytest.raises(ValueError):
        Options(source_language="zh",semantic_processing=sem,schedule_aware_dwell=False)
    with pytest.raises(ValueError):
        Options(source_language="zh",semantic_processing=sem,schedule_aware_dwell=True,formats=["srt"])
    opts=Options(source_language="zh",semantic_processing=sem,schedule_aware_dwell=True)
    assert opts.semantic_processing["primary_pressure_conditioning"] is True

def test_issue99_actual_child_ordinary_offline_export_attribution(tmp_path, monkeypatch):
    """Two real CLI processes; imported source/translator-off needs no model."""
    from nvidia_transcribe import execution_provenance as provenance
    from nvidia_transcribe.studio_api import JobRequest, Source, ExportPlan, PROJECT
    from nvidia_transcribe.studio_review import sha
    source = tmp_path / "private-source-name.json"
    source.write_text(json.dumps({"source_language":"en", "source":{"duration_s":5},
        "utterances":[{"id":"u1", "source_text":"PRIVATE synthetic dialogue",
        "source_start":1, "source_end":3, "speaker_id":"S0"}]}), encoding="utf-8")
    export_root = tmp_path / "exports"
    export_root.mkdir()
    lock = tmp_path / "model.lock"
    monkeypatch.setenv("NEMOVOX_MODEL_RESOURCES", str(PROJECT / "configs/model-resources.example.json"))
    monkeypatch.setenv("NEMOVOX_LIFECYCLE_LOCK", str(lock))
    monkeypatch.setenv("PYTHONPATH", str(PROJECT / "src") + os.pathsep + str(PROJECT))
    settings = StudioConfig(job_root=tmp_path/"jobs", upload_root=tmp_path/"uploads",
        media_roots=(tmp_path,), export_roots=(export_root,),
        python=os.environ.get("NEMOVOX_99_CLI_PYTHON", sys.executable))
    app = create_app(settings)
    runner = app.state.runner
    monkeypatch.setattr(runner.executor, "submit", lambda *a, **kw: None)
    options = Options(source_language="en", translator="none", translation_review="off",
                      source_quality="off", review_evidence="off", ass_layout="standard")
    spec = JobRequest(source=Source(kind="contract", value=str(source)), options=options,
        export=ExportPlan(destination=str(export_root), artifacts=["srt"]))
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Nemovox-Request":"1"}) as client:
        started = time.perf_counter()
        parent = runner.submit(spec, source)
        pid = parent["id"]
        runner._run(pid)
        ordinary_wall = time.perf_counter() - started
        assert runner.get(pid)["state"] == "complete", runner.get(pid).get("error")
        root = runner.path(pid)
        selected = root / "output/translated.contract.json"
        original = selected.read_bytes()
        route = "/api/jobs/" + pid
        evidence = client.get(route + "/provenance").json()
        assert evidence["admission"]["state"] == "verified"
        assert evidence["launch_state"] == "verified"
        selection = evidence["artifacts"]["output"]["selected"]
        render = evidence["artifacts"]["output"]["srt"]
        assert selection["state"] == render["state"] == "verified"
        assert selection["studio_launch_binding"] == render["studio_launch_binding"] == "verified"
        assert selection["studio_child_source"] == render["studio_child_source"] == "matched_observed_package"
        assert selection["producer"]["callable_state"] == "matched_callable_subset"
        archive = evidence["artifacts"]["asr"]["recording"]
        assert archive["operation"] == "retained_copy"
        refined = evidence["artifacts"]["output"]["refined"]
        assert any(ref.get("producer_sha256") == archive["producer_sha256"] for ref in refined["inputs"])
        assert evidence["exports"]["state"] == "verified"
        assert evidence["exports"]["items"][0]["source_attribution"]["producer_sha256"] == render["producer_sha256"]
        exported = next((export_root / ("nemovox-" + pid)).glob("*.srt"))
        assert sha(exported.read_bytes()) == evidence["exports"]["items"][0]["exported_content_sha256"]
        parent_manifest = (root / "output" / provenance.MANIFEST).read_bytes()
        response = client.post(route + "/rerender", json={"contract_sha256":sha(original),
                         "options":{"ass_layout":"standard", "formats":["srt"]}})
        assert response.status_code == 202, response.text
        child = response.json()["id"]
        started = time.perf_counter()
        runner._run(child)
        offline_wall = time.perf_counter() - started
        assert runner.get(child)["state"] == "complete", runner.get(child).get("error")
        output = runner.path(child) / "output"
        assert (output / "translated.contract.json").read_bytes() == original == selected.read_bytes()
        assert (root / "output" / provenance.MANIFEST).read_bytes() == parent_manifest
        child_evidence = client.get("/api/jobs/" + child + "/provenance").json()
        retained = child_evidence["artifacts"]["output"]["selected"]
        child_render = child_evidence["artifacts"]["output"]["srt"]
        assert retained["operation"] == "retained_copy"
        assert retained["inputs"][0]["producer_sha256"] == selection["producer_sha256"]
        assert child_evidence["parent_selected"]["producer_sha256"] == selection["producer_sha256"]
        assert child_render["operation"] == "offline_render"
        assert child_render["studio_launch_binding"] == "verified"
        assert child_render["producer"]["invocation_id"] != render["producer"]["invocation_id"]
        assert not lock.exists()
        public = json.dumps([evidence, child_evidence])
        assert str(tmp_path) not in public
        assert "PRIVATE synthetic dialogue" not in public and source.name not in public
        assert client.get(route + "/artifact/output/" + provenance.MANIFEST).status_code == 404
        print("ISSUE99_JOB_COST " + json.dumps({
            "job_count":2, "cli_process_count":2, "ordinary_wall_s":ordinary_wall,
            "offline_wall_s":offline_wall, "selected_bytes":len(original),
            "provenance_manifest_bytes":sum(p.stat().st_size for folder in (root, runner.path(child))
                for p in folder.rglob(provenance.MANIFEST)),
            "provenance_marker_bytes":sum(p.stat().st_size for folder in (root, runner.path(child))
                for p in folder.rglob(provenance.MARKER)),
            "model_lock_created":lock.exists()}, sort_keys=True))
    runner.executor.shutdown(wait=True)

def test_issue99_actual_child_import_mismatch(tmp_path, monkeypatch):
    """The actual CLI imports a different package; matching launch/PID is insufficient."""
    import shutil
    from nvidia_transcribe.studio_api import JobRequest, Source, PROJECT
    from nvidia_transcribe import execution_provenance as provenance
    alternate = tmp_path / "alternate" / "src" / "nvidia_transcribe"
    shutil.copytree(PROJECT / "src/nvidia_transcribe", alternate,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    with (alternate / "cli.py").open("a", encoding="utf-8") as f:
        f.write("\n# Different actual imported package for the attribution regression.\n")
    monkeypatch.setenv("PYTHONPATH", str(alternate.parent) + os.pathsep + str(PROJECT))
    lock = tmp_path / "unused-model.lock"
    monkeypatch.setenv("NEMOVOX_LIFECYCLE_LOCK", str(lock))
    config = StudioConfig(job_root=tmp_path/"jobs", upload_root=tmp_path/"uploads", media_roots=(tmp_path,),
        python=os.environ.get("NEMOVOX_99_CLI_PYTHON", sys.executable))
    runner = JobRunner(config)
    monkeypatch.setattr(runner.executor, "submit", lambda *a, **kw: None)
    raw = json.dumps({"source_language":"en", "target_language":"en", "source":{"duration_s":5},
        "utterances":[{"id":"u1", "source_text":"Synthetic", "translated_text":"Synthetic",
                       "source_start":1, "source_end":3}]}).encode()
    spec = JobRequest(source=Source(kind="contract",value="synthetic"),
        options=Options(translation_review="off",ass_layout="standard",formats=["srt"]))
    try:
        child = runner.submit(spec, None, snapshot=(raw,None,"a"*32,None))
        runner._run(child["id"])
        record = runner.get(child["id"])
        assert record["state"] == "complete", record.get("error")
        evidence = provenance.inspect_job(runner.path(child["id"]), record)
        artifact = evidence["artifacts"]["output"]["srt"]
        assert artifact["state"] == "verified"
        assert artifact["studio_launch_binding"] == "verified"
        assert artifact["studio_child_source"] == "mismatch"
        assert artifact["producer"]["repository_status"] == "unavailable"
        assert evidence["parent_selected"]["state"] == "missing"
        assert not lock.exists()
    finally:
        runner.executor.shutdown(wait=True)


SIGNS = json.dumps({"schema": "nemovox-sign-translation/v1", "signs_sha256": "0"*64, "signs": [
    {"cue_id": "cue-00001", "start": 3.2, "end": 4.6, "class": "name_caption", "lines": ["x"], "source": "x",
     "machine_translation": "North Gate", "english": "North Gate", "status": "reviewed", "deliver": True,
     "mt": [], "term_agreement": []}], "review": {"requests": 0},
    "counts": {"reviewed": 1, "machine_translation": 0, "unavailable": 0}}).encode()


def test_offline_render_keeps_the_parents_signs(tmp_path, monkeypatch):
    from nvidia_transcribe import cli, sign_translation
    from nvidia_transcribe.studio_api import JobRequest, Source
    from nvidia_transcribe.studio_review import sha
    config = StudioConfig(job_root=tmp_path/"jobs", upload_root=tmp_path/"uploads", media_roots=(tmp_path,))
    runner = JobRunner(config)
    monkeypatch.setattr(runner.executor, "submit", lambda *a, **kw: None)
    raw = json.dumps({"source_language":"en", "target_language":"en", "source":{"duration_s":5},
        "utterances":[{"id":"u1","source_text":"Hello","translated_text":"Hello","source_start":1,"source_end":3}]}).encode()
    spec = JobRequest(source=Source(kind="contract",value="synthetic"), options=Options(translation_review="off"))
    monkeypatch.setattr(runner, "_command", lambda job_id, args, stage, progress: cli.main(args))
    child = runner.submit(spec, None, snapshot=(raw,None,"a"*32,None), signs=SIGNS)
    assert child["rerender"]["signs_sha256"] == sha(SIGNS)
    runner._run(child["id"])
    assert runner.get(child["id"])["state"] == "complete", runner.get(child["id"])
    output = config.job_root/child["id"]/"output"
    assert "[North Gate]" in (output/"subtitles.en.srt").read_text()
    changed = runner.submit(spec, None, snapshot=(raw,None,"a"*32,None), signs=SIGNS)
    path = config.job_root/changed["id"]/"output"/sign_translation.NAME
    path.write_bytes(SIGNS.replace(b"North", b"South"))
    runner._run(changed["id"])
    assert runner.get(changed["id"])["state"] == "failed"
    runner.executor.shutdown()


def test_rerender_request_copies_the_parents_signs(client):
    from nvidia_transcribe import sign_translation
    from nvidia_transcribe.studio_review import sha
    from nvidia_transcribe.subtitles import render_subtitles, SubtitleConfig
    c, media, _, settings = client
    job = c.post("/api/jobs", json={"source": {"kind": "contract", "value": str(media / "recording.contract.json")},
        "task": "subtitles", "options": {"source_language": "en", "translation_review": "off"}}).json()
    root = settings.job_root / job["id"]
    (root/"job.json").write_text(json.dumps({**json.loads((root/"job.json").read_text()), "state": "complete"}))
    output = root / "output"
    output.mkdir(exist_ok=True)
    raw = json.dumps({"target_language":"en", "source_language":"en", "source":{"duration_s":5},
        "utterances":[{"id":"u1","source_text":"Hello","translated_text":"Hello","source_start":1,"source_end":3}]}).encode()
    (output/"translated.contract.json").write_bytes(raw)
    (output/sign_translation.NAME).write_bytes(SIGNS)
    out = render_subtitles(json.loads(raw), output_dir=output, episode_stem="fixture", signs=json.loads(SIGNS),
                           config=SubtitleConfig(ass_layout="standard"))
    (output/"subtitles.metadata.json").write_text(json.dumps({"files":out["outputs"], "subtitles":out["stats"],
        **{k: out[k] for k in ("cue_lineage", "srt_cue_lineage", "sign_cues")}}))
    response = c.post(f"/api/jobs/{job['id']}/rerender", json={"contract_sha256":sha(raw)})
    assert response.status_code == 202, response.text
    copied = settings.job_root/response.json()["id"]/"output"/sign_translation.NAME
    assert copied.read_bytes() == SIGNS
