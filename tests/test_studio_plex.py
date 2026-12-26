"""Issue #184 (P1): Plex library configuration, browsing containment, and media inspection."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from nvidia_transcribe import studio_api as api


def _make_plex_tree(tmp_path: Path) -> tuple[Path, Path]:
    plex_root = tmp_path / "plex_library"
    for lib in ("Anime", "Movies", "TV Shows"):
        (plex_root / lib).mkdir(parents=True)
    ep = plex_root / "Anime" / "Demo Show" / "Season 1" / "Demo Show - S01E01.mkv"
    ep.parent.mkdir(parents=True)
    ep.write_bytes(b"fake-mkv-bytes")
    (ep.parent / "notes.txt").write_text("ignore non-media", encoding="utf-8")
    return plex_root, ep


def _client(tmp_path: Path, plex_root: Path | None = None, *, media_root: Path | None = None) -> TestClient:
    plex_libs = ()
    if plex_root is not None:
        plex_libs = tuple(
            (name, (plex_root / name).resolve())
            for name in ("Anime", "Movies", "TV Shows")
            if (plex_root / name).is_dir()
        )
    cfg = api.StudioConfig(
        job_root=(tmp_path / "jobs").resolve(),
        upload_root=(tmp_path / "uploads").resolve(),
        media_roots=((media_root.resolve(),) if media_root is not None else ()),
        plex_library_roots=plex_libs,
    )
    return TestClient(
        api.create_app(cfg),
        base_url="http://127.0.0.1:8765",
        headers={"X-Nemovox-Request": "1"},
    )


def test_from_env_resolves_plex_libraries_and_rejects_escape(tmp_path, monkeypatch):
    plex_root, _ = _make_plex_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (plex_root / "Escaped").symlink_to(outside)

    monkeypatch.setenv("NEMOVOX_STUDIO_PLEX_ROOT", str(plex_root))
    monkeypatch.delenv("NEMOVOX_STUDIO_PLEX_LIBRARIES", raising=False)
    cfg = api.StudioConfig.from_env()
    assert [name for name, _ in cfg.plex_library_roots] == ["Anime", "Movies", "TV Shows"]
    assert all(root.parent == plex_root.resolve() for _, root in cfg.plex_library_roots)

    # Symlink escaping NEMOVOX_STUDIO_PLEX_ROOT and traversal names are rejected.
    monkeypatch.setenv("NEMOVOX_STUDIO_PLEX_LIBRARIES", "Anime,Escaped,../outside,Movies")
    cfg2 = api.StudioConfig.from_env()
    assert [name for name, _ in cfg2.plex_library_roots] == ["Anime", "Movies"]


def test_health_and_plex_browse_containment(tmp_path):
    plex_root, ep = _make_plex_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.mkv"
    secret.write_bytes(b"secret")
    # Symlink inside Plex library pointing outside must be hidden and rejected.
    (ep.parent / "escape.mkv").symlink_to(secret)

    client = _client(tmp_path, plex_root, media_root=outside)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert [x["name"] for x in health.json()["plex_libraries"]] == ["Anime", "Movies", "TV Shows"]

    # Root listing returns the 3 configured libraries.
    root_res = client.get("/api/plex/media")
    assert root_res.status_code == 200
    body = root_res.json()
    assert body["directory"] is None and body["parent"] is None
    assert [i["name"] for i in body["items"]] == ["Anime", "Movies", "TV Shows"]

    # Navigating into Anime -> Demo Show -> Season 1 lists only allowed media files.
    season = client.get("/api/plex/media", params={"path": str(ep.parent)})
    assert season.status_code == 200
    sbody = season.json()
    assert sbody["library"] == "Anime"
    assert sbody["parent"] == str(ep.parent.parent.resolve())
    assert [i["name"] for i in sbody["items"]] == [ep.name]

    # Navigating at library root has parent=None (cannot escape up to plex_root).
    anime_res = client.get("/api/plex/media", params={"path": str(plex_root / "Anime")})
    assert anime_res.status_code == 200
    assert anime_res.json()["parent"] is None

    # Attempting to browse outside Plex library roots (even inside generic media_roots) fails 403.
    assert client.get("/api/plex/media", params={"path": str(outside)}).status_code == 403
    assert client.get("/api/plex/media", params={"path": str(plex_root)}).status_code == 403


def test_plex_inspect_enforces_plex_roots_exclusively(tmp_path, monkeypatch):
    plex_root, ep = _make_plex_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    other_mkv = outside / "other.mkv"
    other_mkv.write_bytes(b"other")

    monkeypatch.setattr(api, "inspect_audio_streams", lambda p: [{"index": 0, "language": "zh"}])
    client = _client(tmp_path, plex_root, media_root=outside)

    ok = client.post("/api/media/inspect", json={"kind": "plex", "value": str(ep)})
    assert ok.status_code == 200
    assert ok.json()["audio_streams"] == [{"index": 0, "language": "zh"}]

    # A file in generic media_roots is NOT admitted under source.kind == "plex".
    denied = client.post("/api/media/inspect", json={"kind": "plex", "value": str(other_mkv)})
    assert denied.status_code == 403

    # When no Plex libraries are configured, plex inspection fails closed.
    no_plex = _client(tmp_path, None, media_root=outside)
    assert no_plex.post("/api/media/inspect", json={"kind": "plex", "value": str(ep)}).status_code == 403


def test_publish_plex_subtitles_atomic_sidecars_and_receipts(tmp_path):
    """Issue #184 (P2): copies emitted .ass/.srt alongside Plex media with <stem>.<lang>.<ext> naming."""
    import hashlib

    plex_root, ep = _make_plex_tree(tmp_path)
    plex_roots = tuple((plex_root / name).resolve() for name in ("Anime", "Movies", "TV Shows"))
    job_dir = tmp_path / "jobs" / "job1"
    out_dir = job_dir / "output"
    out_dir.mkdir(parents=True)
    ass_bytes = b"[Script Info]\nTitle: Test\n"
    srt_bytes = b"1\n00:00:01,000 --> 00:00:02,000\nHello.\n"
    (out_dir / "Demo Show - S01E01.en.ass").write_bytes(ass_bytes)
    (out_dir / "Demo Show - S01E01.en.srt").write_bytes(srt_bytes)

    media_before = ep.read_bytes()
    report = api.publish_plex_subtitles(
        job_dir, ep, plex_roots, formats=("srt", "ass"), target_language="en",
    )
    assert report["status"] == "published"
    assert report["directory"] == str(ep.parent.resolve())
    assert len(report["items"]) == 2
    by_fmt = {item["format"]: item for item in report["items"]}

    ass_dest = ep.parent / "Demo Show - S01E01.en.ass"
    srt_dest = ep.parent / "Demo Show - S01E01.en.srt"
    assert ass_dest.read_bytes() == ass_bytes
    assert srt_dest.read_bytes() == srt_bytes
    assert by_fmt["ass"]["sha256"] == hashlib.sha256(ass_bytes).hexdigest()
    assert by_fmt["srt"]["sha256"] == hashlib.sha256(srt_bytes).hexdigest()
    assert by_fmt["ass"]["overwritten"] is False
    # Source media and unrelated files are untouched; no stray .tmp files left behind.
    assert ep.read_bytes() == media_before
    assert (ep.parent / "notes.txt").read_text(encoding="utf-8") == "ignore non-media"
    assert list(ep.parent.glob("*.tmp")) == []

    # Second publish atomically overwrites and marks overwritten=True.
    report2 = api.publish_plex_subtitles(
        job_dir, ep, plex_roots, formats=("ass",), target_language="en",
    )
    assert report2["status"] == "published"
    assert report2["items"][0]["overwritten"] is True


def test_publish_plex_subtitles_rejects_outside_root_and_symlink_targets(tmp_path):
    plex_root, ep = _make_plex_tree(tmp_path)
    plex_roots = tuple((plex_root / name).resolve() for name in ("Anime", "Movies", "TV Shows"))
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_ep = outside / "other.mkv"
    outside_ep.write_bytes(b"other")
    job_dir = tmp_path / "jobs" / "job2"
    (job_dir / "output").mkdir(parents=True)
    (job_dir / "output" / "ep.en.ass").write_bytes(b"[Script Info]\n")

    # Media outside Plex library roots raises ValueError.
    import pytest
    with pytest.raises(ValueError, match="outside configured Plex library roots"):
        api.publish_plex_subtitles(job_dir, outside_ep, plex_roots, formats=("ass",))

    # Existing symlink at sidecar destination is refused rather than overwritten.
    target_outside = outside / "victim.ass"
    target_outside.write_bytes(b"keep-me")
    (ep.parent / "Demo Show - S01E01.en.ass").symlink_to(target_outside)
    report = api.publish_plex_subtitles(job_dir, ep, plex_roots, formats=("ass",), target_language="en")
    assert report["status"] == "failed"
    assert "symlink" in report["items"][0]["error"].lower()
    assert target_outside.read_bytes() == b"keep-me"


def test_submit_rejects_publish_to_plex_for_non_plex_or_non_subtitle_jobs(tmp_path, monkeypatch):
    plex_root, ep = _make_plex_tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    local_mkv = outside / "local.mkv"
    local_mkv.write_bytes(b"local")
    monkeypatch.setattr(api, "inspect_audio_streams", lambda p: [{"index": 0, "language": "zh"}])
    client = _client(tmp_path, plex_root, media_root=outside)

    # Non-Plex source with publish_to_plex=True -> 422.
    r1 = client.post("/api/jobs", json={
        "source": {"kind": "path", "value": str(local_mkv)},
        "task": "subtitles",
        "export": {"publish_to_plex": True},
    })
    assert r1.status_code == 422

    # Plex source with transcription task and publish_to_plex=True -> 422.
    r2 = client.post("/api/jobs", json={
        "source": {"kind": "plex", "value": str(ep)},
        "task": "transcription",
        "export": {"publish_to_plex": True},
    })
    assert r2.status_code == 422

    # Plex source pointing into generic media_roots -> 403.
    r3 = client.post("/api/jobs", json={
        "source": {"kind": "plex", "value": str(local_mkv)},
        "task": "subtitles",
        "export": {"publish_to_plex": True},
    })
    assert r3.status_code == 403

    # Plex source when no Plex libraries are configured -> 403.
    no_plex = _client(tmp_path, None, media_root=outside)
    r4 = no_plex.post("/api/jobs", json={
        "source": {"kind": "plex", "value": str(ep)},
        "task": "subtitles",
        "export": {"publish_to_plex": True},
    })
    assert r4.status_code == 403


def test_rerender_rejects_publish_to_plex_with_422(tmp_path):
    """Offline rerender must reject publish_to_plex=True cleanly with 422 (never AttributeError 500)."""
    import json

    plex_root, _ = _make_plex_tree(tmp_path)
    client = _client(tmp_path, plex_root)
    job_id = "a" * 32
    job_dir = tmp_path / "jobs" / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps({
        "id": job_id,
        "state": "complete",
        "stage": "Complete",
        "progress": 100,
        "request": {"source": {"kind": "plex", "value": "ep.mkv"}, "task": "subtitles"},
        "created_at": 1.0,
        "updated_at": 2.0,
    }), encoding="utf-8")

    res = client.post(f"/api/jobs/{job_id}/rerender", json={
        "contract_sha256": "b" * 64,
        "options": {},
        "export": {"publish_to_plex": True},
    })
    assert res.status_code == 422
    assert "Offline render" in res.json()["detail"]
