"""Build a private synthetic Studio carrier of already admitted slice-1 artifacts."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from nvidia_transcribe.render_receipt import rendered_artifact_paths
from nvidia_transcribe.studio_api import JobRequest, Source, Options


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, record):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != record["bytes"] or hash_file(path) != record["sha256"]:
        raise ValueError("Frozen file identity mismatch: " + path.name)


def main():
    root, src, media = (Path(x).resolve() for x in sys.argv[1:4])
    alias, jid = sys.argv[4:6]
    ids = {"fr-67": "1" * 32, "ja-65": "2" * 32}
    if ids.get(alias) != jid:
        raise ValueError("Unexpected carrier identity")
    repo = Path(__file__).resolve().parents[2]
    cohort = json.loads((repo / ".handoff/issue-70/evidence/slice-1/cohort.json").read_text())
    case = next(c for c in cohort["cases"] if c["alias"] == alias)
    if hash_file(media) != case["media"]["attested_content_sha256"]:
        raise ValueError("Media identity mismatch")
    job = root / jid
    if job.exists():
        raise FileExistsError(job)
    files = {}
    for name, record in case["input_file_digests"].items():
        if name in {"translated.contract.json", "subtitles.metadata.json", "translation-review.checkpoint.json", "presentation.observations.json"}:
            verify(src / name, record)
            files[name] = src / name
    meta = json.loads(files["subtitles.metadata.json"].read_text())
    formats = rendered_artifact_paths(src, meta)
    for fmt, record in case["format_digests"].items():
        path = formats[fmt]
        verify(path, record)
        files[path.name] = path
    output = job / "output"
    output.mkdir(parents=True, exist_ok=False)
    for name, path in files.items():
        shutil.copyfile(path, output / name)
    req = JobRequest(source=Source(kind="path", value=str(media)), options=Options(source_language=case["language"]))
    record = {"id": jid, "state": "complete", "stage": "Frozen slice-1 test carrier", "progress": 100,
              "request": req.model_dump(), "source_path": str(media), "created_at": time.time(), "updated_at": time.time(),
              "error": None, "stage_history": [], "export_report": {"status":"disabled", "directory":None,"items":[]}}
    (job / "job.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({"alias":alias,"id":jid,"synthetic_job_carrier":True,"verified_artifacts":len(files),"contract_sha256":hash_file(output/"translated.contract.json")}))


if __name__ == "__main__":
    main()
