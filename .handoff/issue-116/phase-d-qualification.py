"""Phase D prospective production-component net-utility qualification.

Run real review pipeline in main baseline and revised matched ablation/adaptive arms.
No private source grades are passed to model inference. Preserve original requests.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import time
from typing import Any

from nvidia_transcribe import connected_units
from nvidia_transcribe.media import _bounded_file_fingerprint, extract_wav_segment
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.presentation import admit_observations, observe_media
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_evidence import ReviewEvidenceProvider
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.subtitle_pipeline import validate_deferred_review
from nvidia_transcribe.translation_review import TranslationReviewConfig, review_translated_utterances
from nvidia_transcribe.ninfer_messages_client import QUALITY_COMPLETION_TOKENS, QUALITY_TIMEOUT_S

SCHEMA_FREEZE = "issue116-phase-d-freeze/v1"
SCHEMA_SUMMARY = "issue116-phase-d-summary/v1"
SCHEMA_PACKET = "issue116-phase-d-packet/v1"
MAX_PART_BYTES = 135000
BASE_HEAD = "14874d49ebad450ca80dc19fd525bdbf4194bfed"

CAPS = {
    "max_batches": 4,
    "max_text_calls": 180,
    "max_acoustic_crops": 12,
    "wall_limit_s": 2400,
    "max_evidence_requests_per_batch": 3,
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _uid(row: dict[str, Any]) -> str:
    return str(row.get("utterance_id") or row.get("id"))


def _select_window_ids(rows: list[dict[str, Any]], anchor_ids: list[str], *, batch_size: int = 12) -> list[str]:
    """Select one complete connected-unit batch around anchor IDs (or first 12 if none)."""
    groups = connected_units.groups(rows)
    id_to_group = {}
    for g_idx, g in enumerate(groups):
        for r_idx in g:
            id_to_group[_uid(rows[r_idx])] = g_idx
    anchor_groups = sorted({id_to_group[u] for u in anchor_ids if u in id_to_group})
    start_g = anchor_groups[0] if anchor_groups else 0
    lo = start_g
    hi = start_g
    selected_rows = list(groups[start_g])
    while len(selected_rows) < batch_size:
        grew = False
        if hi + 1 < len(groups) and len(selected_rows) + len(groups[hi + 1]) <= batch_size:
            hi += 1
            selected_rows.extend(groups[hi])
            grew = True
        if lo - 1 >= 0 and len(selected_rows) + len(groups[lo - 1]) <= batch_size:
            lo -= 1
            selected_rows = list(groups[lo]) + selected_rows
            grew = True
        if not grew:
            break
    return [_uid(rows[i]) for i in sorted(selected_rows)]


def _load_job_spec(job_dir: Path, label: str, *, mode: str, anchor_ids: list[str], batch_size: int) -> dict[str, Any]:
    job_meta = read_json(job_dir / "job.json")
    translated_path = job_dir / "output" / "translated.contract.json"
    contract = read_json(translated_path)
    media_path = Path(str(job_meta.get("source_path") or (contract.get("source") or {}).get("path") or ""))
    if not media_path.is_file():
        raise FileNotFoundError(f"Media file missing for job {label}: {media_path}")
    media_sha = sha_file(media_path)
    if media_sha != (contract.get("source") or {}).get("content_sha256"):
        raise ValueError(f"Media SHA mismatch for job {label}")
    rows = contract["utterances"]
    target_ids = _select_window_ids(rows, anchor_ids, batch_size=batch_size)
    pres_path = job_dir / "output" / "presentation.observations.json"
    pres_sha = sha_file(pres_path) if pres_path.is_file() else None
    return {
        "label": label,
        "mode": mode,
        "job_dir": str(job_dir),
        "translated_contract_path": str(translated_path),
        "translated_contract_sha256": sha_file(translated_path),
        "media_path": str(media_path),
        "media_sha256": media_sha,
        "presentation_path": str(pres_path) if pres_path.is_file() else None,
        "presentation_sha256": pres_sha,
        "source_language": contract.get("source_language"),
        "target_ids": target_ids,
        "target_count": len(target_ids),
    }


def diff_metrics(control_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_ctrl = {_uid(r): r for r in control_rows}
    changed_vs_ctrl = []
    independent_observed = 0
    single_observed = 0
    h2_admitted = 0
    h2_abstained = 0
    repair_admitted = 0
    for row in candidate_rows:
        uid = _uid(row)
        ctrl = by_ctrl[uid]
        if row.get("translated_text") != ctrl.get("translated_text"):
            changed_vs_ctrl.append(uid)
        obs = row.get("translation_review_evidence") or {}
        if obs.get("kind") == "acoustic" and obs.get("status") == "observed":
            if obs.get("independent_observations"):
                independent_observed += 1
            else:
                single_observed += 1
        corr = row.get("translation_review_corrective_realization") or {}
        part = corr.get("acoustic_partition") or {}
        if part:
            if part.get("h2_admitted") is True:
                h2_admitted += 1
            elif part.get("h2_admitted") is False:
                h2_abstained += 1
        if corr.get("status") == "repair_admitted":
            repair_admitted += 1
    return {
        "changed_vs_control_count": len(changed_vs_ctrl),
        "changed_vs_control_ids": changed_vs_ctrl,
        "independent_acoustic_observed_count": independent_observed,
        "single_acoustic_observed_count": single_observed,
        "h2_admitted_count": h2_admitted,
        "h2_abstained_count": h2_abstained,
        "repair_admitted_count": repair_admitted,
    }


def cmd_prepare(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    resources = load_model_resources(args.resources)
    review_res = resources.resolve("translation_review", require_local_paths=True)
    asr_res = resources.resolve("asr", require_local_paths=True)
    challenger_res = resources.resolve("source_challenger", require_local_paths=True)
    specs_doc = read_json(Path(args.spec))
    windows = []
    for item in specs_doc["windows"]:
        windows.append(_load_job_spec(
            Path(item["job_dir"]),
            item["label"],
            mode=item["mode"],
            anchor_ids=list(item.get("anchor_ids") or []),
            batch_size=int(item.get("batch_size", 12)),
        ))
    if len(windows) != 4 or [x["label"] for x in windows] != ["D1_exposed", "D2_fresh_niche", "D3_fresh_niche", "D4_fresh_ordinary"]:
        raise ValueError("Require the four prospectively defined windows")
    if len({x["media_sha256"] for x in windows[1:]}) < 2 or any(
            x["media_sha256"] == windows[0]["media_sha256"] for x in windows[1:]):
        raise ValueError("Fresh windows must use distinct unexposed recordings from D1")
    if any(x["target_count"] > 12 for x in windows):
        raise ValueError("Window exceeds the 12-target cap")
    if any(x["mode"] != "native_media" for x in windows[1:]):
        raise ValueError("Fresh windows must use actual media, no fabricated absence")
    freeze = {
        "schema": SCHEMA_FREEZE,
        "head": args.head,
        "resources_sha256": sha_file(Path(args.resources)),
        "bindings": {
            "translation_review": review_res.fingerprint(),
            "asr": asr_res.fingerprint(),
            "source_challenger": challenger_res.fingerprint(),
        },
        "caps": CAPS,
        "windows": windows,
    }
    write_json(root / "freeze.json", freeze)
    return 0


def _clean_primary_rows(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Strip any prior Studio review fields so selective review and replay_comparisons operate on clean primary MT."""
    rows = deepcopy(contract["utterances"])
    for row in rows:
        for k in list(row):
            if k.startswith(("translation_review", "translation_comparison", "translation_comparative_review")) or k == "translation_unit":
                row.pop(k)
        if "machine_translated_text" in row:
            row["translated_text"] = row["machine_translated_text"]
        row["translation_review_status"] = "off"
    connected_units.bind_selected_units(rows, connected_units.groups(rows), {connected_units.uid(r) for r in rows})
    return rows


def _run_arm(
    *,
    win: dict[str, Any],
    arm: str,
    dest: Path,
    lifecycle: ModelLifecycle,
    review_res: Any,
    asr_res: Any,
    challenger_res: Any,
    budget: dict[str, int],
    started: float,
) -> dict[str, Any]:
    if time.monotonic() - started > CAPS["wall_limit_s"]:
        raise RuntimeError("Phase D wall budget exceeded")
    if budget["calls"] >= CAPS["max_text_calls"]:
        raise RuntimeError("Phase D text call cap exceeded")
    for key in ("translated_contract", "media", "presentation"):
        path = win.get(f"{key}_path")
        if path is not None and sha_file(Path(path)) != win[f"{key}_sha256"]:
            raise ValueError(f"Frozen input changed: {key}")
    contract = read_json(Path(win["translated_contract_path"]))
    rows = _clean_primary_rows(contract)
    target_set = set(win["target_ids"])
    media_for_arm = Path(win["media_path"])
    temp_audio: Path | None = None
    presentation = None
    if win["mode"] == "audio_only_caption_absent":
        # Derive a genuine audio-only WAV of the exact selected audio stream
        # so observe_media() and ReviewEvidenceProvider naturally admit no_video
        # without modifying the original retained media or contract on disk.
        temp_audio = dest / "audio-only.wav"
        decoded_dur = float((contract.get("native_dialogue") or {}).get("decoded_duration_s")
                            or (contract.get("source") or {}).get("duration_s"))
        wav_dur = extract_wav_segment(
            media_for_arm,
            start_s=0.0,
            duration_s=decoded_dur,
            out_wav=temp_audio,
            audio_stream_index=int((contract.get("source") or {}).get("selected_audio_stream", 0)),
        )
        contract = deepcopy(contract)
        contract["source"] = {
            **(contract.get("source") or {}),
            "path": str(temp_audio),
            "content_sha256": sha_file(temp_audio),
            "fingerprint_sha256": _bounded_file_fingerprint(temp_audio),
            "selected_audio_stream": 0,
            "duration_s": wav_dur,
        }
        contract["native_dialogue"] = {
            **(contract.get("native_dialogue") or {}),
            "decoded_duration_s": max(wav_dur, decoded_dur),
        }
        media_for_arm = temp_audio
        presentation = observe_media(temp_audio, contract["source"])
    elif win["presentation_path"]:
        presentation = admit_observations(read_json(Path(win["presentation_path"])), contract.get("source") or {})
    else:
        presentation = observe_media(media_for_arm, contract["source"])
    visual_res = None if win["mode"] == "audio_only_caption_absent" else review_res
    cfg = TranslationReviewConfig(
        profile="balanced",
        style="natural",
        target_language="en",
        base_url=review_res.endpoint,
        model=review_res.model,
        resource_fingerprint=review_res.fingerprint(),
        wire_protocol="ninfer_messages",
        thinking_budget=2048,
        reasoning_effort="xhigh",
        max_tokens=QUALITY_COMPLETION_TOKENS,
        timeout_s=QUALITY_TIMEOUT_S,
        max_evidence_requests_per_batch=CAPS["max_evidence_requests_per_batch"],
    )
    ckpt = dest / "review.checkpoint.json"
    arm_t0 = time.perf_counter()
    try:
        with managed_text_client(
            lifecycle,
            review_res,
            timeout_s=cfg.timeout_s,
            reasoning_effort=cfg.reasoning_effort,
            wire_protocol=cfg.wire_protocol,
            recover_verified_errors=True,
        ) as client:
            provider = ReviewEvidenceProvider(
                media_path=media_for_arm,
                contract=contract,
                lifecycle=lifecycle,
                review_resource=review_res,
                visual_resource=visual_res,
                acoustic_resource=asr_res,
                **({"challenger_resource": challenger_res} if arm == "candidate" else {}),
                review_client=client,
                presentation_observations=presentation,
            )
            selected, report = review_translated_utterances(
                rows,
                source_language=win["source_language"],
                config=cfg,
                text_client=client,
                checkpoint_path=ckpt,
                resume=False,
                target_utterance_ids=target_set,
                evidence_provider=provider,
                adaptive_semantics=True,
            )
            # Verify zero-call resume on the exact checkpoint before releasing.
            class _NoCallClient:
                execution_receipt = getattr(client, "execution_receipt", None)
                execution_fingerprint = getattr(client, "execution_fingerprint", None)
                def complete(self, **kw):
                    raise AssertionError("Unexpected inference during zero-call resume check")
                def complete_without_recovery(self, **kw):
                    raise AssertionError("Unexpected inference during zero-call resume check")
            resumed, resume_report = review_translated_utterances(
                rows,
                source_language=win["source_language"],
                config=cfg,
                text_client=_NoCallClient(),
                checkpoint_path=ckpt,
                resume=True,
                target_utterance_ids=target_set,
                evidence_provider=provider,
                adaptive_semantics=True,
            )
            if resumed != selected or resume_report.get("api_calls", 0) != 0:
                raise RuntimeError(f"Zero-call resume verification failed on {win['label']}/{arm}")
    finally:
        if temp_audio is not None:
            temp_audio.unlink(missing_ok=True)
    elapsed_s = round(time.perf_counter() - arm_t0, 3)
    full_contract = {**contract, "utterances": selected, "translation_review": report}
    replay = replay_comparisons(full_contract, read_json(ckpt))
    validate_deferred_review(selected, report, contract.get("translation") or {})
    selected_targets = [r for r in selected if _uid(r) in target_set]
    acoustic_attempts = int((report.get("review_execution") or {}).get("acoustic_attempts", 0))
    budget["calls"] += int(report.get("api_calls", 0))
    budget["acoustic_crops"] += acoustic_attempts
    if report.get("status") != "completed":
        raise RuntimeError("Review did not complete")
    if budget["calls"] > CAPS["max_text_calls"] or budget["acoustic_crops"] > CAPS["max_acoustic_crops"]:
        raise RuntimeError("Phase D aggregate resource bound exceeded; retain partial evidence")
    write_json(dest / "selected-targets.json", selected_targets)
    write_json(dest / "report.json", report)
    write_json(dest / "replay-summary.json", {
        "decision_count": replay["decision_count"],
        "elapsed_s": elapsed_s,
        "api_calls": report.get("api_calls", 0),
        "acoustic_attempts": acoustic_attempts,
        "status": report.get("status"),
    })
    return {
        "arm": arm,
        "status": report.get("status"),
        "elapsed_s": elapsed_s,
        "api_calls": int(report.get("api_calls", 0)),
        "acoustic_attempts": acoustic_attempts,
        "changed": int(report.get("changed", 0)),
        "decision_count": replay["decision_count"],
        "selected_targets": selected_targets,
        "evidence_assessments": [
            {"target_id": e["target_id"], "kind": e["kind"], "focus": e["focus"]}
            for e in (report.get("evidence_assessments") or [])
        ],
        "corrective_receipts": [
            {k: r.get(k) for k in ("owner", "members", "status", "admitted_owner",
                                   "continuity_fallback", "acoustic_partition")}
            for r in ((report.get("corrective_realization") or {}).get("receipts") or [])
        ],
    }


def _head(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _resources(args):
    resources = load_model_resources(args.resources)
    return [resources.resolve(role, require_local_paths=True) for role in
            ("translation_review", "asr", "source_challenger")]


def cmd_baseline(args):
    import nvidia_transcribe
    root = Path(args.root).resolve()
    if not Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise ValueError("Baseline imported source outside the authenticated worktree")
    if _head(Path.cwd()) != BASE_HEAD:
        raise ValueError("Baseline source identity mismatch")
    freeze = read_json(root / "freeze.json")
    if freeze["resources_sha256"] != sha_file(Path(args.resources)):
        raise ValueError("Frozen resources changed")
    review_res, asr_res, challenger_res = _resources(args)
    lifecycle = ModelLifecycle()
    started = time.monotonic()
    budget = {"calls": 0, "acoustic_crops": 0}
    for win in freeze["windows"]:
        out = _run_arm(win=win, arm="main", dest=root / win["label"] / "main",
            lifecycle=lifecycle, review_res=review_res, asr_res=asr_res,
            challenger_res=challenger_res, budget=budget, started=started)
        write_json(root / win["label"] / "main" / "arm-summary.json",
                   {k:v for k,v in out.items() if k != "selected_targets"})
    write_json(root / "baseline-budget.json", budget)
    return 0


def cmd_execute(args):
    import nvidia_transcribe
    root = Path(args.root).resolve()
    if not Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd() / "src"):
        raise ValueError("Candidate imported source outside the authenticated worktree")
    freeze = read_json(root / "freeze.json")
    if freeze["head"] != args.head or _head(Path.cwd()) != args.head:
        raise ValueError("Freeze or candidate HEAD mismatch")
    if freeze["resources_sha256"] != sha_file(Path(args.resources)):
        raise ValueError("Frozen resources changed")
    intent = root / "execution-intent.json"
    if intent.exists():
        raise RuntimeError("Execution intent already exists; no blind replay permitted")
    source_grades = root / "source-assessment.json"
    if not source_grades.is_file():
        raise ValueError("Source-first assessment must be sealed before inference")
    # Only the digest is consumed by this runner; content never enters inference.
    base = Path(args.base_root).resolve()
    if _head(base) != BASE_HEAD:
        raise ValueError("Baseline worktree is not the accepted main")
    write_json(intent, {"head": args.head, "base": BASE_HEAD,
        "freeze_sha256": sha_file(root / "freeze.json"),
        "source_assessment_sha256": sha_file(source_grades), "state": "NO_REPLAY"})
    env = dict(os.environ, PYTHONPATH=str(base / "src") + os.pathsep + str(base))
    started = time.monotonic()
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "baseline",
        "--resources", str(Path(args.resources).resolve()), "--root", str(root)],
        cwd=base, env=env, check=True)
    budget = read_json(root / "baseline-budget.json")
    review_res, asr_res, challenger_res = _resources(args)
    lifecycle = ModelLifecycle()
    results = []
    for index, win in enumerate(freeze["windows"]):
        arms = {}
        # Counterbalance two revised arms to avoid a systematic warm-cache order.
        for arm in (("control", "candidate") if index % 2 == 0 else ("candidate", "control")):
            arms[arm] = _run_arm(win=win, arm=arm, dest=root / win["label"] / arm,
                lifecycle=lifecycle, review_res=review_res, asr_res=asr_res,
                challenger_res=challenger_res, budget=budget, started=started)
        main = read_json(root / win["label"] / "main" / "selected-targets.json")
        ctrl, cand = arms["control"], arms["candidate"]
        results.append({
            "label": win["label"], "mode": win["mode"], "target_count": win["target_count"],
            "main": read_json(root / win["label"] / "main" / "arm-summary.json"),
            "control": {k:v for k,v in ctrl.items() if k != "selected_targets"},
            "candidate": {k:v for k,v in cand.items() if k != "selected_targets"},
            "diff_vs_main": diff_metrics(main, cand["selected_targets"]),
            "diff_vs_control": diff_metrics(ctrl["selected_targets"], cand["selected_targets"]),
        })
    write_json(root / "private-summary.json", {
        "schema": SCHEMA_SUMMARY, "head": args.head, "base": BASE_HEAD,
        "total_text_calls": budget["calls"], "total_acoustic_crops": budget["acoustic_crops"],
        "elapsed_s": round(time.monotonic()-started, 3), "windows": results})
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.name in (
            "freeze.json", "execution-intent.json", "private-summary.json", "baseline-budget.json", "source-assessment.json",
            "arm-summary.json", "review.checkpoint.json", "report.json", "decision-grades.json",
            "selected-targets.json", "replay-summary.json", "host-cost.json",
            "host-preservation.json", "execution-receipt.txt", "test-receipt.txt", "producer.log", "tests.log",
            "friction.yaml",
        )
    )
    entries = []
    parts = []
    current = []
    current_bytes = 2
    part_idx = 0

    def flush():
        nonlocal part_idx, current, current_bytes
        if not current:
            return
        part_idx += 1
        name = f"evidence.part-{part_idx:03d}.json"
        p = out / name
        write_json(p, current)
        parts.append({"name": name, "bytes": p.stat().st_size, "sha256": sha_file(p)})
        current = []
        current_bytes = 2

    for p in files:
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8")
        orig_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        entries.append({"artifact": rel, "sha256": orig_sha, "bytes": len(text.encode("utf-8"))})
        chunk_size = 14000
        for offset in range(0, max(1, len(text)), chunk_size):
            item = {"artifact": rel, "offset_chars": offset, "text": text[offset:offset + chunk_size]}
            encoded = len(json.dumps(item, ensure_ascii=False).encode("utf-8")) + 4
            if current and current_bytes + encoded > MAX_PART_BYTES:
                flush()
            current.append(item)
            current_bytes += encoded
    flush()
    write_json(out / "manifest.json", {"schema": SCHEMA_PACKET, "artifacts": entries, "parts": parts})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--head", required=True)
    p1.add_argument("--resources", required=True)
    p1.add_argument("--spec", required=True)
    p1.add_argument("--root", required=True)
    p2 = sub.add_parser("execute")
    p2.add_argument("--head", required=True)
    p2.add_argument("--resources", required=True)
    p2.add_argument("--root", required=True)
    p2.add_argument("--base-root", required=True)
    pb = sub.add_parser("baseline")
    pb.add_argument("--resources", required=True)
    pb.add_argument("--root", required=True)
    p3 = sub.add_parser("pack")
    p3.add_argument("--root", required=True)
    p3.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "baseline":
        return cmd_baseline(args)
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "execute":
        return cmd_execute(args)
    return cmd_pack(args)


if __name__ == "__main__":
    raise SystemExit(main())
