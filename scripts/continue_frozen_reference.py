"""Continue #73 Slice 6 once; no generation or reference re-extraction."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import os
from pathlib import Path
import tarfile

from nvidia_transcribe.recording_context import digest
from scripts import assess_frozen_reference as a, reference_qc as qc
from scripts.semantic_evidence import admit_source

SCHEMA = "nemovox-reference-assessment-continuation/v1"
SOURCE = {"commit": "383116d32faed3d153c0a9e5c4970167560cab46",
          "tree": "660b730d347cc2d2e204fc849d8c5cbbc67f32ac"}
ARCHIVE = "368e730d11b0db3279cf68114a04e2407baad5a2468899cff6d2d949477f7479"
MANIFEST = "acfa29fc957c8131e90d87cf3661f1ec54115c1f5e4f70c8725b7b4adc6741b5"
FREEZES = ("4a539cdc265db5f3696ef5e482c754e2c44bbeb5a30042d9dca5903dddaf9955",
           "a99708385b3e1102c0e0df222384f6dd70c571f2b125bf51159ed3d0c539b516")
PREPARED = ("07163281070b36be71f5fcf50d97c3a4fb20277f89828bedc1ddabd4d29e84df",
            "efe91fa84882652c054d6f890efb5a459b8dd014f1b022877b7010ad01429193")
OLD_SPEC = "4940bf97b17fb82a7b08091342bd49a3efbcb78ed18d2400666baa6e4ad4a1cb"
OLD_EVIDENCE = "58183c7c2c914fbf0e330bdc2553160cfb148e40e8bc950b1f9a2ec769019f50"
OLD_BINDING = "ec5fbb8fe784a7ecf5c8f4db539e883350fa0cc230cc1dbea18cc89b866122b3"
OLD_LISTING = "1a73a7b03d9d3a7a889d6a11d666714c4d80bbe530e6e3df338c7da66e314efc"
OLD_RESPONSE = "eae0aa216f20cce2465385c5cbebede3d888cd217b2d03b1b261bc384063edef"
OLD_REQUEST = "d916676c5480b841e91115fcef4ecb288749cb53c24e75e07fe5b6883cd616e7"
MODEL_ARTIFACT = "65f9d2ab1161e95d65ecdb20858b42ae937bb40c92d3dabf969fd47bfd03c0cb"
POLICY = "ninfer-created-volatile/v1"
PRIOR_ATTEMPTS = 1
CUMULATIVE_CAP = 15
require = a.require


def archive(path):
    a.q.check_file(path, {"bytes": 7346, "sha256": ARCHIVE})
    with tarfile.open(path, "r:gz") as tar:
        ms = tar.getmembers()
        require(len(ms) == 6 and len({m.name for m in ms}) == 6 and all(
            m.isfile() and Path(m.name).name == m.name and 0 <= m.size <= 1000000
            for m in ms), "Unsafe retained archive")
        raw = {m.name: tar.extractfile(m).read() for m in ms}
    require(a.hash_bytes(raw["manifest.json"]) == MANIFEST, "Prior manifest drift")
    manifest = json.loads(raw["manifest.json"])
    require(manifest["producer"] == manifest["exporter"] == SOURCE and
            set(raw) - {"manifest.json"} == {m["name"] for m in manifest["members"]} and
            all(len(raw[m["name"]]) == m["bytes"] and
                a.hash_bytes(raw[m["name"]]) == m["sha256"] for m in manifest["members"]),
            "Prior archive member identity drift")
    return {k: json.loads(v) for k, v in raw.items()}


def stable_descriptor(descriptor):
    """NInfer model-listing metadata, not a process/asset identity substitute.

    Omit exactly the known volatile top-level timestamp, not arbitrary
    unknown fields or nested metadata. A present timestamp must be a valid
    nonnegative integer. Missing and present timestamps are not binding data.
    """
    require(isinstance(descriptor, dict), "Invalid model descriptor")
    if "created" in descriptor:
        require(type(descriptor["created"]) is int and descriptor["created"] >= 0,
                "Invalid NInfer created metadata")
    return {k: v for k, v in descriptor.items() if k != "created"}


def stable_listing(spec, status, raw):
    return digest(stable_descriptor(a.model_descriptor(spec, status, raw)))


def witness_bytes(root, receipt):
    """Read an actual retained byte span, not a reconstructed descriptor."""
    require(set(receipt) == {"path", "offset", "length", "source_sha256", "span_sha256"}
            and type(receipt["offset"]) is int and receipt["offset"] >= 0
            and type(receipt["length"]) is int and 0 < receipt["length"] <= 1048576,
            "Invalid historical observation receipt")
    root = Path(root).resolve(strict=True)
    rel = Path(receipt["path"])
    require(not rel.is_absolute() and ".." not in rel.parts, "Historical observation outside root")
    path = (root / rel).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file() and not (root / rel).is_symlink()
            and qc.sha_file(path) == receipt["source_sha256"], "Historical observation drift")
    with path.open("rb") as stream:
        stream.seek(receipt["offset"])
        data = stream.read(receipt["length"])
    require(len(data) == receipt["length"] and a.hash_bytes(data) == receipt["span_sha256"],
            "Historical observation span drift")
    return data


def recover_control(spec, before, after, raw, old_listing):
    """Called only after the pinned historical attempt has been authenticated."""
    require(a.hash_bytes(raw) == OLD_RESPONSE and len(raw) == 9873,
            "Historical control response drift")
    if before is None and after is None:
        return {"status": "INSUFFICIENT_HISTORICAL_EVIDENCE",
                "reason": "original_pre_post_listing_preimages_unavailable",
                "labels": {}, "response_sha256": OLD_RESPONSE}
    require(before is not None and after is not None, "Both historical observations required")
    pre = a.model_descriptor(spec, 200, before)
    post = a.model_descriptor(spec, 200, after)
    require(digest(pre) == old_listing and digest(post) != old_listing,
            "Historical listing does not reproduce original rejection")
    if stable_descriptor(pre) != stable_descriptor(post):
        return {"status": "INSUFFICIENT_HISTORICAL_EVIDENCE",
                "reason": "historical_stable_listing_difference",
                "labels": {}, "response_sha256": OLD_RESPONSE,
                "before_sha256": a.hash_bytes(before), "after_sha256": a.hash_bytes(after)}
    require("created" in pre and "created" in post and pre["created"] != post["created"],
            "Expected observed historical timestamp difference")
    reply = json.loads(raw, object_pairs_hook=a.unique_object)
    require(reply.get("model") == spec["model_id"] and isinstance(reply.get("id"), str)
            and len(reply.get("choices", [])) == 1
            and reply["choices"][0].get("finish_reason") == "stop",
            "Historical control terminal mismatch")
    labels, diagnostic = a.decode_grades(a.synthetic_controls(), reply)
    # A decoded negative control is never re-sampled. Even an invalid
    # semantic response from an authenticated terminal counts as failure.
    return {"status": "RECOVERED_PASS" if a.controls_pass(labels) else "RECOVERED_FAIL",
            "reason": "historical_timestamp_only_rejection",
            "labels": labels, "diagnostic": diagnostic,
            "response_sha256": OLD_RESPONSE, "before_sha256": a.hash_bytes(before),
            "after_sha256": a.hash_bytes(after), "stable_listing_sha256": digest(stable_descriptor(pre)),
            "response_id_sha256": digest(reply["id"])}


def admit(args):
    packet = archive(args.prior_archive)
    root = Path(args.prior_root).resolve(strict=True)
    private = root / "host-private"
    prepared = []
    for alias, fh, ph in zip(("rec_04", "rec_11"), FREEZES, PREPARED, strict=True):
        f = qc.read(private / (alias + "-frozen.json"))
        p = qc.read(private / (alias + "-prepared.json"))
        a.validate_prepared(p, ph, f, fh)
        require(f["proof"]["freeze_producer"] == SOURCE, "Frozen producer drift")
        prepared.append(p)
    require([len(p["questions"]) for p in prepared] == [15, 14] and
            len(a.schedule(prepared)) == 14 and all(
                m["alignment"]["status"] == "aligned" for p in prepared for m in p["mapping"].values()),
            "Frozen assessment denominator drift")
    spec = qc.read(private / "judge-spec.json")
    evidence = qc.read(private / "judge-identity.json")
    require(digest(spec) == OLD_SPEC and digest(evidence) == OLD_EVIDENCE and
            spec["model_artifact_sha256"] == MODEL_ARTIFACT and spec["port"] == 8001 and
            spec["context_limit"] == 262144, "Historical judge identity drift")
    a.validate_judge(spec, evidence)
    old = private / "judge-run"
    binding = qc.read(old / "judge-binding.json")
    require(digest(binding) == OLD_BINDING and binding["model_listing_sha256"] == OLD_LISTING,
            "Historical judge binding drift")
    old_result = a.replay_judge(prepared, spec, evidence, old, SOURCE)
    proj = packet["reference-assessment-projection.json"]
    runtime = packet["judge-runtime.json"]
    abort = old_result["aborted"]
    require(proj["aborted"] == abort == runtime["request_accounting"]["aborted"] and
            old_result["binding_sha256"] == proj["binding_sha256"] == OLD_BINDING and
            not old_result["receipts"] and not old_result["labels"] and not old_result["controls_pass"] and
            proj["assessment_attempts"] == 1 and proj["assessment_terminal_calls"] == 0 and
            abort["name"] == "controls" and abort["request_sha256"] == OLD_REQUEST and
            abort["response_sha256"] == OLD_RESPONSE and
            abort["error_sha256"] == digest("Judge model drift after response") and
            abort["status"] == "UNVERIFIED_ATTEMPT_NO_REPLAY" and
            runtime["service_and_gpu_lifecycle"]["final_restored_state"]["pending_owned_attempts"] == 0,
            "Historical terminal/rejection evidence drift")
    raw = (old / "00-controls.response.raw").read_bytes()
    before = after = None
    witness_sha = None
    if args.historical_witness:
        witness = qc.read(args.historical_witness)
        require(set(witness) == {"before", "after"}, "Invalid historical listing witness")
        before, after = (witness_bytes(root, witness[k]) for k in ("before", "after"))
        witness_sha = digest(witness)
    recovery = recover_control(spec, before, after, raw, OLD_LISTING)
    result = {"schema": SCHEMA, "historical_source": SOURCE, "historical_archive_sha256": ARCHIVE,
              "historical_binding_sha256": OLD_BINDING, "historical_spec_sha256": OLD_SPEC,
              "historical_attempt": abort, "historical_attempts": PRIOR_ATTEMPTS,
              "historical_terminal_receipts": 0, "historical_witness_sha256": witness_sha,
              "freeze_sha256": list(FREEZES), "prepared_sha256": list(PREPARED),
              "control_recovery": recovery, "prepared_cases": 29,
              "natural_batches": 13, "historical_generation": 92, "new_generation": 0}
    return prepared, spec, evidence, result


def process_snapshot(pid, port):
    """Read actual local Linux serving process and loopback listener ownership.

    Process epoch, executable identity and argv must stay unchanged during
    the single owned assessor session. Raw argv and paths are not exported.
    """
    require(type(pid) is int and pid > 1, "Invalid local judge PID")
    proc = Path("/proc") / str(pid)
    stat = (proc / "stat").read_text()
    # comm may contain spaces or parentheses; fields after its closing ')'.
    tail = stat[stat.rfind(")") + 2:].split()
    require(len(tail) > 19 and tail[0] not in ("Z", "X"), "Judge process unavailable")
    exe = proc / "exe"
    target = os.readlink(exe)
    require(Path(target).name == "ninfer-serve", "Expected direct NInfer process")
    st = exe.stat()
    inodes = set()
    for fd in (proc / "fd").iterdir():
        try:
            link = os.readlink(fd)
        except FileNotFoundError:
            continue
        if link.startswith("socket:[") and link.endswith("]"):
            inodes.add(link[8:-1])
    require(os.readlink(proc / "ns/net") == os.readlink("/proc/self/ns/net"),
            "Judge is not in the client network namespace")
    listeners = set()
    # Actual localhost HTTP connectivity also checks a dual-stack bind.
    # Do not require an IPv4-only server if it owns the applicable socket.
    for filename, addresses in (
            ("tcp", {"0100007F", "00000000"}),
            ("tcp6", {"0" * 32, "0000000000000000FFFF00000100007F"})):
        net = proc / "net" / filename
        if not net.exists() and filename == "tcp6":
            continue
        for line in net.read_text().splitlines()[1:]:
            fields = line.split()
            addr, local_port = fields[1].split(":")
            if fields[3] == "0A" and int(local_port, 16) == port and addr in addresses:
                listeners.add(fields[9])
    require(listeners and listeners <= inodes, "Direct judge listener not owned by PID")
    return {"pid": pid, "port": port, "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "start_ticks": tail[19], "executable": [st.st_dev, st.st_ino, st.st_size,
                                                  st.st_mtime_ns, st.st_ctime_ns],
            "argv_sha256": a.hash_bytes((proc / "cmdline").read_bytes()),
            "listener_inodes": sorted(listeners)}


def validate_runtime_proof(proof, spec):
    """Observed host evidence, not permission to change the selected judge."""
    require(proof["backend"] == "ninfer-serve" and proof["prior_identity_evidence_sha256"] == OLD_EVIDENCE
            and proof["model_artifact_sha256"] == spec["model_artifact_sha256"] == MODEL_ARTIFACT
            and qc.is_sha(proof["current_executable_sha256"])
            and proof["prior_effective_settings"] == proof["current_effective_settings"]
            and isinstance(proof["prior_effective_settings"], dict)
            and bool(proof["prior_effective_settings"])
            and all(isinstance(proof[k], list) and proof[k] and all(
                isinstance(x, dict) and qc.is_sha(x.get("sha256")) and x.get("observation")
                and isinstance(x.get("path"), str) and bool(x["path"])
                for x in proof[k]) for k in ("prior_observations", "current_observations")),
            "Fixed assessor continuity not established")
    settings = proof["current_effective_settings"]
    require(settings["model_id"] == spec["model_id"] and settings["context_limit"] == spec["context_limit"]
            and settings["model_artifact_sha256"] == MODEL_ARTIFACT and settings["port"] == spec["port"]
            and bool(settings.get("backend_identity")) and bool(settings.get("effective_launch_options")),
            "Incomplete effective judge settings")


def verify_runtime_observations(proof, prior_root, current_root):
    """The comparison must reference actual retained/current evidence files.

    A full observed launch identity can establish settings without requiring
    a redundant field-by-field attestation for every option. The agent must
    identify the actual semantic settings in the underlying evidence.
    """
    for name, base in (("prior_observations", prior_root), ("current_observations", current_root)):
        base = Path(base).resolve(strict=True)
        for receipt in proof[name]:
            rel = Path(receipt["path"])
            require(not rel.is_absolute() and ".." not in rel.parts, "Runtime evidence outside root")
            path = (base / rel).resolve(strict=True)
            require(path.is_relative_to(base) and path.is_file() and not (base / rel).is_symlink()
                    and qc.sha_file(path) == receipt["sha256"], "Runtime observation identity drift")


def make_session(old_spec, old_evidence, proof, process):
    if proof is None:
        require(process is None, "Unexpected process without runtime proof")
        return {"spec": old_spec, "evidence": old_evidence, "process": None, "runtime_proof": None}
    validate_runtime_proof(proof, old_spec)
    require(process["port"] == old_spec["port"], "Judge process port drift")
    # Historical process evidence remains historical, not copied as current.
    evidence = {k: old_spec[k] for k in ("port", "model_id", "model_family",
                                        "model_artifact_sha256", "context_limit")}
    evidence.update(host_local_only=True, distinct_from_comparator=True,
                    runtime_identity_sha256=digest(
                        {"process": process, "runtime_proof_sha256": digest(proof)}),
                    prior_identity_evidence_sha256=OLD_EVIDENCE,
                    current_process=process, runtime_proof_sha256=digest(proof))
    spec = {**old_spec, "runtime_identity_sha256": evidence["runtime_identity_sha256"],
            "identity_evidence_sha256": digest(evidence)}
    a.validate_judge(spec, evidence)
    return {"spec": spec, "evidence": evidence, "process": process, "runtime_proof": proof}


class Observer:
    """Retain full private GET observations; compare stable identity only."""
    def __init__(self, root, process):
        self.root = Path(root)
        self.process = process

    def __call__(self, spec, phase):
        before = process_snapshot(self.process["pid"], spec["port"])
        require(before == self.process, "Judge process binding drift before listing")
        status, raw = a.http_exchange(spec, "GET", "/v1/models")
        # Save the raw body even if subsequent process/descriptor checks fail.
        qc.write_new(self.root / (phase + ".model-observation.json"),
                     {"phase": phase, "status": status,
                      "raw_base64": base64.b64encode(raw).decode("ascii"),
                      "raw_sha256": a.hash_bytes(raw), "process_before": before})
        after = process_snapshot(self.process["pid"], spec["port"])
        qc.write_new(self.root / (phase + ".process-after.json"), after)
        require(after == self.process, "Judge process binding drift after listing")
        return stable_listing(spec, status, raw)


def continuation(admission, session):
    return {"schema": SCHEMA, "identity_policy": POLICY, "admission_sha256": digest(admission),
            "session_sha256": digest(session), "control_recovery": admission["control_recovery"],
            "prior_attempts": PRIOR_ATTEMPTS, "cumulative_ceiling": CUMULATIVE_CAP}


def observations(root, session, result, binding):
    """Offline positive receipt binding, never convert a failed probe to PASS."""
    root = Path(root)
    success = {"initial"} if binding["model_listing_sha256"] is not None else set()
    for r in result["receipts"]:
        success.update(("pre-" + r["name"], "post-" + r["name"]))
    allowed = set(success)
    abort = result["aborted"]
    if abort:
        allowed.add("pre-" + abort["name"])
        if abort["status"] == "UNVERIFIED_ATTEMPT_NO_REPLAY":
            success.add("pre-" + abort["name"])
            allowed.add("post-" + abort["name"])
    # The pre probe for a posted but unverified attempt was successful.
    by_phase = {p.name.removesuffix(".model-observation.json"): p
                for p in root.glob("*.model-observation.json")}
    after = {p.name.removesuffix(".process-after.json"): p
             for p in root.glob("*.process-after.json")}
    require(success <= set(by_phase) <= allowed and success <= set(after) <= set(by_phase),
            "Missing or unexpected identity observation")
    projection = {}
    for phase, path in sorted(by_phase.items()):
        obs = qc.read(path)
        raw = base64.b64decode(obs["raw_base64"], validate=True)
        require(obs["phase"] == phase and a.hash_bytes(raw) == obs["raw_sha256"]
                and obs["process_before"] == session["process"], "Model observation drift")
        later = qc.read(after[phase]) if phase in after else None
        stable = full = created = None
        if phase in success:
            require(later == session["process"], "Terminal process observation drift")
            descriptor = a.model_descriptor(session["spec"], obs["status"], raw)
            stable = digest(stable_descriptor(descriptor))
            full = digest(descriptor)
            created = descriptor.get("created")
            require(stable == binding["model_listing_sha256"], "Terminal stable listing drift")
        projection[phase] = {"raw_sha256": obs["raw_sha256"], "observation_sha256": digest(obs),
                             "process_before_sha256": digest(obs["process_before"]),
                             "after_sha256": digest(later) if later is not None else None,
                             "stable_listing_sha256": stable, "descriptor_sha256": full,
                             "created": created, "qualified": phase in success}
    return projection


def count_attempts(result):
    return len(result["receipts"]) + int(result["aborted"] is not None and
                                        result["aborted"]["status"] == "UNVERIFIED_ATTEMPT_NO_REPLAY")


def run(args, prepared, old_spec, old_evidence, admission, producer):
    recovered_failure = admission["control_recovery"]["status"] == "RECOVERED_FAIL"
    if recovered_failure:
        require(args.runtime_proof is None and args.pid is None, "Do not start judge after failed control")
        session = make_session(old_spec, old_evidence, None, None)
    else:
        require(args.runtime_proof and args.pid, "Actual current runtime proof and PID required")
        proof = qc.read(args.runtime_proof)
        validate_runtime_proof(proof, old_spec)
        require(Path(args.runtime_proof).resolve().parent == Path(args.output).parent.resolve(),
                "Runtime proof must be beside continuation run directory")
        verify_runtime_observations(proof, args.prior_root, Path(args.output).parent)
        process = process_snapshot(args.pid, old_spec["port"])
        require(qc.sha_file(Path("/proc") / str(args.pid) / "exe") == proof["current_executable_sha256"]
                and process_snapshot(args.pid, old_spec["port"]) == process,
                "Current NInfer executable/process drift")
        session = make_session(old_spec, old_evidence, proof, process)
    ctx = continuation(admission, session)
    work, _, _ = a.judge_work(prepared, ctx)
    require(PRIOR_ATTEMPTS + len(work) <= CUMULATIVE_CAP and
            len(work) <= (13 if admission["control_recovery"]["status"] == "RECOVERED_PASS" else 14),
            "Prospective continuation budget exceeded")
    root = Path(args.output)
    observer = Observer(root, session["process"])
    result = a.run_judge(prepared, session["spec"], session["evidence"], root, producer,
                         continuation=ctx, observe=observer)
    qc.write_new(root / "continuation-session.json", session)
    binding = qc.read(root / "judge-binding.json")
    obs = observations(root, session, result, binding)
    attempts = count_attempts(result)
    require(PRIOR_ATTEMPTS + attempts <= CUMULATIVE_CAP and
            attempts <= (13 if admission["control_recovery"]["status"] == "RECOVERED_PASS" else 14),
            "Assessment budget exceeded")
    qc.write_new(root / "continuation-seal.json", {"context": ctx, "result_sha256": digest(result),
                   "observations": obs, "new_attempts": attempts})
    return result


def coverage(prepared, result):
    reports = [a.summarize(p, result) for p in prepared] if result["controls_pass"] else []
    changed = []
    counts = Counter()
    for p in prepared:
        for key, m in p["mapping"].items():
            label = result["labels"].get(key, {})
            grades = label.get("grades", {}) if label.get("attribution") == "attributable" else {}
            valid = {k: v for k, v in grades.items() if v in a.GRADES}
            counts["cases"] += 1
            counts["fully_scored" if set(valid) == set(m["allocations"]) else
                   "partially_scored" if valid else "unscored"] += 1
            c = "S5_C2" if p["alias"] == "rec_04" else "S5_C1"
            if m["cohort"] == "frozen_owner" and m["selected"]["S5_B"] != m["selected"][c]:
                b, cc = m["selected"]["S5_B"], m["selected"][c]
                changed.append({"alias": p["alias"], "owner": m["key"], "case_id": key,
                                "B": b, "C": cc, "B_grade": valid.get(b), "C_grade": valid.get(cc),
                                "attribution": label.get("attribution", "unassessed"),
                                "scored": b in valid and cc in valid})
    require(counts["cases"] == 29 and len(changed) == 4, "Frozen comparison denominator drift")
    return reports, dict(counts), changed


def project(args, prepared, old_spec, old_evidence, admission, producer, exporter):
    root = Path(args.run_root)
    session = qc.read(root / "continuation-session.json")
    require(session == make_session(old_spec, old_evidence, session["runtime_proof"], session["process"]),
            "Retained current session drift")
    if session["runtime_proof"] is not None:
        verify_runtime_observations(session["runtime_proof"], args.prior_root, root.parent)
    ctx = continuation(admission, session)
    result = a.replay_judge(prepared, session["spec"], session["evidence"], root, producer,
                            continuation=ctx)
    binding = qc.read(root / "judge-binding.json")
    obs = observations(root, session, result, binding)
    attempts = count_attempts(result)
    require(PRIOR_ATTEMPTS + attempts <= CUMULATIVE_CAP and
            attempts <= (13 if admission["control_recovery"]["status"] == "RECOVERED_PASS" else 14),
            "Assessment budget exceeded")
    require(qc.read(root / "continuation-seal.json") == {"context": ctx, "result_sha256": digest(result),
                  "observations": obs, "new_attempts": attempts}, "Continuation seal drift")
    reports, counts, changed = coverage(prepared, result)
    receipts = [{**{k: v for k, v in r.items() if k not in ("usage", "response_id")},
                 "response_id_sha256": digest(r["response_id"]),
                 "usage": {k: v for k, v in (r["usage"] or {}).items()
                           if k in ("prompt_tokens", "completion_tokens", "total_tokens") and type(v) is int}}
                for r in result["receipts"]]
    value = {"schema": SCHEMA, "producer": producer, "exporter": exporter, "admission": admission,
             "session_sha256": digest(session), "model_artifact_sha256": session["spec"]["model_artifact_sha256"],
             "runtime_identity_sha256": session["spec"]["runtime_identity_sha256"],
             "identity_evidence_sha256": session["spec"]["identity_evidence_sha256"],
             "binding_sha256": digest(binding), "identity_observations": obs,
             "prior_assessment_attempts": PRIOR_ATTEMPTS, "new_assessment_attempts": attempts,
             "cumulative_assessment_attempts": PRIOR_ATTEMPTS + attempts, "new_terminal_receipts": len(receipts),
             "new_generation": 0, "historical_generation": 92,
             "controls_pass": result["controls_pass"], "synthetic_labels": {
                 k: v for k, v in result["labels"].items() if k in ("x1", "x2")},
             "failures": result["failures"], "aborted": result["aborted"], "receipts": receipts,
             "case_coverage": counts, "bc_changed_choices": changed, "reports": reports,
             "prior_wall_screen": "FAIL_NOT_WAIVED",
             "limitations": ["operator_assumed_reference", "model_mediated_exposed",
                             "not_held_out", "not_source_truth", "not_human_calibrated"]}
    qc.write_new(args.output, value)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("admit", "run", "project"):
        p = sub.add_parser(cmd)
        for k in ("source-root", "expected-commit", "prior-root", "prior-archive", "output"):
            p.add_argument("--" + k, required=True)
        p.add_argument("--historical-witness")
        if cmd != "admit":
            p.add_argument("--admission", required=True)
        if cmd == "run":
            p.add_argument("--pid", type=int)
            p.add_argument("--runtime-proof")
            p.add_argument("--confirm-continuation", action="store_true", required=True)
        if cmd == "project":
            p.add_argument("--run-root", required=True)
            p.add_argument("--producer-commit", required=True)
    args = parser.parse_args(argv)
    admit_source(args.source_root, args.expected_commit)
    require(Path(__file__).resolve().is_relative_to(Path(args.source_root).resolve()) and
            all(Path(m.__file__).resolve().is_relative_to(Path(args.source_root).resolve())
                for m in (a, qc, a.q)), "Wrong continuation import root")
    exporter = {k: v for k, v in a.q.execution_identity(args, args.expected_commit).items()
                if k in ("commit", "tree")}
    historical = {k: v for k, v in a.q.execution_identity(args, SOURCE["commit"]).items()
                  if k in ("commit", "tree")}
    require(historical == SOURCE, "Historical source identity drift")
    prepared, spec, evidence, admission = admit(args)
    if args.command == "admit":
        qc.write_new(args.output, admission)
        print(json.dumps({"control_recovery": admission["control_recovery"]["status"],
                          "cases": admission["prepared_cases"], "natural_batches": 13}))
        return 0
    require(qc.read(args.admission) == admission, "Offline admission changed")
    if args.command == "run":
        result = run(args, prepared, spec, evidence, admission, exporter)
    else:
        producer = {k: v for k, v in a.q.execution_identity(args, args.producer_commit).items()
                    if k in ("commit", "tree")}
        result = project(args, prepared, spec, evidence, admission, producer, exporter)
    print(json.dumps({"new_attempts": count_attempts(result), "controls_pass": result["controls_pass"],
                      "aborted": result["aborted"] is not None, "failures": result["failures"]}))
    return 0 if result["controls_pass"] and not result["aborted"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
