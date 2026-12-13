"""Issue 91 A1: offline policy-only sensitivity; never imported by production."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

AUDIT_SHA = "2fa10a3d394d73b0c10fd27b3c4a5902e440559759a06740b7582d73067f69d5"
MANIFEST_SHA = "75ef57c9dd85f5d628e733de6a4a173259bc3c6e813ceac01506bf6a2fabe931"
STATUSES = ("supported", "uncertain", "deficient")
PAIRS = {
    ("supported", "supported"): "equal",
    ("supported", "uncertain"): "regression",
    ("supported", "deficient"): "regression",
    ("uncertain", "supported"): "improvement",
    ("uncertain", "uncertain"): "equal",
    ("uncertain", "deficient"): "regression",
    ("deficient", "supported"): "improvement",
    ("deficient", "uncertain"): "unresolved_contrast",
    ("deficient", "deficient"): "equal",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def commitment(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def contrast(findings, *, relief=(), vetoes=(), sensitivity="strict"):
    """Prototype only. Relief indexes require a separately established typed
    contrast, never inferred from historical reason text or status order.
    Neutral/optimistic modes are diagnostic counterfactuals, not admission."""
    if sensitivity not in ("strict", "neutral", "optimistic"):
        raise ValueError("invalid sensitivity")
    if not isinstance(findings, list) or not findings:
        raise ValueError("missing assessment")
    relief, vetoes = set(relief), set(vetoes)
    if not vetoes <= {"original", "proposal"}:
        raise ValueError("unbound veto")
    counts = Counter()
    eligible_relief = set()
    primary_defect = False
    seen = set()
    for i, f in enumerate(findings):
        key = " ".join(f["criterion"].casefold().split())
        if not key or key in seen:
            raise ValueError("invalid criterion identity")
        seen.add(key)
        pair = (f["original"], f["proposal"])
        effect = PAIRS[pair]
        materiality = f.get("materiality", "consequential")
        if materiality == "minor":
            counts["minor"] += 1
            continue
        if materiality != "consequential":
            raise ValueError("invalid materiality")
        primary_defect |= pair[0] == "deficient"
        if effect == "unresolved_contrast":
            eligible_relief.add(i)
            if i in relief or sensitivity == "optimistic":
                effect = "qualified_relief" if i in relief else "assumed_relief"
            elif sensitivity == "neutral":
                effect = "neutralized_contrast"
        counts[effect] += 1
    if not relief <= eligible_relief:
        raise ValueError("relief not bound to consequential contrast")
    improve = any(counts[k] for k in ("improvement", "qualified_relief", "assumed_relief"))
    block = counts["regression"] or counts["unresolved_contrast"] or "proposal" in vetoes
    choose_proposal = bool(improve and not block)
    return {
        "choice": "proposal" if choose_proposal else "original",
        "disposition": ("candidate_for_guarded_admission" if choose_proposal else
                        "unresolved_primary_preserved" if primary_defect or
                        "original" in vetoes or counts["unresolved_contrast"] else
                        "primary_preserved_not_certified_adequate"),
        "counts": dict(counts),
    }


def self_test():
    def finding(a, b, name="one", materiality="consequential"):
        return {"original": a, "proposal": b, "criterion": name,
                "dimension": "meaning", "source_basis": "authored fixture",
                "materiality": materiality}
    for (a, b), expected in PAIRS.items():
        d = contrast([finding(a, b)])
        assert d["counts"] == {expected: 1}, (a, b)
        assert (d["choice"] == "proposal") == (expected == "improvement")
    f = finding("deficient", "uncertain")
    assert contrast([f])["disposition"] == "unresolved_primary_preserved"
    assert contrast([f], relief=[0])["choice"] == "proposal"
    assert contrast([f], sensitivity="optimistic")["choice"] == "proposal"
    assert contrast([f], sensitivity="neutral")["choice"] == "original"
    good = finding("deficient", "supported", "two")
    bad = finding("supported", "uncertain", "three")
    assert contrast([f, good])["choice"] == "original"
    assert contrast([f, good], sensitivity="neutral")["choice"] == "proposal"
    assert contrast([f, good, bad], relief=[0])["choice"] == "original"
    assert contrast([good, {**bad, "materiality": "minor"}])["choice"] == "proposal"
    assert contrast([good], vetoes=["proposal"])["choice"] == "original"
    assert contrast([good], vetoes=["original", "proposal"])["disposition"] == "unresolved_primary_preserved"
    missing = {k: v for k, v in bad.items() if k != "materiality"}
    assert contrast([good, missing])["choice"] == "original"
    for findings, kwargs in (([], {}), ([good, good], {}), ([good], {"relief": [0]}),
                              ([good], {"vetoes": ["foreign"]})):
        try:
            contrast(findings, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid fixture admitted")
    return {"self_test": "PASS", "transition_cases": len(PAIRS)}


def verify_audit(path):
    if path.stat().st_size != 409671 or sha(path) != AUDIT_SHA:
        raise ValueError("audit archive identity mismatch")
    with tarfile.open(path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        manifests = [m for m in members if Path(m.name).name == "manifest.json"]
        if len(members) != 22 or len(manifests) != 1:
            raise ValueError("audit member count mismatch")
        with tar.extractfile(manifests[0]) as stream:
            if hashlib.sha256(stream.read()).hexdigest() != MANIFEST_SHA:
                raise ValueError("audit manifest identity mismatch")
    # The host admission receipt separately reconciles the 21 actual payload
    # commitments using the authenticated manifest's native schema.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    for name in ("audit", "contract", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--contract-sha256")
    p.add_argument("--checkpoint-sha256")
    a = p.parse_args()
    print(json.dumps(self_test()))
    if a.self_test:
        return
    if not all((a.audit, a.contract, a.checkpoint, a.output,
                a.contract_sha256, a.checkpoint_sha256)):
        p.error("authenticated paths and digests required")
    verify_audit(a.audit)
    before = {str(a.contract): sha(a.contract), str(a.checkpoint): sha(a.checkpoint)}
    if before[str(a.contract)] != a.contract_sha256 or before[str(a.checkpoint)] != a.checkpoint_sha256:
        raise ValueError("retained input identity mismatch")
    from nvidia_transcribe.review_execution import evaluate_findings
    from nvidia_transcribe.review_projection import replay_comparisons
    import nvidia_transcribe.review_execution as execution
    import nvidia_transcribe.review_projection as projection
    root = Path(__file__).resolve().parents[2]
    for module in (execution, projection):
        if not Path(module.__file__).resolve().is_relative_to(root / "src"):
            raise ValueError("incorrect production import")
    contract = json.loads(a.contract.read_text(encoding="utf-8"))
    checkpoint = json.loads(a.checkpoint.read_text(encoding="utf-8"))
    replay = replay_comparisons(contract, checkpoint)
    decisions = replay["decisions"]
    if replay["decision_count"] != 277 or sum(d["atomic"] for d in decisions) != 74:
        raise ValueError("retained cohort cardinality mismatch")
    counts, transitions = Counter(), Counter()
    rows = []
    for d in decisions:
        key = (d["batch_key"], d["request_sha256"], d["owner"])
        request = checkpoint["records"][d["batch_key"]]["record"]["requests"][d["request_sha256"]]
        payload = json.loads(request["messages"][-1]["content"])
        row = {"owner_key": list(key), "owner_sha256": commitment(key),
               "atomic": d["atomic"], "members": [x["id"] for x in d["allocation"]],
               "baseline_choice": d["replayed_choice"],
               "final_statuses": [x["selection_status"] for x in d["allocation"]],
               "allocation_sha256": commitment(d["allocation"]),
               "response_sha256": d["response_sha256"],
               "messages_sha256": commitment(request["messages"]),
               "schema_sha256": commitment(request["schema"]),
               "exposure": {k: {"sha256": commitment(v),
                                "count": len(v) if isinstance(v, (list, dict)) else None}
                            for k, v in payload.items()},
               "findings": d["findings"], "reason": d["reason"]}
        counts["baseline_" + d["replayed_choice"]] += 1
        if d.get("preference") is not None:
            row["preferred_receipt"] = d["preference"]
            counts["preferred_owners"] += 1
        else:
            observed = evaluate_findings({"findings": d["findings"], "reason": d["reason"]})
            if observed["choice"] != d["replayed_choice"]:
                raise ValueError("baseline reducer mismatch")
            for f in d["findings"]:
                transitions[(f.get("materiality", "consequential"),
                             f["original"], f["proposal"])] += 1
            for mode in ("strict", "neutral", "optimistic"):
                result = contrast(d["findings"], sensitivity=mode)
                row[mode] = result
                counts[mode + "_" + result["choice"]] += 1
                if result["choice"] != d["replayed_choice"]:
                    counts[mode + "_changed"] += 1
        rows.append(row)
    if len({r["owner_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate replay owner")
    if any(sha(Path(path)) != value for path, value in before.items()) or sha(a.audit) != AUDIT_SHA:
        raise ValueError("retained input changed")
    a.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    # Full private rows are never printed or committed. Canonical replay contains
    # original text; keep it local and supply bounded diagnostic extracts privately.
    for name, value in (("owner-ledger.json", rows), ("canonical-replay.json", replay),
                        ("summary.json", {"owners": len(rows), "atomic": 74,
                          "counts": dict(counts),
                          "transitions": [{"materiality": k[0], "original": k[1],
                                           "proposal": k[2], "count": v}
                                          for k, v in sorted(transitions.items())],
                          "not_compared": len(replay["rows_without_final_comparison_reference"]),
                          "contract_sha256": a.contract_sha256,
                          "checkpoint_sha256": a.checkpoint_sha256,
                          "audit_sha256": AUDIT_SHA,
                          "scope": "policy counterfactuals before post-selection guards; no quality or promotion claim"})):
        with (a.output / name).open("x", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
    print(json.dumps({"result": "REPLAY_COMPLETE", "owners": len(rows), "atomic": 74,
                      "counts": dict(counts)}))


if __name__ == "__main__":
    main()
