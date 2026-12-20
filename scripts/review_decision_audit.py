"""Reconstruct each review owner's actual eligible allocations and decision path.

Read-only and deterministic: it replays the final contract's comparator records
through the canonical ``replay_comparisons`` and gathers, for every comparison
owner, the complete allocations that were actually present (primary MT, initial
and supplemented proposals, connected-unit candidates, corrective
incumbent/earlier/generated/repair candidates), the binding typed findings and
dispositions, the corrective outcome, the selected review text and the delivered
ASS/SRT text. Nothing is synthesized: a role is listed only when the receipt
holds it. Output is private diagnostic material (it contains dialogue).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from nvidia_transcribe.review_projection import replay_comparisons

SCHEMA = "nemovox-private-decision-path/v1"


def _allocation_key(allocation):
    return hashlib.sha256(json.dumps([[a["id"], a["english"]] for a in allocation],
                                     ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _add(candidates, role, allocation, **extra):
    if not allocation or any(not isinstance(a.get("english"), str) for a in allocation):
        return
    allocation = [{"id": a["id"], "english": a["english"]} for a in allocation]
    key = _allocation_key(allocation)
    for c in candidates:
        if c["allocation_sha256"] == key:
            if role not in c["roles"]:
                c["roles"].append(role)
            return
    candidates.append({"allocation_sha256": key, "roles": [role], "allocation": allocation, **extra})


def _cue_text(lineage):
    out = {}
    for cue in lineage or []:
        if cue.get("disposition") == "displayed":
            out.setdefault(cue["occurrence_id"], []).append(cue.get("text"))
    return out


def reconstruct(contract, checkpoint, metadata=None):
    replay = replay_comparisons(contract, checkpoint)
    rows = {u["id"]: u for u in contract["utterances"]}
    entries, corrective = {}, {}
    for wrapped in checkpoint["records"].values():
        record = wrapped["record"]
        entries.update(record.get("entries") or {})
        for owner, item in (record.get("corrective_realization") or {}).items():
            if isinstance(item, dict):
                corrective[owner] = item
    ass = _cue_text((metadata or {}).get("cue_lineage"))
    srt = _cue_text((metadata or {}).get("srt_cue_lineage"))
    owners, covered = [], set()
    for decision in replay["decisions"]:
        members = [a["id"] for a in decision["allocation"]]
        covered.update(members)
        candidates = []
        _add(candidates, "primary", [{"id": u, "english": rows[u].get("machine_translated_text")} for u in members])
        initial = [entries.get(u, {}).get("initial_proposal") for u in members]
        if all(isinstance(x, dict) for x in initial):
            _add(candidates, "initial_proposal", [{"id": u, "english": x["corrected_text"]} for u, x in zip(members, initial)])
        _add(candidates, "effective_comparison_proposal", [{"id": a["id"], "english": a.get("proposal")} for a in decision["allocation"]])
        for side, cand in (decision.get("assessment_pair") or {}).items():
            _add(candidates, f"assessed_{side}:{cand.get('kind')}", cand.get("allocation"))
        for u in members:
            unit = rows[u].get("translation_unit_candidate")
            if isinstance(unit, dict) and unit.get("allocation"):
                _add(candidates, "connected_unit_candidate", unit["allocation"])
        plans = []
        for owner, item in corrective.items():
            plan = item.get("plan") or {}
            if not set(plan.get("members") or []) & set(members):
                continue
            for role in ("primary", "proposal", "incumbent", "earlier"):
                if isinstance(plan.get(role), dict):
                    _add(candidates, f"corrective_{role}", plan[role].get("allocation"))
            result = item.get("result") or {}
            generated = (result.get("generation") or {}).get("candidate")
            if isinstance(generated, dict):
                _add(candidates, f"corrective_generated:{generated.get('kind')}", generated.get("allocation"))
            repair = result.get("repair_assessment") or {}
            base = plan.get("base_decision") or {}
            earlier = (result.get("earlier_assessment") or {}).get("decision") or {}
            plans.append({"owner": owner, "members": plan.get("members"), "opportunity_class": plan.get("opportunity_class"),
                          "admitted": item.get("admitted"), "status": result.get("status"),
                          "base_choice": base.get("choice"), "base_dispositions": plan.get("dispositions"),
                          "base_findings": base.get("findings"), "incumbent_adequate": plan.get("incumbent_adequate"),
                          "repairable": plan.get("repairable"),
                          "earlier_choice": earlier.get("choice"),
                          "earlier_dispositions": earlier.get("meaning_dispositions"),
                          "earlier_findings": earlier.get("findings"),
                          "selected_kind": (result.get("selected") or {}).get("kind"),
                          "selected_allocation_sha256": _allocation_key(result["selected"]["allocation"])
                          if isinstance(result.get("selected"), dict) else None,
                          "repair_disposition": repair.get("disposition"), "repair_admitted": repair.get("admitted")})
        selected = [{"id": u, "english": rows[u].get("translated_text")} for u in members]
        _add(candidates, "delivered_review_text", selected)
        owners.append({
            "owner": decision["owner"], "batch_key": decision["batch_key"], "atomic": decision["atomic"],
            "members": members,
            "source": [{"id": u, "source_text": rows[u].get("source_text"), "speaker_id": rows[u].get("speaker_id"),
                        "interval": [rows[u].get("source_start"), rows[u].get("source_end")]} for u in members],
            "candidates": candidates,
            "comparison": {"choice": decision["replayed_choice"], "selection_authority": decision.get("selection_authority"),
                           "meaning_dispositions": decision.get("meaning_dispositions"), "findings": decision.get("findings"),
                           "request_sha256": decision["request_sha256"], "response_sha256": decision["response_sha256"]},
            "corrective": plans,
            "row_status": {u: rows[u].get("translation_review_status") for u in members},
            "selected_allocation_sha256": _allocation_key(selected),
            "delivered": {u: {"ass": ass.get(u), "srt": srt.get(u)} for u in members},
        })
    unreviewed = [x for x in replay.get("rows_without_final_comparison_reference", []) if x["id"] not in covered]
    return {"schema": SCHEMA, "comparison_owner_count": len(owners), "owners": owners,
            "rows_without_comparison": unreviewed,
            "scope": "actual receipt-held allocations only; private diagnostic, not a quality judgment"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path, help="job output directory with translated.contract.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    d = args.output_dir
    contract = json.loads((d / "translated.contract.json").read_text())
    checkpoint = json.loads((d / "translation-review.checkpoint.json").read_text())
    meta_path = d / "subtitles.metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else None
    result = reconstruct(contract, checkpoint, metadata)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({"owners": result["comparison_owner_count"], "rows_without_comparison": len(result["rows_without_comparison"])}))


if __name__ == "__main__":
    main()
