"""Offline qualification design checks; no native resource."""
from pathlib import Path
import json

from scripts.qualify_issue97_slice4 import novel_pair, HELDOUT
from nvidia_transcribe.review_execution import (comparison_ownership, explicit_findings_schema,
    COMPARATIVE_ENTAILMENT_GUIDANCE)


def test_novel_controls_keep_actual_alternatives():
    path=Path(__file__).resolve().parents[1]/".handoff/issue-97/slice-4-synthetic.json"
    suite=json.loads(path.read_text())
    assert tuple(s["id"] for s in suite["packs"])==HELDOUT
    for spec in suite["packs"]:
        pair=novel_pair(spec)
        views=[]
        for arm in ("control","candidate"):
            wire=pair[arm]
            # Preserve the original #97 comparison, not a confounded D2 arm.
            assert COMPARATIVE_ENTAILMENT_GUIDANCE not in wire["messages"][0]["content"]
            schema=wire["response_format"]["schema"]
            views.append(comparison_ownership(json.loads(wire["messages"][-1]["content"]),schema))
            assert explicit_findings_schema(schema)==(arm=="candidate")
        assert views[0]==views[1]
        assert len(views[0][2])==4
        if spec["language"]=="ja":
            assert ["NJ1a","NJ1b"] in views[0][2].values()
