"""Regression for the actual qualification delivery and residual admission."""
from pathlib import Path
import pytest
from scripts import continue_issue104 as c

q=c.q

CASES={r["id"]:r for r in q.benchmark(Path(".handoff/issue-104/benchmark.json"))["cases"]}


@pytest.mark.parametrize("cid",[x for x in CASES if not x.startswith("B") and x!="D06"])
def test_full_cpu_review_to_dual_format(cid,tmp_path):
    for arm in ("control","treatment"):
        q.review_case(CASES[cid],arm,capture_directory=tmp_path/arm)
        for fmt in ("ass","srt"):
            assert len(list((tmp_path/arm).glob("*."+fmt)))==1


def test_residual_has_no_mt_or_replenishment(tmp_path):
    ledger=c.ResidualLedger(tmp_path,create=True)
    ledger.state["text_attempts"]=70
    ledger.save()
    with pytest.raises(q.Blocked,match="residual_inventory"):
        ledger.reserve(100,1,text=1)
    assert ledger.state["text_attempts"]==70


def test_residual_rejects_new_specialist_batch(tmp_path):
    ledger=c.ResidualLedger(tmp_path,create=True)
    with pytest.raises(q.Blocked,match="residual_inventory"):
        ledger.reserve(100,1,mt_rows=1)
    assert ledger.state["mt_rows"]==0


def test_missing_receipt_does_not_allow_unbound_render(tmp_path):
    co,_=q.cohort(CASES["B01"],"control")
    with pytest.raises(q.Blocked,match="unexpected_embedded_render_binding"):
        q.render_bound_case(tmp_path,co,co["rows"],{"embedded_source_review":{"route":"supplement"}})


def test_replay_refuses_altered_intent(tmp_path):
    case=CASES["B01"]
    capture=q.review_case(case,"control")
    wire=capture["wires"]["proposal"]
    path="b/text/B01-treatment/proposal"
    raw={path+".intent.json":q.json.dumps({"wire":wire,"native":q.wire_info(wire),
        "canonical_wire_sha256":"expected"}).encode(),
         path+".terminal.json":b"{}"}
    replay=c.ReplayLedger(tmp_path,raw)
    with pytest.raises(q.Blocked,match="replay_wire_drift"):
        replay.dispatch(None,wire,Path("proposal"),canonical_sha="different")
    assert replay.used==[]


# Real Git object tests for evidence publication identity, not mocked status.
def git_object_fixture(tmp_path, monkeypatch, variant="exact"):
    import subprocess
    root = tmp_path/"repo"
    root.mkdir()
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "commit.gpgsign", "false")
    producer = root/"scripts/qualify_issue104.py"
    producer.parent.mkdir()
    producer.write_text("print('original')\n")
    git("add", ".")
    git("commit", "-qm", "execution")
    base = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    monkeypatch.setattr(c, "PRIOR_COMMIT", base)
    monkeypatch.setattr(c, "PRIOR_TREE", tree)
    monkeypatch.setattr(c, "PRIOR_PRODUCER", q.sha_file(producer))
    folder = root/".handoff/issue-104/evidence/final"
    folder.mkdir(parents=True)
    blobs = {}
    for name in c.PRIOR_EVIDENCE_BLOBS:
        path = folder/name
        path.write_text(name+"\n")
        blobs[name] = git("hash-object", str(path))
    monkeypatch.setattr(c, "PRIOR_EVIDENCE_BLOBS", blobs)
    if variant == "source":
        producer.write_text("print('modified')\n")
    elif variant == "extra":
        (folder/"extra.json").write_text("{}")
    elif variant == "blob":
        (folder/"summary.json").write_text("changed")
    elif variant == "mode":
        git("add", ".")
        git("update-index", "--chmod=+x", ".handoff/issue-104/evidence/final/summary.json")
        (folder/"summary.json").chmod(0o755)
    elif variant == "parent":
        git("commit", "--allow-empty", "-qm", "intervening commit")
    git("add", ".")
    git("commit", "-qm", "evidence")
    monkeypatch.setattr(c, "PRIOR_EVIDENCE", git("rev-parse", "HEAD"))
    monkeypatch.setattr(c, "PRIOR_EVIDENCE_TREE", git("rev-parse", "HEAD^{tree}"))
    if variant == "dirty":
        (root/"unexpected.txt").write_text("dirty")
    elif variant == "descendant":
        git("commit", "--allow-empty", "-qm", "unexpected descendant")
    return root


def test_admits_clean_exact_evidence_only_child(tmp_path, monkeypatch):
    root = git_object_fixture(tmp_path, monkeypatch)
    assert c.admitted_prior_checkout(root) == {
        "commit": c.PRIOR_EVIDENCE, "tree": c.PRIOR_EVIDENCE_TREE}


@pytest.mark.parametrize("variant,reason", [
    ("source","prior_evidence_delta_inventory"),
    ("extra","prior_evidence_delta_inventory"),
    ("blob","prior_evidence_delta_identity"),
    ("mode","prior_evidence_delta_identity"),
    ("parent","prior_evidence_parent_identity"),
    ("dirty","external_candidate_not_clean_exact_head"),
    ("descendant","external_candidate_not_clean_exact_head"),
])
def test_rejects_non_equivalent_evidence_checkout(tmp_path, monkeypatch, variant, reason):
    root = git_object_fixture(tmp_path, monkeypatch, variant)
    with pytest.raises(q.Blocked, match=reason):
        c.admitted_prior_checkout(root)
