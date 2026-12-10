# Issue #73 — Slice 2 corrective continuation (not a new research campaign)

## Authority, exact scope and accepted evidence

Execute under the existing `.handoff/issue-73/slice-2.md` and
`docs/ISSUE_73_NARRATIVE_CONTEXT.md` contract, with the following explicit
continuation overrides. Read both in full; this document supersedes their
source identity, T1 and T2/T3 repeat requirements, natural cohort and evidence
publication destination. Do not execute superseded setup or repeat completed
work. This is one host-bound continuation, not a new issue or PR.

Central authenticated the private handback archive (6140 bytes, SHA256
3020eaa946b6e5e261b653190b5529c38895f12faf4507035635c819ae1f6e38;
manifest SHA256 29593463d71f9a55fa01a88afeb1320137809e57c6ae8e1f918bbd085d6a8008)
and remote evidence commit ceb2c00a6d51a2f7eb429102b319da069780d41e,
tree dde2cde431b2e3f7015773e92446db68760d15b5, parent
1eb6d63c4fb7e2fdb7a99c3e592179c1ef83eae1. This is accepted evidence
of failed E1, completed E2, accepted FR-only prospective freeze, zero T4
physical attempts, blocked E5, and preservation. Evidence is scoped, not
a production acceptance or quality determination. Source test fixture
failed because detailed native source-first target rows intentionally
exclude machine_translation. Central fixes the controlled fixture from
external fixed outputs and strengthens completion, selection, actual replay,
and resume assertions. No application or experiment source changes.
Do not weaken any source-first, validation or selection invariant.

Retain E1 frontend PASS and five disabled parity byte-comparisons, E2
corpus checks, T3 input admissions/plan freeze, E5 existing test evidence,
and E6/E7 historical preservation/integrity. Do not re-run frontend,
cross-worktree parity, roster source extraction, corpus inventory, rejected
JA/ZH admission, prior media/model generation, or the original failed head.
Requalify backend E1 on the exact corrected head. Reuse requires actual
changed-path comparison proving only the test and this handoff changed
since evidence commit. No new workflow dispatch; connector target gate
previously refused. Local Verify remains local; unchanged workflow,
Python 3.13 host and prior Node 26 vs workflow Node 22 distinction retained.
Shipping would still require exact-head CI and independent review.

E2 accepted: 6 development source tracks checked, 5 compatible script,
1 suspect_wrong_script (ja_dev_01: 21545 Latin, zero kana/han), 14 sealed,
9 protected C10 holdouts untouched. This is a suspect script diagnostic,
not spoken-language/fidelity proof. No further extraction or corrective
corpus campaign in this continuation.
E4 accepted freeze: 15 retained v6 checkpoints inspected; 2 eligible FR
pairs same recording; selected lower SHA; JA/ZH zero because matching
translated.contract.json absent. Historical labels cannot grade these
alternatives. No reconstruction, new inputs, substitutions or re-inventory.
Both FR plans use identical 7 owners, one batch each. Ordinary complete
and explicitly bounded 1024-byte contexts; these are not independent
recordings or a representative multilingual quality cohort.
E5: 0 primary professional references, 0 independent human comparative
labels. No real destination reference opening, new provenance hunt, judge
or new grades in this continuation. Record E5 real assessment deferred
for the established blockers even if both seals are generated.
No E arm.

Antigravity CLI build-equivalent, SEMANTIC_REMEDIATION=forbidden,
MECHANICAL_REMEDIATION=forbidden for source/test, SOURCE_REMOTE_UPDATE=forbidden;
EVIDENCE_REMOTE_UPDATE=one sanitized evidence-only commit. Ordinary safe
shell, path, host runtime preconditions and exact retained input recovery
allowed. No new PR, merge, deploy, closure, activation, source/test edits,
dependency upgrades, journal deletion, external service eviction, ASR/MT
or new proposal generation. Stop only affected work on source defects;
continue independent admissible evidence recovery; on ambiguous transport,
ownership or lifecycle failure stop all live work. No replay or resampling.
Existing scratch roots read-only. Preserve every original.

## R1 — Exact identity and focused + full backend Verify

Launch owner /workspace/nvidia-transcribe. Use Bash. Set HEAD_SHA,
EXPECTED_TREE and INSTRUCTION_BLOB from exact kickoff literals. Verify
origin names fvanevski/nemovox and preserve owner status. Use a fresh
detached candidate (no owner checkout switching):

    umask 077
    OWNER=/workspace/nvidia-transcribe
    PRIOR=ceb2c00a6d51a2f7eb429102b319da069780d41e
    TESTED=1eb6d63c4fb7e2fdb7a99c3e592179c1ef83eae1
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    OLD=/workspace/nemovox-73-s2.KlQhDmIu
    RUN=$(mktemp -d /workspace/nemovox-73-s2-cont.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-2-continuation.md")" = "$INSTRUCTION_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" diff --name-status "$TESTED" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    git status --porcelain
    git diff --check "$MAIN" HEAD
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    "$PY" -c 'import nvidia_transcribe, scripts.qualify_narrative_context as r; from pathlib import Path; print(nvidia_transcribe.__file__,r.__file__); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd()/"src"); assert Path(r.__file__).resolve().is_relative_to(Path.cwd()/"scripts")'
    "$PY" -m py_compile tests/test_narrative_context.py
    "$PY" -m pytest -q tests/test_narrative_context.py::test_canonical_native_catalog_integration_and_resume
    "$PY" -m pytest -m "not gpu" -ra

Each step is checked individually, capture producer exit status and complete
private logs, no pipe masking. Full suite includes focused modules and Studio;
no repeat of separate all-four-module focused invocation. Preserve prior
failed log if available by original digest and screened decisive excerpt;
do not run the old failing test again. Exact diff from PRIOR must be only
tests/test_narrative_context.py (modified) and this file (added); diff
from TESTED also has five prior evidence files. Compare actual Git blob
identities of production src, scripts, web and unchanged workflow by
changed-path exclusion; evidence reuse is conditional on this. If unexpected
source differences, stop STALE. Reuse prior frontend and disabled parity
as criterion-level evidence, not a fresh run on this head. If old parity
files are still present, verify their existing sha256sum commitments, no
execution. Original private archive and plan commitments must be preserved.
Capture full current backend suite, host versions, import/compile/whitespace
exits. Any nonzero required check blocks live work. No automatic code repair.

## R2 — Admit the already frozen inputs without a new freeze

Use the retained pre-live manifest and exact paths in OLD, and slice1
private inventory only for exact recovery of the selected pair. Do not
discover new inputs. Plan basenames plan-fr-full.json and
plan-fr-bounded-1024.json from prior handback; locate in OLD using existing
manifest or bounded literal filename lookup, not arbitrary broad scans.
No guessing paths: if moved, recover only identical bytes from already
admitted roots/locators; no new extraction or synthetic reconstruction.
Set CONTRACT, CKPT, PLAN_FULL, PLAN_BOUNDED to exact original regular
file paths. Verify raw SHA256 and canonical plan digests independently
before live. Neither old plan may be modified or regenerated.

    CSHA=ba7c73fbe5657d4bd8d93a7ef4def2b850166f02f394fd67f95b5221dceb1865
    KSHA=20ca2c611f1826ba4eeddd8faa7c846df13d225dd79efde66cd61d53b9c03654
    FULL_RAW=c4117a054239336bff2a0d9d0438edb4871b65345f674a019a18355e91733b6f
    BOUNDED_RAW=7c0298344ae7c3c2f022a31e685c55d0769fa9fc6f380caff91226b25f563a50
    FULL_SHA=ab0d81b246acf6cecc6afbe66a51404135ee14150e377f920d309e056a59200a
    BOUNDED_SHA=6f9f74ce098c41d28cf8ff97f837af664a733bd888e334b38edb734536b16bce
    test "$(sha256sum "$CONTRACT" | cut -d' ' -f1)" = "$CSHA"
    test "$(sha256sum "$CKPT" | cut -d' ' -f1)" = "$KSHA"
    test "$(sha256sum "$PLAN_FULL" | cut -d' ' -f1)" = "$FULL_RAW"
    test "$(sha256sum "$PLAN_BOUNDED" | cut -d' ' -f1)" = "$BOUNDED_RAW"
    "$PY" - "$PLAN_FULL" "$PLAN_BOUNDED" "$FULL_SHA" "$BOUNDED_SHA" <<'PYCODE'
    import json, sys
    from pathlib import Path
    from nvidia_transcribe.recording_context import digest
    a,b=(json.loads(Path(p).read_text()) for p in sys.argv[1:3])
    assert digest(a)==sys.argv[3] and digest(b)==sys.argv[4]
    assert a["view"]["media_sha256"]==b["view"]["media_sha256"]=="954cbeb0f59d0cad438e43f41c5faed8764b51a4b377b99db7b04c47a1f6cfdf"
    assert a["view"]["source_language"]==b["view"]["source_language"]=="fr"
    assert len(a["batches"])==len(b["batches"])==1
    x,y=a["batches"][0],b["batches"][0]
    assert x["coverage"]=="complete" and y["coverage"]=="bounded"
    assert b["context_max_bytes"]==1024 and a["context_max_bytes"] is None
    assert x["cases"]==y["cases"] and len(x["cases"])==7
    assert x["schema"]==y["schema"] and x["request_sha256"]==y["request_sha256"]
    assert a["requested_arms"]==b["requested_arms"]==["A","B","C","D"]
    assert a["quality_authority"]==b["quality_authority"]=="none_diagnostic_only"
    print("FR_FROZEN_PAIR=PASS; owners=7; strata=2; batches=1 each")
    PYCODE

Run the heredoc without leading indentation in Bash. Verify actual input
paths privately; never print plan content. Current runner additionally
checks exact retained plan reconstruction against contract/checkpoint
before acquisition; that offline verification within run is not a new
freeze. Do not call prepare. Keep old plan commitments and original
admission table in reference, not duplicate private transfer. If a frozen
artifact is unavailable, report missing exact digest; no substitute.

## R3 — Execute previously blocked live campaign

Require R1 PASS and T4 original resource/lifecycle gates. Fresh actual
runtime fingerprint/installation, config digest, ownership/lock, available
VRAM and disk admission, before/during/after measurements. Compare
RES digest with retained edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d;
material config/runtime drift blocks affected live identity, do not modify
operator config. Use existing T4 receipt and preservation rules.
No unverified transport retry or journal removal. No external eviction.

    "$PY" -m scripts.qualify_narrative_context synthetic --source-root "$CAND" --expected-commit "$HEAD_SHA" --model-resources "$RES" --output-dir "$RUN/synthetic" --confirm-live

Adjudicate engineering gate from actual output and original T4 rules:
complete A/B controlled-proposal canonical integration, source and owner
invariants, native comparator actually exercised, B catalog generated
exactly once with valid admitted arcs and owner projection, exact receipt
and owned release. The synthetic fixture is not independent semantic
quality evidence. Report valid empty catalog or missing meaningful
projection as unavailable/partial positive witness, not as qualified
integration. Stop live on engineering gate failure; no new attempts.
If synthetic passes and R2 pair admitted, execute the two frozen plans
in predeclared order (full then bounded) once each:

    "$PY" -m scripts.qualify_narrative_context run --source-root "$CAND" --expected-commit "$HEAD_SHA" --contract "$CONTRACT" --contract-sha256 "$CSHA" --checkpoint "$CKPT" --checkpoint-sha256 "$KSHA" --plan "$PLAN_FULL" --plan-sha256 "$FULL_SHA" --model-resources "$RES" --output-dir "$RUN/fr-full" --confirm-live
    "$PY" -m scripts.qualify_narrative_context run --source-root "$CAND" --expected-commit "$HEAD_SHA" --contract "$CONTRACT" --contract-sha256 "$CSHA" --checkpoint "$CKPT" --checkpoint-sha256 "$KSHA" --plan "$PLAN_BOUNDED" --plan-sha256 "$BOUNDED_SHA" --model-resources "$RES" --output-dir "$RUN/fr-bounded-1024" --confirm-live

Two catalogs and at most eight natural physical comparator requests,
four arms per one-batch stratum. C/D BLOCKED if original control admission
fails; do not substitute. Strict same alternatives/owners/schema, native
cap8192/budget1024/xhigh, no retries, same predeclared cost screen.
Original synthetic canonical recovery policy unchanged; no manual extra
attempts. Preserve exact actual terminal/incomplete states, native receipts
and log start/done hashes, actual counts and cost per arm, per stratum,
owner flips and arc admission, seals if generated. No scored quality claims
from choices or flips. Reuse original handoff E3/E4/E6 rules for detailed
receipt completeness. If first stratum fails with unresolved transport or
ownership, block second. If known terminal diagnostic output invalid but
integrity/resource gates pass, report and continue independent stratum as
allowed by original protocol; no replay. No extra natural/holdout runs.
No actual reference extraction or new grades; record real E5 BLOCKED
because independent references/labels absent, regardless of seal creation.

## R4 — Consolidated handback, not another inventory packet

E1: focused correction, full non-GPU/Studio result, compile/import/diff,
source identity, actual original exit/log and retained frontend/parity
criterion proof. E2: accepted prior corpus receipt reference (no new
extraction). E3: native synthetic request/schema/receipt/selection/ownership,
catalog source-only and owner projection, actual lifecycle/release.
E4: exact prior FR plan/input commitments and verified pre-live binding,
actual matched A-D denominators and outcomes, C/D eligibility, flip/cost
and evidence gaps (JA/ZH 0), frozen decision and selected-allocation seals.
E5: current backend QC tests and retained real reference/label blockers,
zero reference content access and grading. E6: fresh preservation and
resource lifecycle (before/after owner status/config and actual GPU);
E7: archive/manifest, prior evidence identity and friction. Each required
criterion explicitly PASS/FAIL/BLOCKED/NOT_RUN/PARTIAL or REUSED with prior
criterion identity. Separate engineering/mechanism/independent quality/
promotion. No blanket PASS. No new campaign.

Use original T5 privacy, evidence screening, archive manifest and exact
evidence-only commit rules; change destination to
.handoff/issue-73/evidence/slice-2-continuation/
{summary.json,checks.json,preservation.json,friction.yaml,manifest.json}.
Keep prior .handoff/issue-73/evidence/slice-2/ unchanged. Stage exactly five
new files, git diff --cached --check and --name-status, compare remote
HEAD_SHA just before nonforce push HEAD:refs/heads/issue/73, verify exact
remote parent/tree/file contents. STALE on movement, no rebase. Prior
archive and raw originals remain host-only. New archive screened, private
regular relative nonduplicate members, SHA256/size manifest, chmod 0600
under 0700, record actual archive SHA/size and manifest SHA. Include
screened detailed original receipt projections and necessary evidence
for new criteria, not raw media, dialogue, prompt/reason/hidden thought,
tokens/encoded reversible content or credentials. Keep raw host-only
originals with private locators and hashes; do not publish private paths.
Return archive in conversation for operator attachment, no redundant
prior archive transfer. If upload/publication blocked preserve private
evidence and report exact blocker.

Terminal SLICE2_CONTINUATION=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Return E1-E7 dispositions, exact tested source SHA/tree/instruction blob,
prior evidence identity and retained criteria, GITHUB_EVIDENCE_ROOT,
GITHUB_EVIDENCE_COMMIT, GITHUB_EVIDENCE_TREE, GITHUB_EVIDENCE_PARENT,
TESTED_SOURCE_SHA, EVIDENCE_PACKET_REQUIRED=yes,
EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS,
EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK,
EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED=yes,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes, PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes, EVIDENCE_ARCHIVE_STATUS,
EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_ARCHIVE_SHA256,
EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256,
deviations and canonical friction. No PR/merge/activation/closure.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded command/invocation shape submitted by the agent/tool call, sanitized of secrets>
      effective_shape=<bounded post-hook/runtime command actually executed or rejected|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction code, decisive error, or guard annotation text>
      replacement_shape=<successful corrected requested/effective shape|none>
      recipe_reference=<GHDEV-10 recipe key used|none>
      resource_reference=<plugin/repository resource used to recover|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
