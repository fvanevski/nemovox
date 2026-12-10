# Issue #73 — Slice 3 response-contract correction and remaining qualification

## D0 — authority, exact identities and scope

Read AGENTS.md and docs/ISSUE_73_STAGED_NARRATIVE.md in full, including
the 2026-12-09 correction addendum. Read .handoff/issue-73/slice-3.md
and .handoff/issue-73/slice-3-continuation.md (historical commands and
frozen inputs). This controlling continuation supersedes C1 and C3
control execution, and all previous publication paths. Original C2
input commitments, R4/R5 natural/replay commands, evidence and privacy
rules remain in force. The task is the largest remaining bounded
research qualification campaign, not shipping or production activation.

Previous exact source d46e0829a0b185345c5d9b94b3822c8cab538378 tree
eeeaaaa7f2794780eb791817a7ee860910b983b0. Failed evidence-only commit
6b1db4644d6c619100f5dee048a16d99913083af tree
cd8529b965dea922492abf94d5155cc3189c80ee sole parent tested source.
Central authenticated its public changed-path inventory and private
archive (8166 bytes SHA256
a0dae5a35ecc72ed591ff12dfc84cabb8a957a961e1c349b4c8ffbf4ea91f163,
manifest SHA256 63ea417c9f0a06bebecd2ae98117350d5982611cbde1ef8622d0ad644c2d5133).
Old evidence and failed gate remain unchanged. Original oracle selected
original rather than intended c1; perturbed was rejected for its 632
character reason vs cap600; smoothing was not executed. Three terminal
physical requests consumed. No natural requests, no pending attempts.
Do not repeat the three executed controls, including the invalid one.

Antigravity CLI build-equivalent, launch /workspace/nvidia-transcribe.
Central owns substantive implementation and policy. Host agent owns
qualified bounded execution and technical remediation within D5 below.
No semantic changes, new candidate/selection policy, prompt tuning,
schema-bound weakening, quality/acceptance changes, new cases or
additional inference. No source/MT regeneration, media extraction,
reference/holdout access, new models/downloads, unrelated eviction,
service/config/dependency edits, PR, merge, deployment, activation or
closure. Preserve originals, owner checkout and all previous scratch.

## D1 — exact corrected-head Verify

Set HEAD_SHA, EXPECTED_TREE and INSTRUCTION_BLOB from kickoff.
Use Bash and quoted native commands. Capture producer exits before
display; preserve full logs privately. Fresh disposable owner-only root.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    FAILED_SOURCE=d46e0829a0b185345c5d9b94b3822c8cab538378
    PRIOR=6b1db4644d6c619100f5dee048a16d99913083af
    FROZEN=/workspace/nemovox-73-s3.TFNPFYON
    PREV=/workspace/nemovox-73-s3-cont.EE6k7m0r
    PRIOR_ARCHIVE="$PREV/nemovox-73-slice3-continuation-private-evidence.tar.gz"
    PRIOR_CONTROLS="$PREV/controls"
    RUN=$(mktemp -d /workspace/nemovox-73-s3-contract.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    mkdir "$RUN/evidence-private"
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-3-contract-continuation.md")" = "$INSTRUCTION_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    git status --porcelain
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as q, scripts.staged_narrative_evidence as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (s,q,e))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.staged_narrative_review as s, scripts.qualify_staged_narrative as q, scripts.staged_narrative_evidence as e; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (s,q,e))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_staged_narrative_review.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Inspect full delta: only modified scripts/staged_narrative_review.py,
scripts/qualify_staged_narrative.py, tests/test_staged_narrative_review.py,
docs/ISSUE_73_STAGED_NARRATIVE.md and added this instruction.
No changes to src/, web/, previous evaluation scripts, workflow or
dependencies. Fresh all required exact-head deterministic gates, local
fallback only. Reuse frontend/disabled parity with exclusion proof.
Do not repeat prior recovery or complete controls. Missing required
deterministic evidence blocks live. D5 may address only enumerated
technical defects; no gate waiver.

## D2 — immutable previous evidence and frozen admission

Authenticate the prior archive and all members; use previous C2
frozen input identities and command shapes exactly. FROZEN is the C2
PREV path (the first Slice 3 scratch), not this latest failed controls
scratch. Preserve both roots. Reuse prior-arc-recovery.json and
admission-projection.json exact commitments. Re-read actual retained
provenance manifest and exact source/checkpoint/provenance/plan files
and verify same hashes/canonical equivalence with actual current q.plan
as C2 prescribed. Frozen JA plan
10f1bfbd18a57819df8e40cd184c8a0b2946145a7c0c715d696a6e7a6a98f3b9,
ZH plan d73124eef536bad1fd42e1b5d5c3c7e83443e7d38bc3446dab49ff14c05936f4.
No prepare/recover reruns, new plan, candidate reselection or admission
search beyond exact retained locators. Preserve 12 owners per episode.
Offline verify the original three controls before any new inference:

    "$PY" - "$PRIOR_CONTROLS" "$PRIOR_ARCHIVE" "$RUN/evidence-private/prior-control-prefix.json" <<'PYCODE'
    import sys
    from scripts import qualify_staged_narrative as q, reference_qc as qc
    result=q.recover_control_prefix(sys.argv[1],sys.argv[2])
    qc.write_new(sys.argv[3],result)
    assert result["physical_requests"]==3
    assert result["perturbed_admitted"] is False
    print("PRIOR_CONTROL_PREFIX_AUTHENTICATED=PASS")
    PYCODE

Heredoc without leading indentation. Verify prior archive member
e4-controls-projection.json 13049 bytes SHA256
21b0fec56be325dd3ac1b6f34f1e2e5498352c269973d84e583cfc91c07d2a21.
The recovery binds exact original native wire, original request/
response and original receipt files, old terminal journal and no
pending intent; it does not admit historical invalid output. If actual
path differs, locate only exact original leaves within PREV, compare
archive/raw hashes, no replacement. If recovery encounters a projection
representation mismatch use D5 technical lane, not model replay.
Record E2/E3 reuse and all prior raw commitment validation. If old
prefix or an episode is unavailable, state exact gap. Do not substitute
evidence or rerun. A missing prior control preimage blocks the remaining
control command; preserve authenticated independent natural inputs
and escalate only if required integrity cannot be resolved.

## D3 — execute remaining native work once

Require D1 PASS, D2 identity and safe runtime/lifecycle. Current config
SHA256 edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d,
runtime fingerprint
0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598.
Use original R4 read-only Qwen4Snapshot.observe command. Refresh
current GPU capacity, actual native config, assets, session ownership,
pending attempt and no drift. No manual server launch/eviction.
Note native schema keyword support not established by unit tests:
wire sends maxLength/minLength and explicit same bounds in prompts.
Do not waive the application validator or remove native constraints
to obtain a passing result. If actual provider rejects schema before/
during attempt, preserve exact response and native journal; no retry
or pending deletion. Return integration blocker.

Only one new control call is authorized. The command itself
reconstructs the original prefix again read-only (no model calls).
Fresh absent output leaf:

    "$PY" -m scripts.qualify_staged_narrative continue-controls --source-root "$CAND" --expected-commit "$HEAD_SHA" --model-resources "$RES" --prior-controls "$PRIOR_CONTROLS" --prior-archive "$PRIOR_ARCHIVE" --output-dir "$RUN/controls" --confirm-live

Never run the old controls subcommand. Check actual intent inventory,
new request response/receipt, actual physical count and release.
Combined historical3 + new1 maximum4 controls. A valid negative
smoothing decision is not an engineering failure. A typed exit3 with
model-output-rejection.json is an actual failed received stage; no
seal or grade. It permits continuation to an independent already
frozen recording only when exact actual terminal, no unresolved
pending, source/ownership integrity and clean owned release verified.
If schema/provider transport or source/receipt/lifecycle integration
defect, stop affected live work. Do not retry an attempted control.

Run rec_04 then rec_11 once each, using exactly C2 frozen variables
restored from original admission, not regenerated. Natural plans and
actual current q.plan equivalence unchanged. Per recording:
    OUT="$RUN/$ALIAS"
    "$PY" -m scripts.qualify_staged_narrative run --source-root "$CAND" --expected-commit "$HEAD_SHA" --alias "$ALIAS" --contract "$CONTRACT" --contract-sha256 "$CSHA" --provenance "$PROV" --provenance-sha256 "$PSHA" --retained-checkpoint "$CKPT" --retained-checkpoint-sha256 "$KSHA" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --model-resources "$RES" --output-dir "$OUT" --confirm-live

Total cumulative <=96 physical calls including historical3.
Maximum new93: remaining smoothing1 + <=46 per natural recording.
No favorable-result resampling, manual retries, unbounded deliberation
or input substitution. No new physical calls when prior ones remain
ambiguous; preserve count even for partial failures. Native cap8192,
xhigh, generator/catalog2048 and selector/smoother1024 thinking,
unchanged A controls and cost screen. Both B/C use the corrected same
schema/prompt, exact frozen pools, only one-arc intervention.

For model-output-rejection exit3 verify actual stage, exact terminal
receipt matches actual original raw output, native journal clear and
owned release, preserve all earlier stage outputs and partial receipts.
Record FAIL for affected recording, not PASS, no final seal. Continue
other independent recording only if resource, source and integrity
gates safe. Unanticipated source/adapter/receipt failures are not
exit3. On any known terminal baseline model-output limit, preserve
actual baseline receipts and failure, no rewrite or retry; proceed to
independent recording only when no integration/ownership ambiguity.
Do not silently call a blocked arm equivalent or substitute baseline.
Do not stop independent offline work for a model quality negative.

For each complete natural recording execute exact offline projection:

    "$PY" -m scripts.staged_narrative_evidence project-run --source-root "$CAND" --expected-commit "$HEAD_SHA" --run-root "$OUT" --contract "$CONTRACT" --contract-sha256 "$CSHA" --plan-sha256 "$PLAN_SHA" --output "$RUN/$ALIAS-replay"

Preserve original full source/MT, pools, catalog, rank, veto, track,
native raw requests/responses, journal and actual sealed assessment
packages host-private. Include screened detailed owner/arc/candidate/
ranking/use/veto/provenance and native receipt data and cost. If
projection fails, retain original preimages and apply D5 only to
mechanical evidence producer defects; do not repeat inference.
Original R5 assessment requirements unchanged; no self-grades or
new assessor contact, no reference text. Missing independent labels
BLOCKED, not negative quality. Full rendered delivery not exercised.

## D4 — exact evidence matrix and publication

E1 fresh corrected-head deterministic source and actual logs/exits,
frontend/parity reused. E2 previous catalog recovery reused. E3
same frozen plans authenticated and exact offline equivalence. E4
historical three raw control reconstructions with distinct source SHA,
original negative oracle and failed perturbed response preserved,
new remaining smoother and actual outcome/receipt. E5 complete or
partial A-D, exact original stage receipts and offline reconstruction,
owner/candidate/arc/rank/veto and cost denominator; no false seal.
E6 blinded packages/commitments, independent assessor availability and
limitations. E7 actual runtime and lifecycle incl before/during/after
sampled VRAM, release, pending checks, no mutations; preserve owner
checkout and prior scratch/archives. E8 archive manifest, privacy,
integrity and canonical friction. Distinguish original engine defect,
new engineering qualification, model elicitation, actual natural
outputs, independent quality, cost and direction.

Public evidence root:
.handoff/issue-73/evidence/slice-3-contract-continuation/
five public files summary.json, checks.json, preservation.json,
friction.yaml, manifest.json. Do not overwrite old evidence.
Private portable archive nemovox-73-slice3-contract-continuation-private-evidence.tar.gz
under RUN 0700, file 0600. Include screened E1–E8 projections, prior
prefix identities/categorical results, actual new control receipt and
decision, each complete replay screened-projection.json, partial
terminal receipts and decisive safe failure excerpts, package hashes
and missing criteria. No raw dialogue, candidate text, source text,
model reasons/bases/thought, token arrays, media/library paths,
credentials or raw logs. Raw preimages and assessment packages stay
host-only. Exact manifest bytes/SHA256, safe regular relative members
only, no duplicate, symlink or traversal, archive outside payload,
hash/readback verification. Retain originals and prior archives,
reference commitments instead of retransfer. Preserve failed prior
and current attempts and original execution source. No full logs
published. Actual repo mutation only allowed D5 correction and one
new evidence-only commit. Require exact remote head before nonforce
push and exact readback parent/tree/manifest/files, no blind retry.

## D5 — bounded technical remediation (no substantive development)

To avoid serial handbacks, authorized routine shell/path/config-binding
correction, exact prior raw artifact recovery and narrowly mechanical
whitespace lane of original C1 remain available. Additionally, if an
actual **nonsemantic evidence or continuation adapter defect** is
demonstrated, local Build may correct only:
- scripts/qualify_staged_narrative.py: prior-control-prefix reading,
  exact receipt field/representation/path binding, CLI argument plumbing,
  terminal rejection/export bookkeeping that does not alter model
  invocation, native caps, prior or new selection, source/owner
  validation, journal/receipt requirements, or failure acceptance.
- scripts/staged_narrative_evidence.py: offline retained artifact or
  screened-projection field mapping/serialization only. Never change
  identity checks or discard mandatory evidence. A field-name correction
  must be verified against actual producer schema and original raw
  preimages. Never certify an invalid execution as valid.
- tests/test_staged_narrative_review.py: add focused regression tests
  for such mechanical defects, no weakening/deleting existing tests
  or assertions. Whitespace only in new Slice 3 scripts under original C1.

Do not change stage prompts/schema bounds/semantic validators, candidate
pools, selections, catalog, smoothing decisions, plan/cohort, native
client/runtime, source/MT, tests to hide failure, or any other
production/config files. If a new genuine stage contract/integration
defect requires substantive logic or policy change, return Central
with exact failed boundary and original receipts. No cap changes,
fallback backend, new dependency or forced journal clear. No replay
of already attempted model calls, even if exporter fixed.

For allowed correction, retain failure, inspect actual complete source
and consumers, prove exact narrow diff and invariants, add regression
and run fresh applicable focused and full deterministic gates, review
exact final diff against allowed scope (independent read-only review
of mechanical source delta if guard requires), commit nonforce to
existing branch only on exact expected parent; verify commit/tree/
changed paths/readback. No mutation of original raw evidence. If after
live execution, record actual execution SHA separately from corrected
offline exporter SHA, prove producer semantics and exact wire source
unchanged, re-export retained originals only. A corrected projection
does not requalify failed source/runtime behavior. Stop on ambiguous
mutation and re-read durable state. This is not authorization to
delegate architecture or semantic remediation. Preserve actual commands,
exits, original/modified identity and proof.

Return SLICE3_CONTRACT_CONTINUATION=COMPLETE_FOR_CENTRAL_ADJUDICATION|
PARTIAL|FAIL|BLOCKED|STALE. Original R6/C4 full delivery fields required,
including TESTED_SOURCE_SHA, EFFECTIVE_HEAD_SHA, STARTING_TREE_IDENTITY,
INSTRUCTION_PATH/BLOB, PROTOCOL_PATH/BLOB, control main, historical and
new control execution identities, GITHUB_EVIDENCE_ROOT/COMMIT/TREE/PARENT,
EVIDENCE_PACKET_REQUIRED, REQUIRED/INCLUDED/MISSING_ARTIFACTS, PRIVACY/
INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE,
PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED,
EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/SHA256, EVIDENCE_MANIFEST,
PRIVATE_MANIFEST_SHA256 and PUBLIC_MANIFEST_SHA256. Actual separate
engineering/mechanism/quality/cost/direction results and E1-E8
dispositions. Operator attaches new archive. Stop; no PR or closure.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded sanitized requested command>
      effective_shape=<bounded actual command|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction, decisive error or guard annotation>
      replacement_shape=<successful corrected command|none>
      recipe_reference=<GHDEV-10 recipe key|none>
      resource_reference=<plugin/repository resource|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
COMMANDS_MATCH_HANDOFF=<yes|no>

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
