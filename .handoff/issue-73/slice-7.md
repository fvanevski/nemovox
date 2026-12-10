# Issue #73 — Slice 7 synthetic mechanism evaluation

## S0 authority and scope

Read AGENTS.md and live #64/#73; docs/ISSUE_73_SYNTHETIC_MECHANISM_PROTOCOL.md
(including its final executable frozen allocation), corpus.json and
answer_keys.json under tests/fixtures/narrative_ambiguity, new runner,
shared Caller/Replay delta and tests. Antigravity CLI Build-equivalent:
host Verify, exact frozen input admission, owned Qwen4 native execution,
offline projection, evidence publication. Central owns authored corpus,
keys, design, code and final intrinsic semantic adjudication. Do not
re-author fixtures, modify keys, add cases, redesign prompts or scoring.
No natural media/reference access, ASR/MT, separate assessor, legacy
Qwen3.8, generic text proxy, production resource migration, dependency
install, model download, config/runtime change, unrelated workload
displacement, PR/merge/deploy/activation/closure. Prior natural generation
92/96 and reference assessor15/15 stopped. New separate synthetic max186
under fixed conditional schedule, not an extension of old campaigns.

## S1 isolated exact-head deterministic Verify

Bash, umask077, use actual producer exits and private logs. Set HEAD_SHA,
EXPECTED_TREE, INSTRUCTION_BLOB, PROTOCOL_BLOB, CORPUS_BLOB, KEYS_BLOB
from kickoff. Owner checkout read-only except fetch/worktree bookkeeping.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=e68c721fd7088fc87f89a7dfd9bef67fcd6c8ea8
    PRIOR_TESTED=8026b152fbe8ee6260d6b47898e8067ef26e801f
    RUN=$(mktemp -d /workspace/nemovox-73-s7.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    mkdir "$RUN/host-private" "$RUN/evidence-private" "$RUN/public" "$RUN/logs"
    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-7.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_SYNTHETIC_MECHANISM_PROTOCOL.md")" = "$PROTOCOL_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:tests/fixtures/narrative_ambiguity/corpus.json")" = "$CORPUS_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:tests/fixtures/narrative_ambiguity/answer_keys.json")" = "$KEYS_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    COMMON=(--source-root "$CAND" --expected-commit "$HEAD_SHA")
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_synthetic_narrative as a, scripts.qualify_narrative_situation as q, scripts.proportionate_narrative as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (a,q,p))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_synthetic_narrative as a, scripts.qualify_narrative_situation as q; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (a,q))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_synthetic_narrative.py tests/test_narrative_situation.py tests/test_proportionate_narrative.py tests/test_staged_narrative_review.py tests/test_assess_frozen_reference.py tests/test_reference_qc.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Expected seven paths from PRIOR: A corpus/answer_keys JSON, A synthetic
runner/test, M shared qualify_narrative_situation.py (optional cap only),
M synthetic protocol, A this handoff. No src/web/runtime config/workflow
changes. Prior continuation 104 focused/969 backend/88 Studio accepted;
fresh actual deterministic denominators, no count target. Reuse unaffected
frontend/disabled parity by exact changed-path exclusion. Repository
native local fallback because trusted dispatch not previously admitted.
Capture actual producer status before display, e.g.
if command > "$LOG" 2>&1; then rc=0; else rc=$?; fi
Preserve actual failures/logs. No live if required Verify fails. S6
narrow mechanical correction only, not semantic fixture/key changes.

## S2 offline suite admission

    ADMISSION="$RUN/evidence-private/synthetic-admission.json"
    "$PY" -m scripts.qualify_synthetic_narrative admit "${COMMON[@]}" --output "$ADMISSION"
    sha256sum "$ADMISSION" "$CAND/tests/fixtures/narrative_ambiguity/corpus.json" "$CAND/tests/fixtures/narrative_ambiguity/answer_keys.json"
    sha256sum "$RES"

Require admit exit0 and exact 24 case/8 pair/80+106 cap, expected
frozen fixture hashes from runner, source-only catalog payload, actual
byte-identical B and X pair wire checks, nonlocal geometry, 3 allocations
per owner including indivisible 2-member k08, explicit all-defective
none control. The authored source/English text is synthetic, no natural
media, no actual media SHA claim. No new generation during admission.
Check live resource config SHA equals
edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d,
and actual owned canonical Qwen4 NInfer resource. Runtime fingerprint
0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598
required by existing owned_client. No config editing, model/endpoint
override or alternate resource substitution if actual identity drifts.
Do not send keys/metadata to any model or create another judge.
Central authored corpus; if a genuine ambiguity/key flaw is observed
before execution, report exact case/evidence to Central and stop live;
do not silently repair key or cherry-pick. Only deterministic
structural validation locally; final linguistic/intrinsic audit Central.

## S3 once-only owned native Qwen4 experiment

Capture current owner checkout, actual owned service and unrelated
service state, available VRAM and any prior unresolved native intents.
Use existing q.owned_client -> managed_text_client with exact owned
translation_review Qwen4 binding; automatic qualified acquisition and
release under repository ownership rules. Do not manually start a new
NInfer instance or stop another service. Verify actual provider
identity, model/checkpoint, config/backend, owned session, context and
resource capacity from native receipt. Observe GPU pre/active/post at
3s cadence, preserve exact lifecycle receipts and restore task-owned
state only. No separate Qwen3.8 or model judge. Do not print private
runtime paths/config/secrets into harness.

    MODEL_RUN="$RUN/host-private/model-run"
    "$PY" -m scripts.qualify_synthetic_narrative run "${COMMON[@]}" --admission "$ADMISSION" --model-resources "$RES" --output "$MODEL_RUN" --confirm-live

Exactly one run invocation. Leave MODEL_RUN absent before command.
Actual native requests/terminal correlation and no implicit retries.
Phase 1 B/O/R/X: 96 logical, <=80 physical via byte-identical B/X
pair reuse; exact selected alternatives or explicit none, not imputed
fallbacks. Gate by actual frozen deterministic scoring: O or R repairs
>=3 failed matched pairs, positive net pair and case repairs, no
new critical or observed control regression. Report incomplete
coverage separately; do not treat missing as success. No signal:
stop catalog phase, valid negative or inconclusive result. Signal:
same run automatically executes N1 all24, N2 10 fixed cases (3
progressive groups each), N3 six fixed revision-relevant variants,
N1_full six fixed cross-unit diagnostics. Phase2 <=106 physical
(N1 48/N2 40/N3 12/full 6), total <=186. Same Qwen4 native fixture
and matched selector prompt across arms. Temperature0, xhigh,
thinking1024 selector/2048 catalog; max8192/16384. Stop new physical
requests when observed native wall >=3600s or uncached+output >=2M
tokens; allow terminal request overshoot, record actual overshoot,
do not cancel or change limits. Exact terminal reuse allowed after
cost stop. Native unknown outcome or authority/transport failure:
stop further live calls, preserve all completed raw receipts, actual
pending/unknown state and any partial result; never repeat an unknown
or terminal attempt. Capacity precheck is not a physical request.
No tuning prompts/keys/threshold, alternative model, retry or
additional cases after outcomes. Run exit0 means terminal diagnostic
schedule and seal, not positive mechanism quality; cost stop or
semantic rejections can yield partial evidence. Unexpected abort
before seal: preserve original exact terminal stage artifacts and
actual attempt denominator, report missing seal/projection, no
rerun for packaging. Continue unaffected offline evidence.

## S4 exact offline replay and evidence projection

No live model required. Reuse same source and admission, actual
producer SHA, no reference extraction. Restore owned service state
according to repo lifecycle, record actual state/VRAM/no pending
or explicit unknown.

    PRODUCER_SHA="$HEAD_SHA"
    "$PY" -m scripts.qualify_synthetic_narrative project "${COMMON[@]}" --admission "$ADMISSION" --run-root "$MODEL_RUN" --producer-commit "$PRODUCER_SHA" --output "$RUN/evidence-private/synthetic-projection.json"

Require project exit0 where sealed run exists; exact stage intents,
response/native hashes, terminal journal, complete inventory,
conditional schedule, exact byte reuse, selected allocations/grades,
actual cost and seal. Zero new inference. Preserve actual producer
and exporter identity independently if post-live mechanical exporter
fix, not inferred latest. Projection includes exact synthetic request
preimages, all actual generated narrative text/intervals/support,
progressive groups, actual selector contexts, decoded choices and
vetoes, ledger and costs; these are REQUIRED for Central independent
intrinsic fact-retention and causality audit. Do not replace prose
with hashes/counts alone or perform another model assessment. No
original natural media, natural text or external user data in payload.
Screen actual generated text for unexpected sensitive data; if any,
retain unmodified privately and return bounded omission reason and
commitment. Report B and each arm by language and case, availability,
pair repairs/regressions, critical/control errors, explicit none and
atomic handling, actual N2/N3/full treatment exposure, costs. Include
unchanged-context reuse; never count as reconciliation benefit.
N1/N2 comparison only shared predeclared 10 cases, N3 only6 actual
intended revision targets, full only6; exact actual context differences
not just arm names. Preserve failed original 3x natural wall screen.
No production promotion or held-out claim. Central will assess
prose against source propositions, not local agent self-grade.

## S5 evidence matrix and publication

E1 deterministic Verify -> private verify-receipts.json plus public
checks.json -> actual exits/counts, source/tree, initial defects and
narrow diff, unaffected gate reuse; raw logs host-only.
E2 frozen admission -> synthetic-admission.json -> actual hashes,
24/8 geometry, exact pair wire checks, separate keys, source-only
ledger and independent fixed rubric, no private natural references.
E3 information controls -> synthetic-projection.json -> all B/O/R/X
outcomes, actual exact wire and physical/reuse ledger, pair/individual
and control scores, gate decision, missingness; actual cost and
native receipt commitments. No favorable resampling.
E4 conditional catalogs and discrimination -> same projection ->
N1/N2/N3/full actual full generated prose, exact intervals, supporting
source, nominations/replacements, admitted choice and treatment inputs;
if gate not met explicit NOT_TRIGGERED, not missing execution failure.
If cost/authority stop, exact partial/missing reasons. Central
intrinsic audit needs actual synthetic prose and original request
preimages. Keep underlying raw provider replies/logs host-private
unless additional screened synthetic-only response excerpts are
actually needed to explain a rejected output. Do not supply raw
thoughts, host paths/config or natural text.
E5 deterministic quality and replay -> same projection plus
replay-receipt.json -> actual project exit and seal/producer/exporter
hash, 0 new calls, exact grading and matched denominators. Report
positive/negative/mixed not an all-pass assertion; if unsealed preserve
available terminal-stage receipts and precise missing criteria.
E6 resource and preservation -> private runtime-lifecycle.json
and public preservation.json -> actual owned resource fingerprint,
asset/config receipt commitments, capacity, initial/active/final
GPU/owned service/pending attempt, owner checkout unchanged,
prior evidence and natural media untouched. Zero new natural
generation or assessor requests; actual new synthetic native count.
E7 integrity/privacy/friction -> manifests and friction.yaml ->
screen complete contents, actual publication parent/tree/path
readback, archive checks and exact missing reasons.

Public evidence root .handoff/issue-73/evidence/slice-7:
summary.json, checks.json, preservation.json, friction.yaml, manifest.json.
Private screened archive RUN/nemovox-73-slice7-evidence.tar.gz (0600):
verify-receipts.json, synthetic-admission.json, synthetic-projection.json,
replay-receipt.json, runtime-lifecycle.json, manifest.json (or actual
available members and explicit missing criteria). Include full synthetic
projection, not only summary; generated prose and actual synthetic
requests are needed and may be screened and shared; no private natural
source/subtitles, credentials, raw host config/log/argv, raw reasoning.
Runtime fingerprint/receipt identity digests and public-safe counts;
raw native response/receipt preimages retained host-private. Manifest
each payload name/criterion/bytes/SHA256/producer+exporter/privacy and
limitations, no manifest self-hash. Unique regular relative archive
members, no traversal/symlink/duplicate. Verify every member hash,
size, archive bytes/SHA and manifest SHA. Public manifest binds private
archive commitments and four other public files. Publish one
evidence-only nonforce child of exact effective issue/73 head, verify
remote precondition and independent parent/tree/five-path/blob readback.
No blind retry. If publication blocked, explicit typed blocker and
screened private fallback. Operator attaches screened archive.

## S6 bounded mechanical remediation and terminal handback

MECHANICAL_REMEDIATION=allowed, SEMANTIC_REMEDIATION=forbidden.
Only demonstrated nonsemantic import/CLI/serialization/test false-positive
or artifact/projection defects in new runner/tests or optional cap
plumbing in shared runner. No changed prompt, keys/corpus, model,
scoring, stage allocation, control, caps, native authority, cost or
acceptance policy. Preserve original failure, actual source diff and
reverify affected tests; one exact-parent nonforce source child if
needed, authenticate readback, update effective SHA before live.
After live only offline exporter fix with unchanged actual request
semantics and preserved producer identity. Never repeat inference.
Allow routine safe command/path recovery without handback, preserve
friction; real semantic/provider/authority defects return Central
and continue unaffected offline work. No production or unrelated
changes, no PR.

Return SLICE7=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Complete means admitted terminal evidence sufficient for research
adjudication, not a favorable hypothesis. E1–E7 actual dispositions
and producer exits; source/tree/effective producer/exporter, corpus/key/
protocol/fixture commitments, actual phase gate, intended/available/
matched pair and case scores, critical/control errors, actual context
exposure, cost/reuse/physical counts, runtime/lifecycle/limitations.
Separate historical92/96 generation and15/15 assessment, zero new
natural generation/assessor; new synthetic cap186. If phase2 not
triggered, state reason; if cost/unknown/authority stop, explicit
missing evidence. EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT/
COMMIT/TREE/PARENT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS,
EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS and reasons,
EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/SHA256,
EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256.
Stop at Central adjudication. No subsequent inference, PR, activation,
merge, deployment or closure.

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
