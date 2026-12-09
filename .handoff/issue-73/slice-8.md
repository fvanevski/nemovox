# Issue #73 — Slice 8 context exposure and representation ablation

## S0 governing authority

Read AGENTS.md, live #64/#73, docs/ISSUE_73_CONTEXT_EXPOSURE_PROTOCOL.md,
both frozen extension files, new runner and tests. Read prior Slice 7
protocol for historical interpretation, not new inference authority.
Antigravity CLI Build-equivalent role. Central owns corpus, keys,
ablation, retrieval, scoring, runner, tests and final semantic review.
Host exact-source Verify, retained archive admission, owned Qwen4
execution once, offline projection and evidence publication. Do not
redesign. No natural media/reference, ASR/MT, candidate generation,
new N2/N3/smoothing, alternate assessor, legacy or proxy model,
production migration, runtime/config change, dependency install,
model download, unrelated service eviction, PR/merge/deploy/closure.

## S1 isolated exact-head deterministic Verify

Bash, private scratch and actual producer exits. Set HEAD_SHA,
EXPECTED_TREE, INSTRUCTION_BLOB, PROTOCOL_BLOB, CORPUS_BLOB, KEYS_BLOB
from kickoff. Owner checkout untouched except fetch/worktree
bookkeeping. No destructive worktree operations.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=df12b2bba4589a164bca9fd28bc5c240f17a7a0a
    PRIOR_TESTED=24e63362a0776aa40ea8269ab3b0a182cf7dd9b1
    OLD=/workspace/nemovox-73-s7.Pxm47qHx
    ARCHIVE="$OLD/nemovox-73-slice7-evidence.tar.gz"
    RUN=$(mktemp -d /workspace/nemovox-73-s8.XXXXXXXX)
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
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-8.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_CONTEXT_EXPOSURE_PROTOCOL.md")" = "$PROTOCOL_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:tests/fixtures/narrative_exposure/long_corpus.json")" = "$CORPUS_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:tests/fixtures/narrative_exposure/long_keys.json")" = "$KEYS_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    COMMON=(--source-root "$CAND" --expected-commit "$HEAD_SHA" --prior-archive "$ARCHIVE")
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_context_exposure as a, scripts.qualify_synthetic_narrative as m; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(v.__file__).resolve().is_relative_to(root/"scripts") for v in (a,m))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_context_exposure as a; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(a.__file__).resolve().is_relative_to(root/"scripts")'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_context_exposure.py tests/test_synthetic_narrative.py tests/test_narrative_situation.py tests/test_proportionate_narrative.py tests/test_staged_narrative_review.py tests/test_assess_frozen_reference.py tests/test_reference_qc.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Expected six additions from PRIOR: long corpus/keys, new runner/test,
protocol and this handoff. No shared producer or production change.
Prior Slice 7 Verify 115 focused/980 backend/88 Studio accepted;
fresh actual counts (no count target). Reuse unaffected frontend and
disabled-parity by exact exclusion. Repository-native local Verify
fallback (prior trusted dispatch not admitted); use trusted exact-head
receipt if already available and equivalent, don't repeat same gate.
Capture actual producer exit before display:
if command > "$LOG" 2>&1; then rc=0; else rc=$?; fi
Preserve actual failures, exact identity, full private logs. No live
if required Verify fails. S6 mechanical correction only.

## S2 authenticate retained and new frozen inputs

    ADMISSION="$RUN/evidence-private/exposure-admission.json"
    "$PY" -m scripts.qualify_context_exposure admit "${COMMON[@]}" --output "$ADMISSION"
    sha256sum "$ARCHIVE" "$ADMISSION" "$CAND/tests/fixtures/narrative_exposure/long_corpus.json" "$CAND/tests/fixtures/narrative_exposure/long_keys.json"
    sha256sum "$RES"

Retained archive exactly 286346 bytes, SHA256
1067d77a834afc93d07bd808b6deea47f6343388ce8d170ad5ce9a1d21174b8d,
manifest ab3b16bbd61cce92a73d2f86f03ad2efb62dc0345a4259a54b0128ada8287f86.
Read only original archive; exact accepted screened projection, original
producer, all member commitments and seals, 186 receipt/wire bindings,
24 old catalogs, original keys and six exact combined requests admitted.
No prior host native replay or catalog regeneration. If path changed,
locate actual byte-identical archive among retained S7 outputs, never
reconstruct or modify prior evidence. If missing, report blocker; no
new historical inference. Require admit exit0; short24, long12 (four
pairs/four controls), 51 occurrences, exact paired local wire and
counterbalanced accepted positions, separate neutral/strict keys, max242.
No key or case labels sent to model. If actual semantic fixture flaw
observed before live, report exact evidence; no silent repair.
Resource config SHA256
edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d;
runtime fingerprint
0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598.
Require canonical owned NInfer Qwen4 resource; do not substitute.

## S3 one live execution

Capture actual host initial resource/service/owner checkout state,
available GPU and pending native ownership. Existing q.owned_client
uses managed_text_client, owned translation_review NInfer binding
and native journal. Automatic acquisition/release; no manual parallel
instance, config mutation or stopping unrelated service. Verify
actual installed assets/runtime identity, capacity and native terminal
receipts; GPU pre/active/post sampled at 3s cadence, service preservation.

    MODEL_RUN="$RUN/host-private/model-run"
    "$PY" -m scripts.qualify_context_exposure run "${COMMON[@]}" --admission "$ADMISSION" --model-resources "$RES" --output "$MODEL_RUN" --confirm-live

Exactly one invocation; MODEL_RUN absent before execution.
Short F/P/A/C/T all24, prior B/O/R/X/N1 reused. Six C exact old
requests reused; no new old N1. T one lookup and selection when
needed, existing IDs only, no answer or extra prose. Short <=138.
Long B/R and one N1 catalog per 12 plus F/P/A/C/T, <=104 physical
after mandatory four B pair reuses. Total <=242; exact other terminal
reuse allowed with actual full request and byte identity, no
cross-variant conversation. Temperature0 xhigh, lookup/selection
thinking1024 max8192, catalog2048 max16384. Raw F full source
independent of catalog; no generated narrative and no truncation.
P exact C prose with no additional anchors; A exact C anchor list
without prose; C unchanged full_context; T actual bounded ID
lookup, selected units and anchors. No schema/prompt/key/threshold
changes. Stop new physical admission on native wall >=3600 or
uncached+output >=2M; record one-request terminal overshoot. Retain
exact reuse after cost stop. Unknown native outcome, authority or
ownership failure stops further live work. No retries or completion
increases. Known terminal semantic failures/missing coverage reported;
continue independent admissible cases. Preserve actual native
receipts, all raw intents/responses/journals, pending or unknown state
and private model logs. No new natural generation or reference
assessor. Run exit0 means sealed terminal schedule, not positive
mechanism evidence. Unsealed run: preserve original partial receipts,
report exact missing projection and never rerun for export.

## S4 offline replay and assessment evidence

Restore task-owned service state; no live model needed for replay.
Same COMMON, ADMISSION and exact actual producer SHA.

    PRODUCER_SHA="$HEAD_SHA"
    "$PY" -m scripts.qualify_context_exposure project "${COMMON[@]}" --admission "$ADMISSION" --run-root "$MODEL_RUN" --producer-commit "$PRODUCER_SHA" --output "$RUN/evidence-private/exposure-projection.json"

Require project exit0 where seal exists: exact old archive admission,
new request/native/response and journal identities, logical/physical
and historical/new reuse, costs, actual decoded decisions, generated
long catalog prose, contexts, lookup selected IDs and exact replay
seal. Zero new calls. Retain actual producer separately from any
later mechanical exporter. Projection includes exact synthetic request
preimages and descriptions, REQUIRED for Central intrinsic audit.
Report 36-case per-arm strict and neutral usability, abstained,
unavailable, wrong specific/material and critical; control results,
pair/decision repairs/regressions, usable harm, actual context chars,
source anchor geometry and declared decisive remote anchor recall
(not semantic entailment). Show actual cost per stage, marginal vs
standalone dependency-inclusive cost including lookup and generation,
matched F/P/A/C/T, R, B and old N1 comparisons, screen dispositions
and caveats. Report complete and partial separately. Preserve prior
natural wall screen FAIL. No same-model grading, no new separate
assessor; Central inspects actual synthetic prose and decisions.

## S5 evidence matrix and publication

E1 exact-source Verify -> verify-receipts.json + public checks.json:
actual exit/denominators, import/compile/focused/backend/Studio, source
tree and unaffected gate reuse, original failures and mechanical diff
if any; raw logs host-only.
E2 frozen admission -> exposure-admission.json: prior archive/member
and seal commitments, source/old case/key bindings, six exact historical
C wires, new fixture and actual pair-local equality, cap, no leakage.
E3 representation ablation -> exposure-projection.json: all case-level
outcomes, actual F/P/A/C/T inputs, new long B/R, old comparisons,
explicit missingness, actual exposure and grade denominators.
E4 targeted exposure and cost -> same projection: actual selected IDs,
applicable and other unit intervals/prose/source anchors, full
catalog/lookup/selection receipts, exact input/reuse links, comparative
costs and controls. No claim of relevance oracle or production saving.
E5 scoring/replay -> same projection + replay-receipt.json: actual
deterministic keys, strict/neutral/abstain, paired/usable harms, all
screens, actual producer/exporter, replay exit/seal and zero inference.
E6 preservation -> runtime-lifecycle.json + public preservation.json:
actual owned asset/model/runtime identity, context, GPU pre/active/post,
owned lifecycle and pending, unrelated services, prior archive and
owner checkout unchanged, no production changes. Historical natural
92/96, assessor15/15, S7 synthetic186/186 stopped; new synthetic actual
<=242, zero natural/assessor. Actual wall/work and stop/overshoot.
E7 delivery -> manifests/friction: actual file hashes/sizes, privacy
screen, independent remote parent/tree/path readback and missing reasons.

Public root .handoff/issue-73/evidence/slice-8:
summary.json, checks.json, preservation.json, friction.yaml, manifest.json.
Screened private archive RUN/nemovox-73-slice8-evidence.tar.gz (0600):
verify-receipts.json, exposure-admission.json, exposure-projection.json,
replay-receipt.json, runtime-lifecycle.json, manifest.json (actual
available members and precise missing reasons if blocked). Full
synthetic prose, contexts, request preimages and decoded decisions
may be shared only after privacy screening; no raw thoughts,
credentials, actual private paths/config, natural dialogue or media.
Raw native response/log preimages remain host-private. If unexpected
sensitive content appears, preserve original privately and exact
commitment/omission reason. Manifest name/criterion/bytes/SHA256/
producer+exporter/privacy/limitations each payload, no self-hash.
Unique regular relative members, no symlink/traversal/duplicates,
verify all hashes and archive bytes/SHA, manifest SHA. Public manifest
binds four other public members and private archive. One evidence-only
nonforce child of exact effective issue/73 head; verify precondition
and independent parent/tree/five paths/blob readback. No blind retry.
If publication blocked return screened archive and explicit reason.
Operator attaches archive for Central; no PR.

## S6 bounded mechanical remediation and handback

Only demonstrated nonsemantic import/CLI/serialization/test
false-positive/adapter/projection defects in new runner and test file.
No corpus/key/prompt/scoring changes, no new model/resource limits,
no weakening receipt or identity protections, no semantic redesign.
Preserve original failure, exact diff and regression; reverify affected
gates and exact nonforce parent/readback if correction needed. Before
live refresh effective HEAD_SHA/COMMON. After live exporter-only
mechanical fix with unchanged actual request semantics, retain original
producer; never repeat inference. Routine command/path recovery
authorized; preserve friction; genuine semantic/provider/authority
blocker return Central, continue independent admissible work.

Return SLICE8=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Complete means admissible research evidence, not favorable screen.
Return E1-E7 actual dispositions/exits, source/tree/producer/exporter,
fixture/admission/seal identities, all per-arm denominators and
strict/neutral/abstained/critical/control and paired results, exact
lookup exposure and costs, physical/reuse counts, lifecycle and
limitations. No natural wall waiver. Include
EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT/COMMIT/TREE/PARENT,
TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS,
EVIDENCE_MISSING_ARTIFACTS and reasons, EVIDENCE_PRIVACY_CHECK,
EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/SHA256,
EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256.
Stop at Central adjudication. No further calls, PR, merge, deployment,
activation or closure.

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
