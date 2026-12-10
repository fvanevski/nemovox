# #73 — Slice 6 assessment continuation

## S0 authority, exact scope and stop

Read AGENTS.md, live #64/#73, docs/ISSUE_73_REFERENCE_ASSESSMENT.md,
docs/ISSUE_73_REFERENCE_CONTINUATION.md, both assessment scripts and
affected tests. This continuation supersedes the prior live judge
execution schedule only as specified. Antigravity CLI Build-equivalent
role. Central authored code, recovery, identity projection, replay,
protocol and regressions. No substantive local redesign.
Use previous .handoff/issue-73/slice-6.md only for retained host service
ownership/lifecycle and delivery rules; not authority to repeat work.

Accepted Slice 6 E1-E3, E6-E7. E4/E5 blocked at initial control due to
model-listing volatile created mismatch. 29 strict timing cases fully
prepared; original archive and raw attempts preserved. No natural
assessment executed. Reuse all unaffected evidence. New generation 0.
Maximum cumulative assessment attempts 15 only on the insufficient
historical control evidence path; otherwise 14 or 1 on recovered fail.
No new corpus, ASR/MT, generation, extraction, reference qualification,
alignment, held-out access, runtime optimization, cloud inference,
install/download, dependency/runtime config change, unrelated eviction,
production integration, PR, merge, deployment, activation or closure.

## S1 exact-source deterministic Verify

Set HEAD_SHA, EXPECTED_TREE, INSTRUCTION_BLOB, PROTOCOL_BLOB from kickoff.
Bash, private scratch, actual native producer exits. No owner checkout
mutation. Create fresh scratch, never overwrite historical files.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=5407fcaf01c590c460dc9dff88936537d573d0ca
    PRIOR_TESTED=383116d32faed3d153c0a9e5c4970167560cab46
    OLD=/workspace/nemovox-73-s6.acHXgky8
    ARCHIVE="$OLD/nemovox-73-slice6-private-evidence.tar.gz"
    RUN=$(mktemp -d /workspace/nemovox-73-s6-cont.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    mkdir "$RUN/host-private" "$RUN/evidence-private" "$RUN/public" "$RUN/logs"
    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-6-continuation.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_REFERENCE_CONTINUATION.md")" = "$PROTOCOL_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    COMMON=(--source-root "$CAND" --expected-commit "$HEAD_SHA" --prior-root "$OLD" --prior-archive "$ARCHIVE")
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.assess_frozen_reference as a, scripts.continue_frozen_reference as c; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (a,c))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.assess_frozen_reference as a, scripts.continue_frozen_reference as c; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (a,c))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_assess_frozen_reference.py tests/test_reference_qc.py tests/test_proportionate_narrative.py tests/test_narrative_situation.py tests/test_staged_narrative_review.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Expected delta from PRIOR five paths:
M scripts/assess_frozen_reference.py
A scripts/continue_frozen_reference.py
M tests/test_assess_frozen_reference.py
A docs/ISSUE_73_REFERENCE_CONTINUATION.md
A .handoff/issue-73/slice-6-continuation.md
No src/web/config/workflow/dependency changes. Reuse frontend and disabled
parity by exact exclusion from PRIOR_TESTED. Repository-native local Verify
fallback (prior trusted dispatch not admitted). Record actual exits and
denominators; preserve full private logs and warning/failure evidence.
Use actual producer exit before display, e.g.
if command > "$LOG" 2>&1; then rc=0; else rc=$?; fi
No live if required Verify fails. S6 bounded mechanical fixes only.

## S2 offline admission and original control recovery (zero POSTs)

Original scratch is read-only. Prior archive:
7346 bytes, SHA256 368e730d11b0db3279cf68114a04e2407baad5a2468899cff6d2d949477f7479
manifest acfa29fc957c8131e90d87cf3661f1ec54115c1f5e4f70c8725b7b4adc6741b5.
Retained exact paths in OLD/host-private:
rec_04-frozen.json, rec_04-prepared.json, rec_11-frozen.json,
rec_11-prepared.json, judge-spec.json, judge-identity.json, judge-run/.
Original prepared/frozen, judge binding, raw response, abort, archive
and historical producer commitments are pinned in continuation module.
No full old generation replay or new reference access. Rebuild exact
prepared questions from retained parsed events and frozen inputs only.

Before admitting, inspect only retained S6 judge-run and actual original
service/log evidence for contemporaneous original pre/post /v1/models
raw response JSON. Original runner did not persist those GET responses;
absence is expected and sufficient for the insufficiency path. Do not
query a new server to reconstruct historical metadata. If genuine both
preimages and actual correspondence to original process/request/order
exist, create optional host-private history-witness.json with:

    {"before":{"path":"<original relative file under OLD>","offset":0,
      "length":<actual byte length>,"source_sha256":"<actual whole file hash>",
      "span_sha256":"<actual byte-span hash>"},
     "after":{<same fields for original post-response observation>}}

offset/length are byte ranges of exact original JSON listing object with
data array (0/full file if raw JSON file). Verify original log receipts
and actual historical pre/post correspondence; source hashes alone do not
establish contemporaneity. Preserve original files unmodified. The runner
checks original full digest, changed timestamp, stable equality and exact
raw response. If one or both observations absent or not demonstrably
contemporaneous, omit witness, explicitly document missing evidence; no
fabricated preimage, inferred timestamp, copied current listing or guessed
JSON. If supplied witness is inconsistent, stop affected admission. Use:

    WITNESS=()
    # Only when genuinely qualified, WITNESS=(--historical-witness "$RUN/host-private/history-witness.json")
    ADMISSION="$RUN/evidence-private/continuation-admission.json"
    "$PY" -m scripts.continue_frozen_reference admit "${COMMON[@]}" "${WITNESS[@]}" --output "$ADMISSION"
    RECOVERY=$("$PY" -c 'import sys; from scripts.reference_qc import read; print(read(sys.argv[1])["control_recovery"]["status"])' "$ADMISSION")

Require admit exit0, actual 29 strict cases and 13 natural batches.
Preserve exact admission and witness selection for later replay.
If RECOVERED_FAIL, never start model; S3 run offline with no PID/proof
flags to write the sealed negative result. If RECOVERED_PASS or
INSUFFICIENT_HISTORICAL_EVIDENCE, proceed to S3 same judge.
Original aborted response remains historically unqualified; recovered
control grades separate. Actual original normal terminal alone is not
control PASS. No resampling a genuinely negative control.

## S3 rebind the fixed local assessor and execute bounded continuation

For RECOVERED_FAIL, set LIVE=() and skip service setup. Otherwise use
the same actual existing operator-owned Qwen3.8-27B NInfer service from
the S6 host identity receipt and launch logs, not another model. Actual
model artifact SHA256 65f9d2ab1161e95d65ecdb20858b42ae937bb40c92d3dabf969fd47bfd03c0cb,
prior identity digest 58183c7c2c914fbf0e330bdc2553160cfb148e40e8bc950b1f9a2ec769019f50,
prior runtime digest 4cdcae71886958ed3216b4fb47025566ea7c2e050d2105c8e4e778eeba6aeffe,
context262144, localhost8001. Original prior service was stopped cleanly.
Refresh initial host state, no unresolved owned attempts, safe resources
and actual current assets. Do not assume port/service state unchanged.
Use actual previous launch command/config from retained S6
judge-identity.json and original service launch evidence, including actual
executable, cwd and env; private paths/options are host-only. This
host-specific command is not present in screened Central evidence:
recover it from the exact prior receipt, not guess flags or perform a
new serving discovery campaign. Reuse prior owned start/stop shape.
No new model/service config, no installations or unrelated eviction.
Same effective model, backend/launch settings, context and generation
controls; new process epoch expected. Verify current checkpoint identity
by actual content hash or previously authenticated artifact inventory
and unchanged file identity. If identity or capacity is not supported,
block rather than substitute. Observe initial/active/final GPU and
process/listener state, sample VRAM at 3s cadence. Restore only service
state changed by this task; preserve actual terminal/pending evidence.

Bind actual direct NInfer process PID (not LiteLLM or wrapper). Use
current observed process/listener checks and actual /proc/PID/exe SHA.
Save current runtime receipts under RUN/host-private; prior original
receipts stay OLD. Create RUN/host-private/runtime-proof.json from
actual observed evidence, following exact schema validated by
validate_runtime_proof and verify_runtime_observations:

    {
      "backend":"ninfer-serve",
      "prior_identity_evidence_sha256":"58183c7c2c914fbf0e330bdc2553160cfb148e40e8bc950b1f9a2ec769019f50",
      "model_artifact_sha256":"65f9d2ab1161e95d65ecdb20858b42ae937bb40c92d3dabf969fd47bfd03c0cb",
      "current_executable_sha256":"<actual executable bytes hash>",
      "prior_effective_settings": {
        "model_id":"<actual exact prior served id>",
        "port":8001,"context_limit":262144,
        "model_artifact_sha256":"65f9d2ab1161e95d65ecdb20858b42ae937bb40c92d3dabf969fd47bfd03c0cb",
        "backend_identity":"<actual prior binary digest/build identity>",
        "effective_launch_options":<actual comparable launch options or their digest>
      },
      "current_effective_settings":<same semantic fields derived independently from current evidence>,
      "prior_observations":[{"path":"<relative original file under OLD>","sha256":"<actual bytes hash>","observation":"<what proves prior identity>"}],
      "current_observations":[{"path":"<relative current receipt under RUN/host-private>","sha256":"<actual bytes hash>","observation":"<what proves current identity>"}]
    }

Include actual comparable quantization/speculative/KV/reasoning and
generation settings when observed (NVFP4+DFlash2, draft7, k8v4,
original thinking/generation controls); same exact observed launch
options and backend identity can establish equivalent settings without
duplicative per-field attestations. Do not manufacture unsupported
historical binary hash: actual comparable observed build/version can be
used, identify limitation. Only use a digest of original actual launch
preimage/receipt and independently captured current options; do not
copy old dictionary into current as proof. Exclude process epoch and
nonsemantic ephemeral log/PID paths from settings comparison, preserve
actual underlying original/current receipts. Verify actual model artifact
and executable, source evidence file hashes. Record observed backend
version/asset/config/runtime settings and new process binding separately.
The new runner hashes current executable and checks actual /proc process
and socket ownership at each listing probe; raw listings host-private.
No post-response guard bypass. Do not modify model descriptor, runtime
or serving config to manufacture stability. If existing direct service
does not fit the actual bound model/ownership/namespace, block.
Read-only current listing checks permitted to confirm provider behavior;
no extra POST. Save any such actual raw observations privately.
Do not confuse current listing probes with historical witness.

    LIVE=()
    # For the live branches set PID to the actual directly owning NInfer PID.
    # LIVE=(--pid "$PID" --runtime-proof "$RUN/host-private/runtime-proof.json")
    JUDGE_RUN="$RUN/host-private/judge-run"
    "$PY" -m scripts.continue_frozen_reference run "${COMMON[@]}" "${WITNESS[@]}" --admission "$ADMISSION" "${LIVE[@]}" --output "$JUDGE_RUN" --confirm-continuation

Use actual prior authorized local auth if needed via
NEMOVOX_REFERENCE_JUDGE_TOKEN environment only. No credentials in files.
Exactly one invocation; no retry after any posted or unknown attempt.
Historical generation92, new0, separate prior assessment1. Recovery
pass: 13 max new; recovery fail:0; insufficient history:14 max new
(single control then 13 only on pass), cumulative ceiling15. This
explicit one-post contingency is not an extra retry budget.
Fixed model, exact schedule/order/questions/rubric/temperature0,
max_tokens16384, actual context admission. No changed prompt or alternate
judge after results. Actual native server receipts vs HTTP attempts distinct.
Model listing normalization only created, retain all other fields and
actual process binding. Unknown transport, actual binding drift, unsafe
resource, unresolved ownership stops further POSTs. Preserve earlier
qualified terminal responses and aborted attempt. Known malformed terminal
or incomplete JSON is missing quality evidence, not retry authority.
Exit0 control pass with terminal run (may have missing grades);
exit3 failed control or typed abort, preserve partial evidence.
Initial binding failure before a sealed run: return blocker and original
observations, no automatic rerun. Continue offline admissible work.

## S4 offline replay and report (zero POSTs)

After the one run, use actual producer SHA (not inferred latest).
Same COMMON, WITNESS and ADMISSION. No model needed. Restore original
owned service state when safe; do not start/restart it for projection.

    PRODUCER_SHA="$HEAD_SHA"
    "$PY" -m scripts.continue_frozen_reference project "${COMMON[@]}" "${WITNESS[@]}" --admission "$ADMISSION" --run-root "$JUDGE_RUN" --producer-commit "$PRODUCER_SHA" --output "$RUN/evidence-private/reference-assessment-projection.json"

Exact prepared reconstruction, old blocked replay, historical recovery,
new request/response/receipt and stable/raw model observation binding,
session and sealed result replay. Report actual created values and
stable/full digests for successful probes, distinct process identity,
actual model/backend/artifact and receipt commitments. Do not claim old
timestamp-only root cause independently proved if original pre/post
witness absent. If genuine historical negative or new control failure,
zero natural scores. If all 29 not fully scored, report explicit
unscored/partial/uncertain and reasons. Report all four B/C changed
choices including absent scores, exact owner/grade/attribution. Other
metrics from actual projection: primary and A, pool opportunities,
best selections, material repair/regression/critical, B/C,
revision-exposed C2/C3, C/D active and whole track, four passages,
historical S4 partials. Equal grade is not exact semantic equivalence;
identical text not incremental benefit. If exporter failure, recover
retained evidence without inference; no false completion.

## S5 evidence matrix and delivery

E1 exact-source Verify -> private verify-receipts.json and public
checks.json -> actual command exits, denominators, source/tree, initial
failures and exact changes, unaffected frontend/disabled-parity reuse.
E2/E3 reuse -> continuation-admission.json -> authenticated original
archive, exact frozen/prepared hashes, original blocked replay, 29
strict cases, actual four variants per alias, zero new extraction and
generation. Historical observation receipts when present: separate
screened historical-control.json -> original response/request, actual
pre/post observation hashes, prior process/terminal correspondence,
recovery status/labels or exact missing preimages. No reconstructed
historical observation or fake old PASS.
E4 fixed assessor -> judge-runtime.json -> actual previous/current
asset/effective settings proof, source receipt hash inventories,
current process and executable/listener/runtime identity commitments,
actual raw/full/stable metadata digest and timestamp observations,
control disposition and real HTTP attempted/terminal/aborted counts,
provider usage and wall time. Historical control preserved separately,
new model identity qualified only for actual current session.
E5 scoped scores -> reference-assessment-projection.json -> exact
offline replay with actual producer/exporter and per-case categorical
grades, missing/partial counts, all four B/C changed choices, metrics.
If no sealed run, explicit missing reason and safe partial receipts.
No new human/provenance campaign or source-truth/held-out claims.
E6 preservation -> public preservation.json and private judge-runtime.json
-> owner checkout, prior roots/archives/media unchanged, actual service
initial/final state and ownership/GPU release, zero new generation,
all attempt accounting, prior failed wall screen preserved.
E7 delivery -> friction.yaml and public/private manifests -> exact
privacy/integrity inventory and authenticated remote parent/tree/path
readback; explicit absent criteria. Raw logs, model response,
reference/source/candidates/allocations, questions, prompts, provider
thoughts, raw listing, paths/config/credentials, encoded raw and runtime
proof preimages stay host-only. Only safe categorical scores, aggregates,
hashes, non-sensitive model/observed epoch metadata in screened archive.

Public root .handoff/issue-73/evidence/slice-6-continuation:
summary.json, checks.json, preservation.json, friction.yaml, manifest.json.
Private archive RUN/nemovox-73-slice6-continuation-private-evidence.tar.gz
(0600, owner-only scratch). Include above screened private artifacts
and manifest.json; if blocked include actual available details and
missing criteria/reasons, not placeholder PASS. Manifest all payloads
name/criterion/bytes/SHA256/producer+exporter identity/privacy/limitations.
Exclude manifest itself from payload hash list. Unique regular safe
relative members only, no traversal/symlinks/duplicate names.
Verify archive bytes/SHA256, exact membership and every member hash,
manifest SHA; public manifest binds all public members and private
archive commitments. One evidence-only nonforce child of exact effective
head on issue/73; check exact remote precondition and verify independent
parent/tree/five paths/manifest readback. No blind retry. If publication
blocked, screened private fallback and explicit reason.
Return attachment path; operator attaches private archive to Central.

## S6 bounded mechanical remediation

Only demonstrated nonsemantic adapter/import/CLI/artifact/fixture/
serialization/projection defects in scripts/assess_frozen_reference.py,
scripts/continue_frozen_reference.py and tests/test_assess_frozen_reference.py.
No substantive identity/recovery/grade/prompt/privacy/runtime/call-cap/
semantic/validation policy change. Do not weaken actual process/listener
or receipt integrity, change checkpoint/config, or replace assessor.
Preserve original failure, exact diff, regression and reverify affected
deterministic gates; commit narrow nonforce child with exact parent and
readback. Before live refresh COMMON effective SHA; after live exporter
only if original request semantics unchanged, retain actual producer.
Never repeat inference to fix export. Genuine semantic/integration or
authority defect return Central; continue independent admissible evidence.
No extra PR or unrelated cleanup.

Return SLICE6_CONTINUATION=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Actual E1-E7 dispositions/exits, starting/effective SHA/tree, actual
producer/exporter, prior archive/admission/recovery and new runtime
identities, historical1/new/cumulative attempts and terminal counts,
generation92+0, raw/stable metadata commitments and actual control status,
coverage and grades, material comparisons/limitations and prior 3x wall
FAIL. No fabricated scores or historical PASS. Delivery fields
GITHUB_EVIDENCE_ROOT/COMMIT/TREE/PARENT, EVIDENCE_PACKET_REQUIRED,
TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS,
EVIDENCE_MISSING_ARTIFACTS and reasons, EVIDENCE_PRIVACY_CHECK,
EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/SHA256,
EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256.
Return in conversation plus screened evidence. Stop at Central adjudication.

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
