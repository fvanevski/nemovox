# #80 slice 2 — actionable lexical evidence, conditional realization and scoped reuse

## Authority and boundary

Repo fvanevski/nemovox, branch issue/80, governing issue #80 and AGENTS.md. Accepted main 70e8387c740d637087a8520e2104c2af38210986 (tree 658e2397d9a61be8e60013967402288d30fcbd41). Prior accepted integration/evidence head c8ee68da3beb9a2dbf9aad973d281cca0ba84cbd (tree 06c91b1967a63f0e26360ea837cab407d444e34c); prior tested source f330b11608e657cb63024cae8451602b23714814. Consume .handoff/issue-80/central-slice-1-adjudication.md; no repeat M13 physical campaign. Current exact target/tree/instruction blob supplied in kickoff.

LOCAL_AGENT_HARNESS=codex
LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-80/evidence/slice-2
EVIDENCE_PACKET_REQUIRED=yes

The operator delivering the kickoff expressly authorizes all steps and mutations declared here, including bounded owned native review sessions and at most one consolidated non-force in-scope integration/mechanical source commit plus one evidence-only commit. Do not ask for repeated approval. Mutable surfaces: fresh scratch, isolated detached worktree and its dependencies, issue/80 only, owned temporary native sessions and their ordinary lifecycle-managed state, declared evidence paths. No mutation of owner checkout, main, existing user jobs, private configuration, services outside the owned lifecycle, other models or processes. No PR/merge/close/deployment/default activation, no force/rebase/reset/clean, no new ASR/MT/vision/acoustic acquisition, no external media search, no new source correction, no replay of ambiguous native attempts, no new evaluation axis or threshold change. Do not download models. No new production design is delegated. Routine host path/env/configuration admission, test tooling, exact-binding corrections and unambiguous integration defects following staged design may be fixed without handback; preserve actual diff/reason and requalify invalidated evidence. Semantic/API/schema/expected-output/test-strength changes, source authority conflict, material behavior changes, unresolved native journal, destructive actions and unsafe exposure escalate to Central. Keep independent safe work moving.

Scope is the consolidated M1/M2/M4/M5/M10 implementation and actual compatible M6 evidence reuse: existing owner-bound caption receipt → unique local competing span → existing supplementary realization → existing exact comparative selection → physical delivery. M10 masking only when initial draft equals primary, no operator examples; no universal primary suppression. M5 local exact mention is not an alias/propagation authority. M3 early acquisition and M7 missing-occurrence discovery deferred because this consumer requires an existing owned occurrence and actual admitted caption; no demonstrated need for another scan or absent-owner synthesis. Existing #82 narrow advisory protections and #81 concurrency repair are not replaced; unrelated new advisory/script subsystems not imported. M13/Studio repair remain unchanged. Remaining candidate scope is a delivery decision on these options, integrated independent review, separately authorized merge and actual fresh-process operational acceptance, not another mechanism research program.

## T1 — Authenticate and prepare isolated source

Done: exact target and prior head/trees/branch, exact instruction blob, origin owner/repo, owner checkout untouched, admitted runtime paths recorded. Codex PreToolUse previously requires RTK prefix. For ordinary complete evidence use raw passthrough from first call; no literal-native control in scope. Run every shell submission with `rtk proxy` (or the actual admitted equivalent in the selected harness). Do not perform speculative memory scans or use reducers for required evidence. If a live guard changes the allowed form, record and obey it.

Use Bash, with TARGET_SHA, TARGET_TREE, INSTRUCTION_BLOB taken from kickoff. Operator starts in /workspace/nvidia-transcribe. The following are executable command shapes, not operator tasks. Maintain actual shell variables across calls using the harness's admitted shell session or repeat the explicit assignments; never assume shell persistence. Use separate calls to recover logs without rerunning producers.

```bash
rtk proxy pwd -P
rtk proxy git -C /workspace/nvidia-transcribe remote get-url origin
rtk proxy git -C /workspace/nvidia-transcribe status --porcelain
rtk proxy git -C /workspace/nvidia-transcribe rev-parse HEAD
rtk proxy git -C /workspace/nvidia-transcribe fetch origin refs/heads/issue/80 refs/heads/main
rtk proxy git -C /workspace/nvidia-transcribe ls-remote origin refs/heads/issue/80 refs/heads/main
rtk proxy git -C /workspace/nvidia-transcribe cat-file -t "$TARGET_SHA"
rtk proxy git -C /workspace/nvidia-transcribe rev-parse "$TARGET_SHA^{tree}"
rtk proxy git -C /workspace/nvidia-transcribe rev-parse "$TARGET_SHA:.handoff/issue-80/slice-2.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:.handoff/issue-80/slice-2.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:AGENTS.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:.handoff/issue-80/central-slice-1-adjudication.md"
rtk proxy git -C /workspace/nvidia-transcribe diff --name-status c8ee68da3beb9a2dbf9aad973d281cca0ba84cbd "$TARGET_SHA"
```

Inspect origin locally without exposing credentials. Require issue head target and main above; commit/tree/blob exact. Do not use guessed refs. If head moves, STALE, no mutation/promotion; preserve evidence. Create fresh root exactly once, capture actual path, never pre-clean or reuse. RP-01 proxy is outer command, Bash inner variables are normal native arguments.

```bash
rtk proxy bash -c 'umask 077; mktemp -d /tmp/nemovox-issue80-s2-XXXXXXXX'
```

Assign SCRATCH_ROOT to exact returned directory, OWNER=/workspace/nvidia-transcribe, WT="$SCRATCH_ROOT/candidate", PY="$OWNER/.venv/bin/python", STUDIO_PY="$OWNER/.venv-studio/bin/python", REGISTRY="$OWNER/configs/model-resources.local.json" (if actual admitted NEMOVOX_MODEL_RESOURCES overrides this, use that exact absolute path and record binding). If actual environment names differ, resolve from current host/repo-native configuration, not guesses; do not change user config. Use:

```bash
rtk proxy git -C "$OWNER" worktree add --detach "$WT" "$TARGET_SHA"
rtk proxy git -C "$WT" rev-parse HEAD
rtk proxy git -C "$WT" status --porcelain
rtk proxy mkdir -m 700 "$SCRATCH_ROOT/private" "$SCRATCH_ROOT/evidence"
rtk proxy bash -c 'cd "$1" && PYTHONPATH="$1/src:$1" "$2" -c "import sys,nvidia_transcribe; print(sys.executable,nvidia_transcribe.__file__)"' _ "$WT" "$PY"
rtk proxy bash -c 'cd "$1" && PYTHONPATH="$1/src:$1" "$2" -c "import sys,nvidia_transcribe; print(sys.executable,nvidia_transcribe.__file__)"' _ "$WT" "$STUDIO_PY"
rtk proxy sha256sum "$REGISTRY"
rtk proxy nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
```

Record exact interpreter and Node/npm versions, source and runtime paths privately; no credential-bearing env/config dumps. Host service/runtime safety via repository owned ModelLifecycle and admitted Qwen4Snapshot only. If unavailable capacity/identity, record typed blocker, continue deterministic work. Do not stop unrelated services or modify engine/config to gain capacity. One source remediation commit at most; preserve receipts and rebind actual tested SHA after commit. Do not switch harness for quota unnecessarily; if operator switches to eligible Antigravity, carry prior source/run identities and all executed/remaining actions, never replay ambiguous calls.

## T2 — Deterministic integration and protected predecessor

Done: all affected tests, static checks and approved Verify profile PASS, plus exact default-off config omission, source ownership, wrong/uncertain/ambiguous/outside/contradicted caption protection, context and mask proxy, replay tamper, actual provider integration and practical/recording comparison, Studio child CLI configuration, existing slice1 regressions. No test weakening. Central's sandbox could compile and run isolated selector checks, not the integrated repository; host is required. Use exact-head trusted Actions if Central returns admitted completed receipt; if unavailable due connector policy, execute complete local fallback in same campaign. Commands below use actual producer status, preserve complete logs:

```bash
rtk proxy git -C "$WT" diff --check c8ee68da3beb9a2dbf9aad973d281cca0ba84cbd HEAD
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; "$2" -m compileall -q src scripts tests' _ "$WT" "$PY"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -q tests/test_lexical_evidence.py tests/test_recording_review.py tests/test_studio_api.py tests/test_schedule_dwell.py >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$SCRATCH_ROOT/private/focused.log"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -m "not gpu" -ra >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$PY" "$SCRATCH_ROOT/private/core.log"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -m "not gpu" -ra >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$SCRATCH_ROOT/private/studio.log"
rtk proxy bash -c 'cd "$1/web"; if npm ci >"$2" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$SCRATCH_ROOT/private/npm-ci.log"
rtk proxy bash -c 'cd "$1/web"; if npm test >"$2" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$SCRATCH_ROOT/private/npm-test.log"
rtk proxy bash -c 'cd "$1/web"; if npm run build >"$2" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$SCRATCH_ROOT/private/npm-build.log"
```

Record actual counts/exits/skips/warnings/versions and complete relevant logs. If source correction needed, review exact diff, no changes to expected outcomes, security checks, reference propositions, runner budgets or acceptance criteria; commit once on exact target, verify parent, non-force push only after remote read, verify readback. Set TESTED_SOURCE_SHA to actual commit under test; rerun affected static/focused/full tests as required. Do not rerun a scored native case after source change without Central decision. Prior M13 matched media evidence reusable because compositor, render tests and allocation code unchanged; full tests still exercise integration.

## T3 — One frozen bounded native campaign

Done: matched controlled and exact ordinary retained conditional paths produce independently reviewable evidence (not self-graded quality). Use only staged scripts/qualify_issue80_lexical.py. It prepares plan, authored references, actual input/receipt commitments and runtime before native calls; freezes five French cases (two positive including partial caption, adequate primary, deliberately misleading partial caption, exact-match no-op). This is a conditional realization/selection comparison, not fresh ASR, real speech or vision evidence for the controlled fixtures. It supplies the same frozen initial draft and caption nomination in each arm, clearly records fixture responses, and executes actual existing supplemental and comparison stages through native owned Qwen4. The retained cohort uses the actual prior selected contract at SHA256 618ff0b4f8b417a5a7e273c2916501c5e4a45544d0f69932de137d4a551ad067, source media SHA256 b5433a5649dca74c06a8427c6b880662a6bc9b60c955054a901bc0fc98880c43, presentation SHA256 182eef0ef95bcf761081108d4d9029b970ce72abcb7a2e8d5e23560a3f5a19a6, exact owner event-00104. Its initial draft/nomination are fixed to the historical observed opportunity (not an unforced new nomination); compare candidate arms on actual retained source and exact admitted caption through real ReviewEvidenceProvider.restore/collect. No new acquisition; source/receipt/runtime/stream incompatibility BLOCKED_RETAINED_ADMISSION; run controlled cohort regardless. If previous private slice1 receipt identifies exact original path, pass --retained-contract with that verified path; otherwise producer bounded lookup under OWNER/outputs/studio/jobs, max 256 files. Never use redacted archive projection as original or select another witness. No broad home search. The preserved private original digests and byte identity remain mandatory.

Plan modes off, linked, linked_masked; baseline is candidate off (deterministic disabled equivalence in T2); all use existing practical preferred comparison and stage controls xhigh, 2048/1024 thinking, max 8192 output, 180s per request. Limits total 56 reserved attempts, 400000 uncached-input+output tokens, 900 native seconds, 1800 elapsed seconds (includes owned startup/teardown); per arm 18 reserved, 160000 work tokens, 360 native seconds. Check before dispatch and observed totals after. Unknown terminal/authority/cost blocker stops further native dispatch, do not replay. Ordinary settled negative review outcomes remain evidence, continue independent arms if owned release proven. No new model, no model-side grading. Native request log rows copied during owned session before teardown; exact SHA-bound start/done and terminal receipts required. Existing model lifecycle admission, native journal, actual capacity/ownership and GPU release govern. 
Run only after T2 required gates pass and tested source committed and clean; do not precreate producer leaf. TESTED_SOURCE_SHA is verified worktree HEAD (default kickoff target). If optional exact retained path exists, append --retained-contract "$RETAINED_CONTRACT" to the command (record actual invocation).

```bash
rtk proxy bash -c 'cd "$1"; umask 077; export PYTHONPATH="$1/src:$1"; if "$2" scripts/qualify_issue80_lexical.py --root "$1" --commit "$3" --owner-root "$4" --registry "$5" --output-dir "$6" >"$7" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$TESTED_SOURCE_SHA" "$OWNER" "$REGISTRY" "$SCRATCH_ROOT/private/native" "$SCRATCH_ROOT/private/native.log"
```

Do not interpret script exit alone as quality PASS. Inspect actual summary/plan and all arm receipts. Capture failed partial evidence, no rerun for favorable response. If integration producer fails before any physical dispatch, mechanically correct unambiguous implementation/environment binding following source/tests and rerun in a different fresh leaf; preserve failures. If native request has dispatched, no rerun of scored arms, no new fixture, no threshold/owner change. Unknown pending journal means stop native work and return exact private admission/intent/terminal evidence; do not remove it. Existing provider/engine safety guards may reject even within numeric limits; do not bypass. T4 proceeds even on partial results.

## T4 — Criterion evidence, privacy and publication

Done: criterion-complete public screened packet and necessary private attachment, including negative/blocked cases, exact execution identities; branch readback. Central judges actual selected and emitted English against independently frozen authored references, not model's comparative decision or agent semantic verdict. C1–C7 gates:

| Criterion | Required artifact / command or observation | Identity/comparison / privacy |
|---|---|---|
| C1 admission | T1 Git object/ref/origin, source tree and runtime import/version receipt, actual owner before/after | Exact prior/target/main/tested; public safe identity, private path details |
| C2 engineering | T2 complete required static/test/profile logs, exit/count, source diff if any | Exact tested source; screened public summary, necessary logs private |
| C3 route/guards | Focused actual provider/mode tests, Studio child CLI, checkpoint/disabled/guard tests | Candidate off/linked/masked, existing #78 and M13 regression; public test receipts |
| C4 material benefit | Native plan+references+inputs, actual prompts/response, selected contract, checkpoint, comparison and emitted SRT/ASS/lineage in all arms | Controlled independent authored obligations, off vs linked vs linked_masked; private actual payload |
| C5 actual retained/reuse | Exact original identities, real provider admission/reuse telemetry (zero new acquisition), retained arm actual outputs and zero-call resume; blocker if absent/incompatible | Exposed retained ordinary opportunity, not independent natural truth; private |
| C6 resource/integrity | All actual attempts/settled logs + intent, usage, lifecycle, elapsed, no source/MT/unowned change, provenance/selection replay, reconciled delivery, zero-call resume | Source/registry/runtime/owner/session binding; public aggregate, private exact request/receipt |
| C7 publication | manifest, private archive byte/hash/member verification, evidence-only git readback, complete friction ledger | Tested source vs evidence child, public safe |

Frozen decision rule: structural C1/C2/C3/C6/C7 mandatory. C4 linked is eligible for scoped opt-in only if at least one positive gains a material correct lexical proposition over off, no new consequential harm or unsupported specificity on any protected/adverse/no-conflict case or other positive, remaining propositions and actual delivery preserved. Assess M10 only if actual payload mask occurred and improves at least one positive over linked without new harm; otherwise Central may defer/remove masked candidate. Identical outcome is not evidence of incremental utility. No-op/protected changes in superficial wording alone are not consequential. C5 must demonstrate ordinary retained conditional transfer with exact real compatible evidence and zero new acquisition; actual natural correctness unverified without reference, do not force a win. C4/C5 are separate from initial nomination/acquisition quality. Compare actual conditional review work tokens and native time per cohort with off (absolute limits above and <=1.5x aggregate off for promotion of each treatment; if off cost zero, incremental work/time must be zero). Report actual including rejected/recovery calls; no exclude unfavorable attempts. If no gain/guard harm/cost excessive or retained blocked, return evidence and specific disposition; no tuning or new campaign. Central decides bounded revision/defer/discontinue and whether other qualified components advance. No default activation.

Public allowlist only .handoff/issue-80/evidence/slice-2/{checks.json,summary.json,friction.yaml,manifest.json}. Screen for original media/dialogue, prompts, text/encoded traces, credentials, private config/path, source media references and unrelated system logs. Publish scalar counts, hashes, structural statuses, concise blockers, actual identities, test excerpts without private content, resource totals and archive identity only. Private evidence needed for actual adjudication: native plan, references, controlled/retained inputs with actual content, actual request/response/fixture/terminal/intent/log rows, selected contracts, checkpoints, comparison replay, actual delivery SRT/ASS/lineage, provider, runtime and lifecycle receipts, necessary full test logs, failure receipts and any full repair diff. Do not include media bytes, model files, registry contents, credentials, unrelated raw logs, reversible token dumps not necessary to actual evidence, symlinks, absolute or traversing paths. Retain original bytes locally and provide necessary private exact content; if redaction, original SHA/size and precise projection scope, do not claim projection byte identity. If private trace unsafe to share, block criterion; no fabricated equivalence. Use existing trusted tar/Python stdlib packaging as prior slice1. Create separate fresh SHARE_ROOT (mkdir mode 700 inside scratch), copy only explicit screened needed regular files there, generate manifest.json listing relative path, SHA256, byte count, source and criterion. Exclude manifest from self-hash. Verify all members and exact hashes after archive build; archive outside input tree.

```bash
rtk proxy bash -c 'cd "$1"; tar -czf "$2" --files-from="$3"' _ "$SHARE_ROOT" "$SCRATCH_ROOT/issue80-s2-private.tar.gz" "$PRIVATE_ALLOWLIST"
rtk proxy tar -tzf "$SCRATCH_ROOT/issue80-s2-private.tar.gz"
rtk proxy sha256sum "$SCRATCH_ROOT/issue80-s2-private.tar.gz"
rtk proxy wc -c "$SCRATCH_ROOT/issue80-s2-private.tar.gz"
rtk proxy git -C "$WT" status --porcelain
rtk proxy git -C "$WT" diff --cached --name-only
rtk proxy git -C "$WT" ls-remote origin refs/heads/issue/80 refs/heads/main
```

Require exact current parent=TESTED_SOURCE_SHA and main accepted unchanged. Explicit stage only four packet paths (no git add -A), review staged names/diff, commit once and verify new parent; use non-force `rtk proxy git -C "$WT" push origin HEAD:refs/heads/issue/80` only after freshness proof. Fetch and verify remote SHA/tree, exact evidence-only delta and every blob readback vs published bytes/hashes. If remote moved STALE, stop mutation preserve packet locally, don't force. If ambiguous push inspect durable remote first. Owner checkout HEAD/status match T1; no cleanup destructive. No PR. Return PASS/FAIL/BLOCKED per criterion, actual tested SHA/tree, base, evidence commit/tree, source repair count/full diff reason, any remaining criteria, actual per-mode result and budgets/stop cause, physical vs logical/fixture counts, runtime/ownership release, prior evidence applicability, sanitized public packet SHA/size and archive manifest hash/path/bytes. Local PASS means structural execution and evidence complete, not independent quality promotion. If private required attachment, Central remains BLOCKED pending content review; attach once, no duplicative upload.

Return fields EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS (items/reasons), EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS=READY|BLOCKED, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST. End REQUIRED OPERATOR ACTION: Attach verified archive to next Central ChatGPT message if required; else REQUIRED_OPERATOR_ACTION=NONE.

## Canonical GHDEV-10 command-shape friction block (return exactly this field contract)

```text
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
```

Canonical unredacted empty form:

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

Record actual recovered friction separately from product verdict. Native Git and repo runtime remain authoritative; RTK raw proxy only when live guard requires, semantic navigation tools only for actual bounded dependency questions, no extra indexing/agents/memory campaign. Stop at this acceptance boundary.
