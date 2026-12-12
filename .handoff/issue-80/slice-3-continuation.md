# Issue #80 slice-3 bounded continuation — final outstanding qualification

## Authority and scope

Repository fvanevski/nemovox, branch issue/80, open issue #80, current AGENTS.md, original frozen .handoff/issue-80/slice-3.md and Central .handoff/issue-80/central-slice-3-partial-adjudication.md. This contract supersedes the original execution schedule only for its unexecuted suffix. It does not change original cases, criteria, resource ceilings, selected production source or model wire semantics.

Accepted control 70e8387c740d637087a8520e2104c2af38210986 (tree 658e2397d9a61be8e60013967402288d30fcbd41). Exact original tested source 630439549dbece042ef22e969380d79e4d94a9cf (tree c6c26bb850899ac705fababd058f6ed72b1ed0c0); evidence child b888a64caff927ac78c099aeca695635520c621e (tree 2509637b06d8b341ab3d12ea402c7ba5f1c9985d); Central adjudication 11a91ef77ba69b57f3d9f6d51d7d50af2c05df38 (tree aab0c17a56f7214c8e69200f24e6281f69763a19). Exact continuation target/tree/contract blob supplied in kickoff. Prior 295 focused, 1077 each non-GPU interpreter, 16 frontend, static/build and C1–C3 receipts remain valid for identical production and original qualification paths. New continuation-specific tests/static checks required; no full original Verify repetition or original campaign replay. M13/Studio and M14 physical qualification retained. C4 local compact+mask nonpromotion stands; no retuning. M5 remaining fixed remote class, M3/M6/M7 native transfer and reuse/advisory, M15 physical pressure are outstanding.

LOCAL_AGENT_HARNESS=codex
LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-80/evidence/slice-3-continuation
EVIDENCE_PACKET_REQUIRED=yes
REPOSITORY_VERIFY_AUTHORITY=prior-local-fallback-plus-focused-continuation
SEMANTIC_REVIEW_AUTHORITY=central-owned

The operator's kickoff authorizes one bounded continuation, private scratch/worktree and owned Qwen4/visual lifecycle, read-only original artifacts and device/service observations, at most one consolidated mechanical continuation-only correction commit before claim/dispatch and one evidence-only commit. No authorization for a new campaign, changes to original production or qualification semantics, model/engine/registry/config, original artifact/journal deletion, starting/stopping external services, media generation, new ASR/MT/acoustic, new model provisioning, threshold/expected-output changes, default activation, PR/merge/deploy/closure or destructive Git. Existing owner checkout, previous scratch and prior evidence remain read-only except the producer's exclusively created sibling continuation claim. No replay of completed or ambiguous requests. Routine environment/path/shell or indisputably mechanical defects in the new continuation runner/tests can be corrected before claim, with exact diff and focused checks; do not invent substantive fixes or relax admission. After claim, no producer rerun or source repair and re-execution. If blocked preserve original/new artifacts and return one consolidated handback. Codex/Antigravity ordinary Build-phase portability: if operator switches harness, carry exact prior/new source identities, claim state, completed stages, original receipts and remaining actions; never replay due to launcher change. Do not launch another harness yourself.

## T1 — Exact source and retained-input admission

Every shell submission begins with raw `rtk proxy` (GHDEV-10 RP-01; live Codex prefix guard observed). Use actual admitted equivalent only if current selected harness requires it. No speculative broad discovery. Start with:

```bash
rtk proxy pwd -P
rtk proxy git -C /workspace/nvidia-transcribe status --porcelain
rtk proxy git -C /workspace/nvidia-transcribe rev-parse HEAD
rtk proxy git -C /workspace/nvidia-transcribe fetch origin refs/heads/issue/80 refs/heads/main
rtk proxy git -C /workspace/nvidia-transcribe ls-remote origin refs/heads/issue/80 refs/heads/main
rtk proxy git -C /workspace/nvidia-transcribe rev-parse "$TARGET_SHA^{tree}"
rtk proxy git -C /workspace/nvidia-transcribe rev-parse "$TARGET_SHA:.handoff/issue-80/slice-3-continuation.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:.handoff/issue-80/slice-3-continuation.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:AGENTS.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:.handoff/issue-80/central-slice-3-partial-adjudication.md"
rtk proxy git -C /workspace/nvidia-transcribe diff --name-status 630439549dbece042ef22e969380d79e4d94a9cf "$TARGET_SHA"
```

Check actual origin sanitized without exposing credentials, exact main/branch/commit/tree/instruction blob from kickoff and original tested source; no production/old producer or prior artifact changes. If unexpected remote ref STALE. Create fresh collision-safe scratch using SW-01:

```bash
rtk proxy bash -c 'umask 077; mktemp -d /tmp/nemovox-issue80-s3-cont-XXXXXXXX'
```

Record returned SCRATCH_ROOT. OWNER=/workspace/nvidia-transcribe, WT="$SCRATCH_ROOT/candidate", PY="$OWNER/.venv-studio/bin/python", REGISTRY="$OWNER/configs/model-resources.local.json" or actual exact admitted absolute NEMOVOX_MODEL_RESOURCES. PRIOR_ROOT and PRIOR_ARCHIVE supplied in kickoff from original handback. If path differs, admit only positively identified original regular files and archive matching exact commitments, no broad home search and no source regeneration. Do not copy private data into candidate checkout. Verify prior archive bytes 6169011 SHA256 90a37b803263eb99e560b3318377ef661d8041e5098afadd1234597724c930ee; manifest SHA256 cd6522cfae390b66d6308b3aac762424531160be62653d9acc57705d4a4da641. Original plan SHA256 fbf0a83d5c5d1baec0f2e0cb5f722c2812143daf0f28f3237ac87fdacde5f635. Source old prior evidence retained. The continuation runner authenticates all consumed original files against that archive; no archive extraction or replacement. Use separate invocations with variables persisted by admitted shell session or repeat explicit assignments.

```bash
rtk proxy git -C "$OWNER" worktree add --detach "$WT" "$TARGET_SHA"
rtk proxy git -C "$WT" status --porcelain
rtk proxy mkdir -m 700 "$SCRATCH_ROOT/private" "$SCRATCH_ROOT/evidence"
rtk proxy bash -c 'cd "$1" && PYTHONPATH="$1/src:$1" "$2" -c "import sys,nvidia_transcribe,scripts.qualify_issue80_continuation as q,scripts.qualify_issue80_final as f; print(sys.executable,nvidia_transcribe.__file__,q.__file__,f.__file__)"' _ "$WT" "$PY"
rtk proxy sha256sum "$PRIOR_ARCHIVE" "$REGISTRY"
rtk proxy wc -c "$PRIOR_ARCHIVE"
rtk proxy git -C "$WT" diff --check 630439549dbece042ef22e969380d79e4d94a9cf HEAD
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; "$2" -m compileall -q scripts/qualify_issue80_continuation.py tests/test_issue80_continuation.py' _ "$WT" "$PY"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -q tests/test_issue80_continuation.py >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$PY" "$SCRATCH_ROOT/private/continuation-tests.log"
```

Verify import origins, complete focused exit/count, exact source and no old-path deltas, prior engineering evidence validity. If mechanically correcting the new continuation scripts/tests before claim, preserve failed output and diff, commit once non-force on exact current issue branch; rebind TESTED_CONTINUATION_SHA to actual HEAD and rerun affected tests. No repair to source or tests of original frozen campaign. If unrelated required source change is indicated, escalate. No repeated full suite, media construction or prior campaign replay. Record exact interpreter and environment identity, no secrets.

## T2 — Resource stability and startup reconciliation

Operator reports embeddings server was launched after the previous execution started. User will establish the intended embeddings service loaded/ready BEFORE continuation and keep it steady; actual existing state must be observed rather than assumed. If already running do not restart it. If not running, no agent start/stop is authorized: record actual operator-intended stable workload and current status; ask for operator action only if intended stable state is absent. No new embedding/model inference health probes. Use read-only service/socket status and existing readiness evidence, no guessed unit name. Device planning failure at prior 28308 MiB free versus successful starts 29994–30731 MiB, configured floor 27000 MiB. Timing of external workload is a plausible explanation, not verified root cause or guarantee of successful startup. No new arbitrary VRAM threshold, no config tuning or external process eviction. Admit actual ordinary owned model lifecycle and runtime. The producer samples GPU and compute-app state before/after each step and checks owned listener absent. Note external process changes separately, no process termination.

```bash
rtk proxy nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits
rtk proxy nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits
rtk proxy ss -H -ltn 'sport = :8001'
```

Capture full private read-only capacity and existing embeddings readiness/status evidence, before new dispatch and after completion. Verify no unknown owned session or journal, no competing writer on prior/continuation root. Runner authenticates original failed c10/off request/worker log exact byte sizes and hashes, selected config hash (never disclose config), original lifecycle/report, request intent and checkpoint. The actual original owned scratch path comes from the authenticated private failed-owned-startup.json. Require one startup_config log row, explicit device-budget rejection before readiness, no native pending/terminal/retired-pending journal, no native receipt/response, and verified release. If original logs unavailable/changed, block rather than infer no dispatch. Preserve original unresolved wrapper and its consumed reservation. Positive reconciliation is a precondition, not a deletion or reset. Copy exact original request/worker logs into new private evidence only if screened; otherwise preserve exact local bytes and report hash-bound sanitized classification/omission, never include selected.toml. Runtime fingerprint 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598 must match full original plan and both fresh observations; binary/source binding remains UNVERIFIED.

## T3 — Execute the largest bounded remaining slice once

Use scripts/qualify_issue80_continuation.py only. This is not the original producer main. It imports unchanged run_arm/acquire and exact original controls, prior ASR/MT contracts and six original media files. No upstream regeneration; no repeat of 26 completed arms, M13/M14, retained render, or original engineering. It re-derives the frozen authored case structure to verify identity, not to generate new evidence. It writes an exclusive durable sibling claim in the original scratch root, named issue80-slice3-continuation.claim.json. Never clear or replace the claim. If claim exists, return its existing evidence, not another execution. Output leaf must not exist before invocation. One fresh continuation execution; if admission fails before claim, resolve only ordinary mechanical preconditions with original receipts retained, no repeated speculative GPU starts. Once claimed, no rerun. In particular a second device-budget planning failure stops native continuation. No replay of physical or ambiguous attempts.

Cumulative limits (prior cost counted, not reset):
- 120 total physical reservations, prior 48, remaining 72. Prior 47 physical, one startup reservation retained.
- 1000000 total work tokens, prior 211269, remaining 788731.
- 1500 measured native seconds, prior 215.1226963079971, remaining 1284.877303692003.
- 3600 active elapsed seconds, prior 1828.9279034489882, remaining 1771.0720965510118. Inter-handoff idle interval excluded, new producer admission/teardown counted.
- Same per-arm ceilings 18 reserved, 160000 work tokens, 300 native seconds; recovered c10/off counts its prior one reservation in the 18. Original 8192 output maximum and 180s request timeout. Same native ownership, identity, journal and actual receipt checks. Measured overrun stops, no kill of an in-flight request to artificially enforce a number.

Fixed continuation priority (changed ordering only, no changed cases): eight pressure pairs p01–p08, then six native clips n01–n06 with one actual visual acquisition and off/compact downstream pair where observed, then c10–c12 off/compact. This prioritizes independently unresolved M15 and actual compatible reuse/availability/advisory over already negative local compact/mask. c10/off first two logical wire digests must match original before fresh execution; original startup reservation remains charged. A successful original fixture repeated deterministically is not new native inference. No new source-first arm, no c01–c09 replay. Original local treatment nonpromotion cannot be reversed by these additional results. For native outcomes, authored speech/nomination is not verified acoustic truth or autonomous discovery. Actual receipt reuse through real provider must be shown, no fixture-only savings; advisory points are not speech/insertions. If no missing-event opportunity, report not exercised. Preserve real adverse/control results, including no observation and no active budget. Local runner completion is not semantic PASS.

Use actual clean worktree HEAD as TESTED_CONTINUATION_SHA. Require branch/main fresh immediately before dispatch. Exact command:

```bash
rtk proxy bash -c 'cd "$1"; umask 077; export PYTHONPATH="$1/src:$1"; if "$2" scripts/qualify_issue80_continuation.py --root "$1" --commit "$3" --registry "$4" --prior-root "$5" --prior-archive "$6" --output-dir "$7" >"$8" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$PY" "$TESTED_CONTINUATION_SHA" "$REGISTRY" "$PRIOR_ROOT" "$PRIOR_ARCHIVE" "$SCRATCH_ROOT/private/continuation" "$SCRATCH_ROOT/private/continuation.log"
```

Record actual exit and full retained logs separately. Inspect summary, costs, plan, claimed state, all activation/receipt/replay/delivery/lifecycle artifacts and explicit missing tasks. On failure capture exact current state, actual reservations/known physical attempts, current journals and matched owned logs from the newly owned session (bounded identified owner scratch only), startup vs dispatch boundary, release proof. Do not reset journal/claim, stop unrelated services, re-run or alter a failed case. Continue independent packaging and evidence work. User's embeddings-order hypothesis is tested operationally by stable workload before admission, not as a controlled GPU causal experiment.

## T4 — Evidence and publication (one handback)

Original slice-3 C1–C7 remain governing. Preserve prior 26 complete controlled arms and all engineering/M14/M13 receipts by exact identity; no duplicate archive of previously delivered evidence. This continuation adds evidence for unresolved boundaries.

| Criterion | New required evidence / observation | Identity, comparison and privacy |
|---|---|---|
| C1 | exact continuation head/tree, original tested path equivalence, original archive+retained source commitments, import origin, runtime observations, embeddings/capacity pre/post, original full startup reconciliation | public safe commitments; private raw paths/processes/logs |
| C2/C3 | new targeted runner/test compile/diff/focused actual logs and prior engineering applicability; any authorized repair diff | exact continuation source; original production tested source unchanged |
| C4 | remaining fixed remote pairs actual wire, responses, selected, SRT/ASS/lineage and zero-call resume, c10/off original request binding and consumed reservation | c09 prior evidence; c10–c12 new only; controlled conditional; private |
| C5 | exact original six prepared contracts/media identity, real visual receipts, actual cache hit and no reacquisition, all selected/delivered native pairs and advisory outcomes, explicit absent/protected/uncertain controls | original synthetic construction already authenticated; new vision/selected records private |
| C6 | all pressure pairs' actual preview activation, selected English and delivered geometry; original/cumulative/incremental costs including startup failures and every physical terminal pair, lifecycle and journal; ordinary pressure_off vs pressure_on | M15 meaning-preserving material physical improvement, no known consequential harm, frozen comparison/bounds; M14/M13 evidence reused |
| C7 | screened 4-file packet, verified new private archive, exact branch readback, canonical friction | no private payload or host path in public |

Use original slice-3 frozen decision rules, including aggregate matched 1.5x costs, actual selected/delivered incremental utility and hard risk/integrity gates. Prior local compact and masking dispositions stand. M5 remote class must independently qualify; C5 actual avoided acquisition separate from semantic gain; M7 no insertion; M15 actual physical improvement with preserved material propositions. Central independently judges. Report each attempted/complete/ineligible/blocked/unexecuted task, producer failure vs semantic result, costs and elapsed cumulative, actual receipt counts, source/MT/unowned/owner preservation, no-op/zero-call continuation, release and capacity. If no actual new benefit or incomplete, preserve evidence; no additional inference. No new model judge.

Public allowlist only .handoff/issue-80/evidence/slice-3-continuation/{checks.json,summary.json,friction.yaml,manifest.json}. Screen every field: no private dialogue, prompts, raw trace/images, user media, credentials, registry/config contents, host paths or private process details. Public counts/status/hash/byte commitments/aggregate costs/typed blockers/exact source identity only. Private archive new evidence only: complete continuation output (actual requests/responses, native start/done, selected contracts/checkpoints, physical files, provider/acquisition/lifecycle/capacity/plan/summary/failure), focused log, Git/source/import/capacity admission and owner stability receipt, original startup-reconciliation proof and screened original full logs (if safe; otherwise exact original hashes/classification and explicit omission), actual command/exit, necessary repair diff, new failure evidence and friction. Exclude prior full archive/duplicate prepared media/ASR/MT original files, raw registry/selected.toml, models/fonts/credentials, unrelated logs and symlinks. Keep originals private on host; no destructive cleanup. If required evidence cannot safely be shared, report missing scope and blocker, not equivalence.

Create fresh SHARE_ROOT mode 700 inside scratch. Copy only explicit screened regular required files into it, preserving relative paths, not directory/file classification by assumed component count. Generate manifest.json listing relative path, SHA256, byte count, source and criterion; exclude manifest from self-hash. Generate an explicit PRIVATE_ALLOWLIST of all staged regular relative member paths plus manifest, outside SHARE_ROOT; reject any symlink/absolute/traversal/duplicates. Use known tar command from staged root, archive outside input; inspect and verify every actual tar member against manifest (no extraction into existing paths). Preserve source logs and original archive. Commands:

```bash
rtk proxy bash -c 'cd "$1" && tar -czf "$2" --files-from="$3"' _ "$SHARE_ROOT" "$SCRATCH_ROOT/issue80-s3-continuation-private.tar.gz" "$PRIVATE_ALLOWLIST"
rtk proxy tar -tzf "$SCRATCH_ROOT/issue80-s3-continuation-private.tar.gz"
rtk proxy sha256sum "$SCRATCH_ROOT/issue80-s3-continuation-private.tar.gz"
rtk proxy wc -c "$SCRATCH_ROOT/issue80-s3-continuation-private.tar.gz"
rtk proxy git -C "$WT" status --porcelain
rtk proxy git -C "$WT" ls-remote origin refs/heads/issue/80 refs/heads/main
```

Review actual screened public packet bytes, SHA/size and staged path inventory. Explicitly git add only four authorized packet paths; git diff --cached --name-only, --check and actual diff. Parent exact TESTED_CONTINUATION_SHA; main unchanged. One evidence-only commit, no-force push `rtk proxy git -C "$WT" push origin HEAD:refs/heads/issue/80` after exact remote freshness; fetch/readback full commit/tree/parent and every published blob bytes. If ambiguous push read durable state before retry. STALE on ref movement, no force, preserve local fallback. Owner checkout HEAD/status unchanged. No PR. Return source, actual tested original/continuation SHA/tree, evidence child SHA/tree, repair count/reason, C1–C7 PASS/FAIL/BLOCKED, all newly observed vs reused counts and scope, original and new attempt/cost/elapsed, original claim and any missing/blocked, actual startup/capacity/ownership release, mechanism-specific outputs for independent Central adjudication.

Return EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA (original production), TESTED_CONTINUATION_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS with reasons, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS=READY|BLOCKED, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST. If new private evidence required, REQUIRED OPERATOR ACTION: Attach only the new verified archive to next Central message. Else REQUIRED_OPERATOR_ACTION=NONE. A missing required artifact remains BLOCKED. Return complete canonical friction block below. Stop at the acceptance boundary.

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
