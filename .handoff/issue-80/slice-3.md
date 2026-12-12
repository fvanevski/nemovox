# #80 slice 3 — final consolidated mechanism-directed implementation and qualification

## Authority and boundary

Repo fvanevski/nemovox, branch issue/80, governing issue #80 and AGENTS.md. Accepted main 70e8387c740d637087a8520e2104c2af38210986 (tree 658e2397d9a61be8e60013967402288d30fcbd41). Prior consolidated branch 62b5d347a6b7fab7a427bf28a4310b45a3905923 (tree 80e4193c305756d934159b87e16b1cc4f6117dfe). M13 and Studio concurrency accepted at f330b11608e657cb63024cae8451602b23714814, adjudicated at c8ee68da3beb9a2dbf9aad973d281cca0ba84cbd. Slice-2 negative results preserved at tested 16f71b80e081c440beae486b2637277cca80cc3b and evidence 9be5561d2dd6bb6ca2393927d758d7dcd42dc78f. No replay or retrospective relaxation. Target identity supplied by authenticated kickoff.

LOCAL_AGENT_HARNESS=codex
LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-80/evidence/slice-3
EVIDENCE_PACKET_REQUIRED=yes

The operator's kickoff authorizes the declared isolated worktree, bounded owned ASR/specialist MT/Qwen4 review and visual acquisition, local synthetic media construction, one consolidated non-force in-scope mechanical integration commit if needed, and one evidence-only commit. No repeated approval for declared steps. No mutation of owner checkout, main, original recordings/jobs, model installation, registry, services outside owned lifecycle, or other processes. No PR/merge/close/deploy/default change, force/rebase/reset/clean, external acquisition, model provisioning, broad home search, canonical source repair, unbounded inference, new axes or changed thresholds. Never replay ambiguous native attempts or resample favorable results. Ordinary host path/tooling and unambiguous integration defects may be repaired without handback before scoring; preserve original logs and exact diff. No semantic/API/contract/expected-output changes or new mechanisms delegated. Escalate those defects; continue independent safe work. If operator switches to Antigravity, ordinary Build-phase work can carry forward admitted identities and existing receipts; never launch another harness yourself or replay settled/unknown calls.

Candidate scope:
- M1/M2/M4 compact replacement of redundant supplementary literal projection, owner-bound source span vs observed caption, actual ordinary comparator unchanged. M10 source-first target-only withholding only when initial candidate repeats primary and no operator examples; compare compact vs compact_source_first, no additive link treatment.
- M5 explicit nominated earlier reference and actual observation, never lexical identity propagation. M3 only conditional selective prefetched availability through the real provider, not automatic early discovery efficacy. M6 exact admitted restoration and real consumer cache reuse. M7 observed uncovered-caption points, speech unverified, no insertion. M8 not authorized; no canonical recovery. M11/M12 no added judge/third proposal; actual selected candidate failures may inform final adjudication, no alternate inference campaign.
- M14 protected SRT constituent line split with same words/timing/line count/feasible width, identical ASS. M15 bounded common physical primary preview, one existing proposal conditioned; compare actual final delivery against ordinary post-M13 control, no post-selection rewrite or length override. M16 protected, no new stacking algorithm; M17/M18 not repeated. M13 allocation and Studio metadata repair preserved.
- Candidate settings disabled by default; acceptance and any final opt-in dispositions Central-owned. Native synthesis intent and ASR text are not independently verified acoustic ground truth. Distinguish real vision observation from authored fixtures and actual measured delivery from player pixel claims.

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
rtk proxy git -C /workspace/nvidia-transcribe rev-parse "$TARGET_SHA:.handoff/issue-80/slice-3.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:.handoff/issue-80/slice-3.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:AGENTS.md"
rtk proxy git -C /workspace/nvidia-transcribe show "$TARGET_SHA:.handoff/issue-80/central-slice-1-adjudication.md"
rtk proxy git -C /workspace/nvidia-transcribe diff --name-status 62b5d347a6b7fab7a427bf28a4310b45a3905923 "$TARGET_SHA"
```

Inspect origin locally without exposing credentials. Require issue head target and main above; commit/tree/blob exact. Do not use guessed refs. If head moves, STALE, no mutation/promotion; preserve evidence. Create fresh root exactly once, capture actual path, never pre-clean or reuse. RP-01 proxy is outer command, Bash inner variables are normal native arguments.

```bash
rtk proxy bash -c 'umask 077; mktemp -d /tmp/nemovox-issue80-s3-XXXXXXXX'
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

Done: all affected tests, static checks and approved Verify profile PASS, plus exact default-off config omission, source ownership, wrong/uncertain/ambiguous/outside/contradicted caption protection, nominated context and source-first boundary, replay tamper, actual provider integration and practical/recording comparison, real primary preview, protected line wrapping, Studio admission and child CLI configuration, existing slice1 regressions. No test weakening. Central inspected and staged actual source and tests; no integrated execution is claimed before host verification. Use exact-head trusted Actions if Central returns admitted completed receipt; if unavailable due connector policy, execute complete local fallback in same campaign. Commands below use actual producer status, preserve complete logs:

```bash
rtk proxy git -C "$WT" diff --check 62b5d347a6b7fab7a427bf28a4310b45a3905923 HEAD
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; "$2" -m compileall -q src scripts tests' _ "$WT" "$PY"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -q tests/test_issue80_final.py tests/test_recording_review.py tests/test_studio_api.py tests/test_schedule_dwell.py >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$SCRATCH_ROOT/private/focused.log"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -m "not gpu" -ra >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$PY" "$SCRATCH_ROOT/private/core.log"
rtk proxy bash -c 'cd "$1"; export PYTHONPATH="$1/src:$1"; if "$2" -m pytest -m "not gpu" -ra >"$3" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$SCRATCH_ROOT/private/studio.log"
rtk proxy bash -c 'cd "$1/web"; if npm ci >"$2" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$SCRATCH_ROOT/private/npm-ci.log"
rtk proxy bash -c 'cd "$1/web"; if npm test >"$2" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$SCRATCH_ROOT/private/npm-test.log"
rtk proxy bash -c 'cd "$1/web"; if npm run build >"$2" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$SCRATCH_ROOT/private/npm-build.log"
```

Record actual counts/exits/skips/warnings/versions and complete relevant logs. If source correction needed, review exact diff, no changes to expected outcomes, security checks, reference propositions, runner budgets or acceptance criteria; commit once on exact target, verify parent, non-force push only after remote read, verify readback. Set TESTED_SOURCE_SHA to actual commit under test; rerun affected static/focused/full tests as required. Do not rerun a scored native case after source change without Central decision. M13 accepted matching evidence is reusable for unchanged allocation code; verify the changed formatting/CLI/Studio consumers and disabled baseline. No full M13 replay is required.

## T3 — One frozen final qualification campaign

Producer scripts/qualify_issue80_final.py, cases scripts/issue80_final_cases.py, native construction scripts/issue80_final_media.py. All prospective stimuli, rubric and stage bounds authored by Central. No agent authors or substitutes cases. Controlled 12 independent contracts in six paired contexts (French/Mandarin); local caption and remote scene observations injected, initial draft/nomination frozen. Eight local cases off/compact/compact_source_first; four remote cases off/compact; unchanged payloads and abstentions still evidence. Real supplementary realization and exact comparison, both formats, zero-call resume. Do not mistake positive nomination fixture for native initial behavior or independently verified speech.

Six fresh short synthetic AV recipes n01–n06, 3 fixed 8-second slots each, local eSpeak available voice and font glyph coverage, FFmpeg mux, decoded PCM and frame hashes, actual local voice phoneme trace. Retain exact media and construction receipts; do not change font/voice/content/rate/slot based on observed outcomes. No downloads; missing tools or voice is typed construction blocker. No claim phoneme trace proves pronunciation; independently inspect decoded audio/frame evidence where competent, flag unverifiable linguistic ground truth. Native MOSS once per built clip, specialist MT once per admitted clip (max 6 each, objective failure fallback only through existing authority), no source repair. Preparation ceiling 900 seconds; per-clip pre-MT gate 300 seconds. Only unique actual observed owner midpoint in fixed slot eligible; no timing or owner rewrite. Real visual acquire once for the fixed nominated reference, exact current provider identity and stream; freeze actual receipt then off/compact real downstream cache hit with acquisition forbidden. M6 require actual physical acquisition at origin and observed real collector reuse per arm; no avoided call from authored fixture. M3 measures conditional availability/consumer use, not automatic nomination/discovery efficacy. M7 assess actual sampled uncovered dialogue-caption point vs known owner coverage; protect graphics, uncertainty, contradictions, overlaps. If no omission occurred, report not exercised; no intentional deletion of actual native row or synthetic claim of missing speech. No M8 dispatch.

Eight actual primary-preview pressure cases, ordinary vs pressure_on, both post-M13 physical deliveries, real model initial proposals and exact comparator; no forced candidate. Eight deterministic paired SRT boundary cases; identical ASS, cue times and normalized words. Exact retained slice-1 selected contract SHA256 618ff0b4f8b417a5a7e273c2916501c5e4a45544d0f69932de137d4a551ad067, media b5433a5649dca74c06a8427c6b880662a6bc9b60c955054a901bc0fc98880c43, presentation 182eef0ef95bcf761081108d4d9029b970ce72abcb7a2e8d5e23560a3f5a19a6: physical paired rerender only, no native retained replay. If exact original path available, use --retained-contract "$RETAINED_CONTRACT"; otherwise bounded exact hash lookup. Missing/incompatible typed blocker, no substitution. Actual source-relative retained pressure and baseline physical identity rely on prior adjudicated archive where applicable; not independent natural linguistic truth.

Total 120 reserved Qwen4 physical attempts, 1,000,000 uncached input + output work tokens, 1500 measured native seconds, 3600 campaign elapsed seconds including all preparation/startup/release. Per arm 18 reserved attempts, 160000 work tokens, 300 measured native seconds. 8192 max output and 180s per request. Reservations checked before dispatch; measured ceilings checked after completed work, stop on breach, never increase bounds. Native lifecycle and pending-journal authority can stop earlier. Plan nominal opportunity count is not a guarantee of fitting ceilings; preserve partial coverage if bounded work cannot finish. Actual expected and observed runtime commitments must be recorded before mismatch decision; no bypass on drift. No model self-grading or second model assessor. Stop native on unknown terminal, identity/resource release mismatch, or hard invariant/cost breach. Settled adverse/negative review results are evidence, not reason to repeat. Preserve failed preparation/dispatch receipts and independently safe engineering/packaging work.

After T2 gates and clean exact tested source, run exactly once, without precreating producer leaf. TESTED_SOURCE_SHA is actual clean worktree HEAD. Use extra optional retained path only when exact original verified. Record actual invocation.

```bash
rtk proxy bash -c 'cd "$1"; umask 077; export PYTHONPATH="$1/src:$1"; if "$2" scripts/qualify_issue80_final.py --root "$1" --commit "$3" --owner-root "$4" --registry "$5" --output-dir "$6" >"$7" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$TESTED_SOURCE_SHA" "$OWNER" "$REGISTRY" "$SCRATCH_ROOT/private/final" "$SCRATCH_ROOT/private/final.log"
```

Use the same command with --retained-contract in the inner argument list if exact path known. No restart after any scored dispatch. If unambiguous predispatch integration defect, fix within authority, preserve failed attempt and use fresh leaf. A script exit zero is not semantic acceptance. Inspect all outputs, actual activation, missing controls, and hard bounds. Local agent reports exact artifacts, not final semantic judgment.

## T4 — Criterion evidence, privacy and publication

Done: criterion-complete public screened packet and necessary private attachment, including negative/blocked cases, exact execution identities; branch readback. Central judges actual selected and emitted English against independently frozen authored references, not model's comparative decision or agent semantic verdict. C1–C7 gates:

| Criterion | Required artifact / command or observation | Identity/comparison / privacy |
|---|---|---|
| C1 admission | T1 Git object/ref/origin, source tree and runtime import/version receipt, actual owner before/after | Exact prior/target/main/tested; public safe identity, private path details |
| C2 engineering | T2 complete required static/test/profile logs, exit/count, source diff if any | Exact tested source; screened public summary, necessary logs private |
| C3 route/guards | Focused provider/mode/pressure/line tests, Studio child route, replay/disabled/guard tests | Candidate default vs opt-ins; existing #78/M13; public test receipts |
| C4 semantic benefit | Frozen cases/rubrics, exact requests/terminal responses, actual selected contracts, comparison and delivered physical files | Controlled paired source-relative obligations, compact vs off and source-first vs compact; private |
| C5 native transfer/reuse/advisory | Constructed media/probe/PCM/frame commitments, native original ASR/MT and preparation/ownership, exact real observed receipts/actual cache hits, matched selected/delivered arms; retained original and render | Actual media and owner/receipt identity; conditional vs automatic distinct; private |
| C6 physical pressure/resource/integrity | Actual before/after line and pressure deliveries, selected text/ownership/timing, preview activation, all attempts/intent/terminal/release and resume, actual aggregate work/native time | M14 same text/times/ASS, M15 post-M13 ordinary vs candidate, M16 protected; private originals and public aggregate |
| C7 publication | Manifest, private archive byte/hash/member verification, exact evidence-only readback, canonical friction ledger | Tested source vs evidence child, public safe |

Frozen decision rule: C1/C2/C3 and integrity/resource/publication parts C6/C7 mandatory for promotion. C4 compact eligible for scoped opt-in only if actual selected and delivered material correction on at least one credible positive over off, no known uncontained consequential harm or unsupported specificity on protected/adverse/no-conflict/other positive cases; preserve propositions. Source-first requires actual masking and incremental material benefit over compact, no new harm; no requirement to promote both. Remote context claim requires actual nonredundant nominated association benefit, reject unrelated propagation. Missing native evidence limits applicability claim, not negative evidence. C5 M6 independently requires at least one actual compatible original physical acquisition and identical real collector reuse/no physical reacquisition, unchanged ordinary provenance, no new semantic defect. M7 advisory claims require actual distinct uncovered-caption observation without covered/graphics/contradictory false nomination, no speech truth claim; if native opportunity not exercised, deterministic guard evidence alone not native qualification. M3 fixed prefetch cannot establish automatic selection or marginal automatic discovery. M8 no authority. C6 M14 actual protected break improvement on at least one feasible case, no new protected break where eligible, same normalized words/line count/times and width, identical ASS/ownership; no conflict with M13. M15 actual preview-active eligible positive with material final physical pressure improvement over post-M13 ordinary delivery and independently preserved material propositions, no known consequential harm, no introduced severe pressure on protected or other owners; report preview-ineligible and saturated cases separately. If physical shortening alone, not semantic PASS. M16 no simultaneous/stacking regression. Compare measured work and native time per matched cohort <=1.5x ordinary aggregate for promoted semantic treatments, plus absolute ceilings; if zero baseline no incremental native work allowed for deterministic modes, include all rejected/recovery calls. Controlled and native cohort applicability separate; no forced acceptance from synthetic success or demand to prove general natural superiority for bounded opt-in. Central decides promote/defer/discontinue each option after reading actual evidence. No further campaign for favorable outcome or default change.

Public allowlist only .handoff/issue-80/evidence/slice-3/{checks.json,summary.json,friction.yaml,manifest.json}. Screen for original media/dialogue, prompts, text/encoded traces, credentials, private config/path, source media references and unrelated system logs. Publish scalar counts, hashes, structural statuses, concise blockers, actual identities, test excerpts without private content, resource totals and archive identity only. Private evidence needed for actual adjudication: native plan, references, controlled/retained inputs with actual content, actual request/response/fixture/terminal/intent/log rows, selected contracts, checkpoints, comparison replay, actual delivery SRT/ASS/lineage, provider, runtime and lifecycle receipts, necessary full test logs, failure receipts and any full repair diff. Do not include original user media bytes, model/font files, registry contents, credentials, unrelated raw logs, unnecessary reversible token dumps, symlinks, absolute or traversing archive member paths. Bounded constructed synthetic AV, decoded sample evidence and actual synthetic frames are required to adjudicate construction; include exact regular synthetic files as necessary, excluding font symlink and redundant intermediate mux segments. Actual vision requests contain private images: never publish publicly. Retain original bytes locally and provide necessary private exact content; if redaction, original SHA/size and precise projection scope, do not claim projection byte identity. If private trace unsafe to share, block criterion; no fabricated equivalence. Use existing trusted tar/Python stdlib packaging as prior slice1. Create separate fresh SHARE_ROOT (mkdir mode 700 inside scratch), copy only explicit screened needed regular files there, generate manifest.json listing relative path, SHA256, byte count, source and criterion. Exclude manifest from self-hash. Verify all members and exact hashes after archive build; archive outside input tree.

```bash
rtk proxy bash -c 'cd "$1"; tar -czf "$2" --files-from="$3"' _ "$SHARE_ROOT" "$SCRATCH_ROOT/issue80-s3-private.tar.gz" "$PRIVATE_ALLOWLIST"
rtk proxy tar -tzf "$SCRATCH_ROOT/issue80-s3-private.tar.gz"
rtk proxy sha256sum "$SCRATCH_ROOT/issue80-s3-private.tar.gz"
rtk proxy wc -c "$SCRATCH_ROOT/issue80-s3-private.tar.gz"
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
