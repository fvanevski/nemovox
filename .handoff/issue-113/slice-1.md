# Issue #113, slice 1: editorial product engineering and host qualification

Authority: #113, parent #112, AGENTS.md; accepted main 40b305b51c8b5fbac7102e677ebcb83995ee3bd1; reused draft PR #110 on issue/106. Central implementation commit 0e22d73988720aa05a904e5dfa351bb8312e47ea plus this instruction commit. Use the exact final staged SHA, tree and blob identities from kickoff. #114 and all other roadmap work excluded. High-risk shared contracts. Prior #106 B1/B4 evidence is immutable historical evidence; the old B4 supplement helper is superseded and must not be executed. Prior B4 preparation had zero independent semantic families; earlier 3/4 controlled editorial result remains non-pass. Do not convert extraction evidence into semantic acceptance.

## Authority and role
LOCAL_AGENT_PRIMARY=build; preferred Codex CLI (Antigravity interchangeable).
Handing this contract to the agent is the operator's explicit authorization for every objective and bounded mutation it declares. Do not request redundant confirmation. Central owns architecture, implementation, semantic decisions and independent review.

SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=allowed (issue/106 only)
EVIDENCE_ROOT=.handoff/issue-113/evidence/slice-1/
EVIDENCE_PACKET_REQUIRED=yes

Authorized mutable surfaces: isolated candidate worktree's staged #113 implementation, tests and helper only for mechanical fixes and unambiguous in-scope integration repairs that follow directly from the staged design and existing asserted behavior; private campaign scratch and the named public evidence root; existing issue/106 branch only. Routine path/shell/quoting/environment/dependency errors may be corrected within the isolated execution environment without changing production services, shared environment, credentials or model configuration. Host interface adaptations are permitted only where the intended behavior is already fixed by staged design and tests. No new feature implementation, public API/schema or semantic change, changed expectations, weakened tests, changed admission, coverage or receipt rules. Record complete diff and reason for every deviation; escalate source-authority conflicts, branch movement, semantic defects/decisions, unsafe/out-of-scope mutation and credential exposure with exact failure, file/line, reproduction and root-cause hypothesis. Stop that line, continue independent safe evidence. Fix, rerun, continue within this envelope rather than handing back routine defects. At most one consolidated nonforce in-scope source-fix commit if needed; exact parent/new head and remote readback, affected validation restart; never force, reset, rebase or bypass permissions. One evidence-only commit. No additional PR, merge, close, deployment, retirement of user data, model downloads, live service changes, unrelated cleanup, or application/assessment inference. MODEL_REQUESTS=0, INPUT_TOKENS=0, OUTPUT_TOKENS=0, MODEL_WALL_SECONDS=0, ASR_ACQUISITIONS=0. Deterministic synthetic test transports do not acquire models. Do not start even a small real native smoke. Native semantic/cost execution needs separate Central preflight and user approval.

## T1 exact source and isolated host
In actual launch cwd /workspace/nvidia-transcribe, verify git remote get-url origin and git status --short; never mutate the operator checkout. Use native commands with actual tool workdir; no OpenCode guard presumed. GitHub remote must be fvanevski/nemovox. Bind STAGED_SHA, STAGED_TREE, INSTRUCTION_BLOB, HELPER_BLOB exactly from kickoff, then in owner cwd:
    git fetch --no-tags origin refs/heads/issue/106
    git rev-parse FETCH_HEAD
    git cat-file -t "$STAGED_SHA"
    git rev-parse "$STAGED_SHA^{tree}"
    git rev-parse "$STAGED_SHA:.handoff/issue-113/slice-1.md"
    git rev-parse "$STAGED_SHA:.handoff/issue-113/retained_admission.py"
    git ls-remote --exit-code origin refs/heads/main refs/heads/issue/106
Require exact identity matches and main 40b305b51c8b5fbac7102e677ebcb83995ee3bd1; STALE if not. Read AGENTS and this instruction fully. Use Bash, persist variables or rebind each call:
    umask 077
    SCRATCH_ROOT=$(mktemp -d /workspace/nemovox-113-s1.XXXXXXXX)
    mkdir "$SCRATCH_ROOT/evidence"
    TARGET_WORKTREE="$SCRATCH_ROOT/candidate"
    git worktree add --detach "$TARGET_WORKTREE" "$STAGED_SHA"
    PY=/workspace/nvidia-transcribe/.venv-studio/bin/python
    test -x "$PY" || PY=/workspace/nvidia-transcribe/.venv/bin/python
    test -x "$PY"
Candidate cwd: git rev-parse HEAD; git status --short; "$PY" --version; ffmpeg -version; ffprobe -version. Then:
    PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" -c 'from pathlib import Path; import nvidia_transcribe.embedded_source as e; assert Path(e.__file__).resolve().is_relative_to(Path.cwd()/"src")'
    PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" -c 'from pathlib import Path; p=Path(".handoff/issue-113/retained_admission.py"); compile(p.read_bytes(),str(p),"exec")'
Use fresh scratch roots, no recursive cleanup. Host environment mismatch is BLOCKED, not license to install new models or modify system services. Preserve prior owner checkout status and original input hashes.

## T2 focused host validation
Central has staged real pipeline/CLI/Studio regression tests. Exact-head GitHub Actions Deterministic verification is the broad deterministic authority; Central adjudicates its receipt. Do not repeat the full suite locally. Host FFmpeg and actual installed Python are different execution boundary; run these focused host tests once:
    PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest -q -m "not gpu" tests/test_embedded_text.py tests/test_embedded_source.py
Record actual command/exit/full count and sanitized bounded failure details. Confirm no ASR/review acquisition, actual SRT+ASS content for both ordinary and overlapping supported cues, retained identity and no inference on rerender, failure before publication and unchanged audio-first behavior where covered. Do not fabricate release proof from synthetic receipts. If a focused test fails, distinguish host/tool issue, mechanical/in-scope integration repair or semantic Central blocker. Report native resource release as unqualified until separately authorized real execution. CI tests include Studio/API/TypeScript and unchanged specialist/native tests. If CI is pending, complete independent host evidence; do not claim PASS for pending CI. If CI fails, no acceptance; mechanically or unambiguously repair in-scope integration defects as authorized, but do not create a semantic remediation campaign. Central may reuse its evidence from unchanged source tree and exact provenance; an evidence-only commit still receives ordinary exact-head CI.

## T3 actual retained track qualification (no inference)
Use existing B1/B4 input map if retained; otherwise recover paths from original authenticated job/export records or existing private B1 inventory. Owner StudioConfig.from_env job root default /workspace/nvidia-transcribe/outputs/studio/jobs, honor actual effective NEMOVOX_STUDIO_JOBS. At most existing 60 known job directories/contract paths, no broad scan or new media. Join the four fixed B1 hashes, not filenames or candidate outputs. The historical family03 job ID is recorded in B1 observations; no need to reproduce private identifiers publicly. Preserve original media and contracts. Private input JSON $SCRATCH_ROOT/inputs.json maps only the four retained-family IDs to actual media paths (string values). Omit unavailable families, do not substitute. Helper constants bind the frozen selected tracks and the three negative controls from B1/B4. Read helper fully. Candidate cwd:
    PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" .handoff/issue-113/retained_admission.py --inputs "$SCRATCH_ROOT/inputs.json" --output "$SCRATCH_ROOT/evidence/real-media.json"
Output leaf must not exist. Capture actual producer exit and private stderr. The helper independently acquires real packet observations, validates source/owner/unknown-speaker authority, compares historical packet and receipt commitments, and verifies negative reasons and unchanged media. This is not translation or ASR execution evidence. Keep private paths and raw receipts private; no logs containing media names or source text publicly.

## T4 prospective semantic and cost preflight
Use T3 admitted records, existing frozen B1/B4 provenance and original independently supported evidence only. Family03 exposed diagnostic only; family29 is not independent without documented prior exposure and independently supported source-first keys. Alternate script tracks are correlated, not independent. Do not invent keys, replace missing families, run an assessor/model, or grade based on candidate English. Preserve the prior 3/4 failure and its ambiguous destination terminology; define exposed diagnostic remediation separately. For future native execution, freeze exact eligible owner population, source cue IDs/timing/digests, selected MT primary/conditional fallback roles and effective model settings, maximum one required primary request per cue and one conditional fallback per failed eligible cue, no ASR/review. Actual request/token/wall-time admission must be enforceable and separately approved by user before inference; do not extrapolate made-up per-cue token counts. Freeze novel independent keys and assessability prior to output; zero independently assessable units stays UNQUALIFIED, not PASS. Independent protected key criteria: no material meaning regression, no unsupported invented speaker/speech coverage, actual delivered ownership in both formats, no hidden dropped supported overlap, no unapproved model work, verified lifecycle release. Exposed key corrections are diagnostic, not independent generalization. Use only existing retained records and read-only config inventory (no secrets). Report concrete population and observed historical usage bounds if available, not invented estimates. No new live campaign or architecture. Central will finalize numerical budgets/acceptance and request separate authorization if evidence is sufficient.

## Required evidence matrix and handback
T1 source/runtime -> admission.json -> fetch/ref/tree/blob, imports/compile, native versions, actual environment -> kickoff and exact source SHA -> public screened.
T2 host deterministic -> host-tests.json -> exact command/exit/count and scoped failure assertions -> final tested source, actual FFmpeg/Python -> public screened; full raw logs stay private.
T3 real media -> real-media.json -> helper actual output, identity/cue/negative commitments -> B4/B1 frozen controls and production candidate -> public screened.
T4 preparation -> cohort-freeze.json -> eligible/unknown/excluded denominators, prior exposure, source-first key provenance or explicit absent, prospective request population, historical usage and missing enforceable budget controls -> before any model calls -> public aggregates only; private source-first keys if necessary.
Preservation -> preservation.json -> owner status/ref before/after, input hashes, scratch isolation, actual zero application/assessment model calls and no host service change -> public screened.
All -> friction.yaml and manifest.json -> actual exits, tested SHA/tree, named artifacts, bytes/SHA256, completeness, omissions -> public screened. Manifest excludes itself. Required evidence root .handoff/issue-113/evidence/slice-1/; exact seven files only: admission.json, host-tests.json, real-media.json, cohort-freeze.json, preservation.json, friction.yaml, manifest.json. If a required artifact is unavailable, record reason and missing status in manifest, do not fabricate it. Preserve separate initial and rerun logs after any bounded authorized repair.

No raw subtitle/dialogue, source/reference English, media names or paths, request/response/reasoning traces, credentials, reversible payloads or private identifiers in public files. Review all nested values. Private archive only if genuinely necessary to transmit missing required private evidence to Central: minimal sanitized rooted tar.gz (0600), regular named members only, manifest excludes itself; return archive SHA256/bytes/manifest hash and exact attach action. No full raw media or redundant archive; keep originals host-private. If independent keys absent, record unavailable; no archive of absent evidence. Do not copy public packet into private archive.

Before any permitted nonforce commit/push, verify exact current parent and remote main/branch, diff full scoped paths and git diff --check. For evidence commit verify git diff --cached --name-only allowlist, git diff --cached --check, no other changes and exact tested parent; one commit and git push origin HEAD:refs/heads/issue/106; verify git ls-remote and fetch exact commit/tree/path inventory. STALE if ref moved; do not blindly retry ambiguous push. If remote write denied, return screened packet privately, no bypass. Handback: actual harness, role, launch/session cwd, source SHA/tree/blob, per-task PASS/FAIL/BLOCKED and exit/count, CI state not conflated, original/current source, authorized repairs, full diffs/reasons and exact changed paths, preservation, remote commit and manifest, EVIDENCE_PACKET_REQUIRED=yes, TESTED_SOURCE_SHA, GITHUB_EVIDENCE_ROOT/COMMIT, EVIDENCE_REQUIRED_ARTIFACTS/INCLUDED_ARTIFACTS/MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK/INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED; archive status/path/SHA256/bytes/manifest hash if required; REQUIRED_OPERATOR_ACTION=NONE unless a specific real blocker. Return no merge/promotion recommendation. Engineering proof does not equal native semantic qualification or issue closure.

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

Empty:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

Return friction independently of substantive results.
