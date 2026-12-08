# Issue #68 slice 1 — offline native prefix diagnosis and experiment admission

Authority: #68, #64 amended NInfer target, #67 closed final acceptance, #65 closed. Base 054831f4610cd2080c4039530d3658fab74537a9/tree a6b3167d1a005e085f8a464b84a7d0c89a733604. Kickoff pins the new diagnostic commit/tree/blob; do not use this base as the kickoff head. No production change. Main's #67 ordinary two-request witness (9678 aggregate prompt tokens, zero cache) and four-call engineering witness (zero cache) are scoped observations; #62 Basalt's 38 zero-hit attempts and synthetic capability are historical. A 16384-token example checkpoint interval and <16384 total prompt for the two-request witness suggest insufficient checkpoint geometry *if* effective native semantics/config agree; not proof. Wire JSON puts messages before system/output_config; engine template/schema order is not established by HTTP order. Chronological owner binding and strict selection are fixed.

## Authority
Codex CLI (build-equivalent task intent, not an OpenCode role); launch /workspace/nvidia-transcribe, use ordinary authenticated shell/native Git, not a local-inference harness. SEMANTIC_REMEDIATION=forbidden; MECHANICAL_REMEDIATION=allowed only safe value-preserving normalization of the two new diagnostic/test files; SOURCE_REMOTE_UPDATE=allowed only one consolidated mechanical fix if needed; REMOTE_UPDATE=allowed within these limits; EVIDENCE_REMOTE_UPDATE=allowed (one sanitized evidence-only commit); EVIDENCE_ROOT=.handoff/issue-68/evidence; EVIDENCE_PACKET_REQUIRED=yes. No product edits, schema/test expectation changes, PR, merge, close, deployment, download, service acquisition, cache flush, tuning, GPU inference, endpoint POST, ASR/MT, or new scored execution. No change to existing user jobs/configs/models, other repos/services, or /workspace/pyannote. Local repair of execution paths/config binding is allowed only in scratch and without changing host state. No manual approval needed for read-only host evidence. Missing evidence != failure of cache. Central decides next experiment/implementation. Do not repeat earlier accepted #67 runs.

## T1 — Exact source and private workspace admission
At launch directory authenticate origin as fvanevski/nemovox. Run from owner checkout:
```sh
git remote get-url origin
git status --short
git fetch origin refs/heads/issue/68
git rev-parse FETCH_HEAD
git cat-file -t FETCH_HEAD
git rev-parse 'FETCH_HEAD^{tree}'
git rev-parse 'FETCH_HEAD:.handoff/issue-68/slice-1.md'
```
Match kickoff commit/tree/blob; mismatch STALE, stop branch work. Record owner HEAD and status. Set umask 077. In a single Bash invocation persist actual paths in private receipt:
```sh
OWNER=/workspace/nvidia-transcribe
SCRATCH=$(mktemp -d /tmp/nemovox-68.XXXXXXXX)
CAND="$SCRATCH/candidate"
git -C "$OWNER" worktree add --detach "$CAND" <kickoff-exact-sha>
mkdir "$SCRATCH/evidence"
```
Replace only the kickoff SHA with literal value from first message. Every later shell invocation bind OWNER, SCRATCH, CAND to actual paths; no inherited shell state assumed. Leave producer output leaf absent. Candidate workdir is CAND, export PYTHONPATH="$CAND/src:$CAND"; use "$OWNER/.venv/bin/python". No env sourcing needed for offline script. When inspecting effective service configuration, use read-only allowlisted effective values from actual installed Studio/job environment; never print full env or config. Verify candidate imports:
```sh
"$OWNER/.venv/bin/python" -c 'from pathlib import Path; import nvidia_transcribe, scripts.audit_native_prefix as a; r=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(r/"src"); assert Path(a.__file__).resolve().is_relative_to(r/"scripts")'
"$OWNER/.venv/bin/python" -m py_compile scripts/audit_native_prefix.py tests/test_audit_native_prefix.py
"$OWNER/.venv/bin/python" -m pytest -q tests/test_audit_native_prefix.py
git diff --check
```
Central owns Actions and repository final Verify; do not duplicate whole suite. Central's exact workflow dispatch on the initial diagnostic commit was denied by MCP_GH_ALLOWED_WORKFLOW_DISPATCH_TARGETS, not a CI failure; direct Central checkout unavailable (container cannot resolve github.com). The focused local test is required before interpreting the diagnostic; repository-final CI remains outstanding if a shipping change is warranted. Record exit, exact source and environment. On deterministic defect not mechanical return original output, no source design. Continue independent read-only evidence. No RTK prefix unless live route requires; native Git/commands first, exact raw receipts, no untrusted wrapper. Serena only if needed for symbol navigation, GitNexus only freshness-qualified call graph, Probe only supplement; source is authority.

## T2 — Retained corpus and actual native runtime
Recover already accepted original private #67 engineering output (four physical requests, engineering-summary.json, physical-NN/request.http.json/response.http.json/intent.json/terminal.json, native-requests-private.jsonl), current-main ordinary job checkpoint/terminal/contract, #67 fixed alternatives and cross-stack JA/ZH retained captures, #65 FR/JA and #62 original Basalt request/counters. Use accepted issue comment identities/manifest hashes and actual job registry, bounded inventory of known NemoVox evidence roots, no home sweep. Recover only originals actually retained. Identify producer commit/tree/runtime, request/response/session and chronology, stage, language, owner/atomic counts, modality, retry and missing artifacts; do not reclassify historical Basalt as current NInfer. Retain failures, missing case/label availability and prior acceptance scope. Record all physical attempts from contract translation_review.native_attempts and checkpoint request receipts separately; reconcile distinct IDs, duplicates/gaps and order, do not treat checkpoint-only denominator as total job requests. No dialogue/hidden reasoning or raw payloads on GitHub.

Current host identity read-only: authenticate deployed source/Studio binding, registry roles translation_review and visual_inspection, installed engine/config/pack path and digest via current Qwen4Snapshot.observe(resource) / receipt (no launch). Bind REGISTRY to actual observed effective registry (normally /workspace/nvidia-transcribe/configs/model-resources.local.json), RUNTIME_OUT to absent scratch JSON, and candidate PYTHONPATH. If effective environment or role overrides differ from the selected registry, record exact safe override keys/values and establish binding first, never source unknown shell files or dump service secrets. For matching registry-bound roles execute from CAND:
```sh
REGISTRY="$REGISTRY" RUNTIME_OUT="$RUNTIME_OUT" "$OWNER/.venv/bin/python" - <<'PY'
import json, os, tomllib
from pathlib import Path
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
resources = load_model_resources(os.environ["REGISTRY"], environ={})
review = resources.resolve("translation_review", require_local_paths=True)
vision = resources.resolve("visual_inspection", require_local_paths=True)
if review.adapter != "ninfer_qwen4" or review.fingerprint() != vision.fingerprint():
    raise ValueError("selected_role_binding")
snapshot = Qwen4Snapshot.observe(review)
snapshot.check(source=True)
cache = tomllib.loads(snapshot.config_text).get("context_cache", {})
result = {"runtime": snapshot.receipt(),
          "requested_cache": {k: cache.get(k) for k in
                              ("prefix_reuse", "checkpoint_interval", "host_capacity")}}
os.umask(0o077)
with Path(os.environ["RUNTIME_OUT"]).open("x") as f:
    json.dump(result, f, indent=2, allow_nan=False)
PY
```
This is a registry-only read-only observation, not proof of actual effective service overrides; establish that comparison separately. Use one actual pack hash observation, avoid duplicate hashing solely for reports.  Use candidate imports, actual registry and effective service env; verify no secret values included. Compare retained native runtime receipt hashes before rehashing large pack; hash once when current identity not otherwise established. Inspect /workspace/ninfer-qwen4 (historical locator; validate actual runtime_cwd from registry) current git commit/tree/diff, actual executable association or UNVERIFIED. Read actual Messages parser, template/schema serialization, tokenizer/pack loader, vision placeholders, checkpoint/slot/session cache lookup, insertion, eviction, reset, interleaving, counters and config defaults/precedence. Native source and binary equivalence distinct. Return source path/line/digest and bounded excerpts of nonprivate engine code privately; include observed effective startup settings vs TOML requested (prefix reuse, interval, capacity, slots/concurrency, host capacity, eviction) and native counter definitions. No guessing slot indices or effect from latency. Do not run engine, rebuild, download or invent a tokenizer CLI. If there is an authenticated *existing offline* native pack/template/tokenizer inspection command that does not initialize inference, GPU, endpoint, download or change files, record its exact help/source, identity and invocation; use only for retained inputs if provably safe. Otherwise return UNAVAILABLE plus the exact needed interface/source gap; no generic HF tokenizer proxy. Preserve actual image geometry and special/control token treatment. Do not use schema property order as proxy for engine prefix.

## T3 — Execute offline geometry and reconcile
For each compatible current-schema retained checkpoint, run from candidate root with same PYTHONPATH/interpreter (CP is the exact observed original, OUT unique absent private file):
```sh
"$OWNER/.venv/bin/python" -m scripts.audit_native_prefix --checkpoint "$CP" --output "$OUT"
```
If matching retained raw native log exists add --native-log "$LOG" before --output; never join unmatched sessions. For each original #67 engineering capture root ENG:
```sh
"$OWNER/.venv/bin/python" -m scripts.audit_native_prefix --engineering-dir "$ENG" --native-log "$ENG/native-requests-private.jsonl" --output "$OUT"
```
If log absent omit flag and mark missing. Script measures HTTP field/whole prefix bytes only and validates reconstruction by exact SHA (not a newly serialized equivalent); native raw start/done digest correlation independent. It does not claim completeness of checkpoint records, actual token prefix, timing or slot cache. Compare output to original physical inventory and independently inspect any raw-log mismatch; no rewriting receipts or filling nulls with zero. Checkpoint order is not physical order; pairs only adjacent native IDs in one session/server; record gaps or ID semantics preventing comparison. For earlier incompatible formats use original native receipt projections and historical actual captures, no active compatibility adapter or regeneration. Report prefix bytes, schema property/required order and first divergence *field/type* (no text), actual engine token LCP and checkpoint eligibility only if authenticated offline native input sequence available, else null with precise reason. Report prompt/cached/computed-prefill/output/thinking counts, wall, attempt totals, modality, actual terminal, owned session and startup/release/VRAM evidence; distinguish native vs HTTP/estimated. Compare same-stage vs proposal/comparison and mixed-owner/context, short/long and interleaved cases where retained; no inference to fill holes.

## T4 — Freeze inventory and return decision-grade evidence
Provide reusable private case/request IDs with original hashes, stage and ordered controls, exact messages/schema/alternatives/owner binding/labels location (not raw public), available FR/JA/ZH independent labels and gaps. No new labels based on model self-assessment. Central's prospective protocol skeleton (not execution authority): current NInfer baseline exact comparator, one causal treatment at a time; first cold then warm identical positive, deliberately divergent negative, short and threshold-crossing long geometry, text and visual kept separate, chronological mixed-owner and naturally consecutive same-session sequence plus interleaved sequence only when retained input and native observation justify. No cross-job cache persistence. Compare actual native LCP, eligible checkpoints, cached and computed prefill, physical attempt counts and valid terminal, stage and full sequence wall including startup/release, peak owned VRAM and normal release. Freeze exact candidate/control, actual effective settings, repetition counts and complete case hashes before any scored execution; Central will set material cost bounds and semantic independent controls after T2/T3; no scored execution now. Report earliest demonstrated causal boundary, competing explanations and evidence needed to discriminate, not a tuning recommendation presented as established fact.

## Evidence matrix (R required; S supporting)
- E1 R source/checks.json: T1 exact fetch/commit/tree/blob/import/commands/exits/owner before-after; public-safe subset.
- E2 R inventory.json: actual #62/#65/#67 original hashes, producer/runtime/ordered attempt coverage, stage/owner/modality, missing reasons, prior receipts and independent label availability; private.
- E3 R runtime.json: T2 actual selected roles, engine/config/pack sizes/hashes, source/code/line and tokenizer/cache semantics, requested vs observed startup, binary provenance, unknowns; private, public-safe aggregate separately.
- E4 R geometry/*.json: exact original input and report digests, physical attempt reconciliation, adjacent prefix/field lengths and native log correlation, actual token LCP only from authenticated engine sequence; private. Include complete output for each admitted input and missing-data ledger.
- E5 R cost.json: actual attempt/stage/session/whole-job counts, wall and VRAM/release receipts, counters and coverage; distinguish historical/current and unsupported values, no fabricated zeros; private.
- E6 R protocol-inputs.json: freeze candidate cohort inventory and controls/gaps, causal hypothesis disposition, possible next experiment constraints; private. S source excerpts and prior sanitized summaries.
- E7 R preservation.json: source/owner config/artifact integrity, no GPU inference/network POST, no services/jobs mutation, final remote branch/source, original inputs unchanged, no unresolved new journal; public-safe subset.
- E8 R friction.yaml and manifest.json: exact command/exit/friction and each payload's safe relative path, size, SHA256, criterion and source identity; private full, public-safe subset.

Create public-safe summary/manifest under .handoff/issue-68/evidence only: sanitized numerical aggregate, missing/unknown dispositions, source SHA, test receipt, friction without paths/secret values, private archive digest and coverage. No actual dialogue/schema values, token sequences, original response, raw logs/configs/hidden reasoning, private filenames/paths, user-media identifiers, or payload hashes that identify private dialogue in public. Keep private archive under fresh SCRATCH (mode 0700; files 0600) with complete required projections and bounded original proof needed for independent Central adjudication; no model weights/media/credentials/hidden reasoning; raw original dialogue kept host-private except necessary bounded private evidence explicitly suitable for operator attachment. Preserve original preimages and hash inventory; if raw withheld disclose inspection limitation. Verify unique regular safe relative archive members, no links/traversal, manifest sizes/digests and criterion coverage before returning. Attach private tar.gz to Central, provide path/bytes/SHA256 and manifest hash. Do not publish private archive to GitHub.

If a mechanical fix is needed, inspect complete diff, run cheap gates before commit, one non-force commit only, exact parent and remote preflight, readback; rerun focused checks and bind source-dependent evidence to new SHA. No semantic changes. Evidence-only commit separately: stage only approved evidence paths, git diff --cached --name-status and --check, verify no other staged paths and exact parent; git ls-remote origin refs/heads/issue/68 immediately before git push origin HEAD:refs/heads/issue/68, verify remote equals expected parent, no force/rebase; verify remote exact new SHA and tree/file identity after push. If denied preserve archive and mark publication BLOCKED; if moved STALE. No new PR. Don't alter source to get good output. Return direct conversation summary: execution source SHA/tree, instruction blob, actual harness/version, E1–E8 PASS/FAIL/BLOCKED with evidence paths and gaps, native vs byte vs token conclusions, every deviation/diff and commit/readback, private packet hash/path, final preservation and residuals. DIAGNOSTIC=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE. COMPLETE means required evidence acquired or explicitly bounded unknowns with demonstrated reasons; never means #68 empirical acceptance. Escalate semantic/design decisions, test weakening, unauthorized mutations, drift, secrets, unknown terminal; continue independent safe work. Stop on done or supported blocker; no rerun of scored historical work.

Return canonical friction block (full events, not only unsuccessful):
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
For nonempty ledgers use the full GHDEV-10 template:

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

Also return COMMANDS_MATCH_HANDOFF: "yes" or "no" as observed. Preserve native denials and nonblocking annotations; redact secrets. 
