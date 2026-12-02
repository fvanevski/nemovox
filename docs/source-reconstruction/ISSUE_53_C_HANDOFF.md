# Issue #53 C — Connected interpretation and local allocation qualification

Governing AGENTS.md, #51, #53 and Central A+B adjudication comment 7334128397.
Accepted main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc. Historical A+B
d4bac9df6cf12fcbdd8f19bebc1cb0090ee9c642 retired clean-forward in
b2ee0fc1261d824f2b5fe5b4e59486c4257490f4 (exact accepted main tree).
The kickoff supplies the final staged SHA/tree, private cohort plan and authority.
Do not reinstate A+B code, alter source admission or introduce speaker reconstruction.
One coherent host campaign, no PR, owner deployment, or remote mutation.

## 1. Agent-owned setup and verification

Run from /workspace/nvidia-transcribe with Build or equivalent authorized
host supervisor. Use actual native Git/process/service authority. Where Codex
PreToolUse requires RTK, prefix the very first host reads with rtk proxy, e.g.
rtk proxy git -C /workspace/nvidia-transcribe status --porcelain=v1.
Capture exact stdout/stderr separately (GitHub JSON is not stderr). Verify
origin and owner HEAD/branch/status, fresh remote main and issue/53. Use
attempt-unique private root (umask 077, mktemp -d under owner outputs), candidate
worktree absent before creation. Fetch remote selector first, then prove
FETCH_HEAD == kickoff SHA, commit/tree, then create detached worktree under
private root. Never clean, stash, reset, overwrite owner state or delete
prior artifacts to recover a collision. Use owner .venv/bin/python and
candidate cwd/PYTHONPATH=src:. Recheck actual package/module/script import
paths, owner deployment, service/lock/listener and active jobs. No dependency
installation or generated metadata regeneration. Authenticate actual reviewer
resource and lifecycle config. Current MOSS worker metadata is not evidence
of historical compatibility; no MOSS worker is required.

Example native shapes (prefix rtk proxy under the required harness; actual
status/output captured for each):
    git -C "$OWNER" -c fetch.prune=false fetch --no-tags origin refs/heads/issue/53
    git -C "$OWNER" rev-parse FETCH_HEAD
    git -C "$OWNER" cat-file -t "$SHA"
    git -C "$OWNER" rev-parse "$SHA^{tree}"
    git -C "$OWNER" worktree add --detach "$CANDIDATE" "$SHA"

From CANDIDATE, with PY=/workspace/nvidia-transcribe/.venv/bin/python:

    env PYTHONPATH=src:. "$PY" -m pytest -q -rs tests/test_review_passages.py tests/test_connected_units.py tests/test_recording_review.py tests/test_comparator_ownership_experiment.py tests/test_deferred_review.py tests/test_source_recovery.py tests/test_offline_rerender.py
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs -m "not gpu"
    env PYTHONPATH=src:. "$PY" -m compileall -q src scripts
    git diff --check 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc HEAD

Run actual applicable Studio tests if not covered by full non-GPU suite; no
duplicate suite just for a target count. Preserve raw exit receipts; tests
must not be weakened. New regression covers all retained protected
boundaries, old joint candidate priority, actual native request/atomic
selection, rollback, tampered rehashed receipts, no-candidate cache, physical
separate delivery and ordinary public pipeline with deterministic injected
worker responses. Fixtures do not establish live semantic utility. If a
substantive test fails, retain it and finish independent deterministic intake
and analysis; do not start affected live inference unless safe semantics and
hard structural gates are proven. No local production-source remediation.

## 2. Frozen retained inputs and cohort

Use the accepted private A+B handback archive
nemovox-issue53-ab-private.tar.gz, 2181983 bytes, SHA256
38fc0c46fbbbef0a549129f4f3dffbf5ae2b61a7192146189734d4707a1c7604.
Actual host path supplied in kickoff. Authenticate bytes and safe inventory,
manifest/checksums; no extract-all or reference material in generation.
Runner reads only the two exact authenticated intake members, removes
historical experimental acoustic catalog/derived summary (not canonical
evidence), validates the immutable source/MT and reproduces production
nomination across the whole retained recording. No ASR, diarization, Riva,
visual/acoustic acquisition or actual media processing. Prior original
crop/canonical replay accepted; no repeated recovery campaign. Source
evidence and opening hallucination/arrival abstentions remain unchanged.

The kickoff provides exact private predeclared plan JSON. Write it without
changes to OUT/plan.json. Do not choose cases after seeing model output.
The runner also supplies a novel original French text fixture with a
fragmented negative dependency, complete same-voice propositions and
distinct-turn exchange, labeled synthetic (not an independent recording,
not actual Riva evidence). Two real recordings remain development-exposed;
novel held-out natural qualification belongs to final consolidation/#51.

    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_review_passages freeze --expected-commit "$SHA" --archive "$ARCHIVE" --plan "$OUT/plan.json" --output "$OUT/frozen.json"

Capture actual freeze SHA256 (sha256sum or hashlib.file_digest). Expected
retained boundary matrix: DotSR 307, 42 punctuation-only, 29 disjoint
nominations; BotG 139, 14 punctuation-only, 11 disjoint nominations. These
are geometric/eligibility results, not verified clause continuations.
Report all exclusions and displaced boundaries, estimated full-recording
batch-packing change (not actual elapsed or token measurements). Inspect
source/primary meaning for the frozen target cases before output where
practical, do not use destination references, model judgments or a
case-specific answer key in generation. If an expected identity/eligibility
differs, fail closed with diagnostic rather than adjust predicates.

## 3. Matched native review and delivery

Admit the existing managed translation_review resource and actual lifecycle
config, matching retained fingerprint, model and glossary. Use actual
NEMOVOX_LIFECYCLE_CONFIG and model-resources config; no secret dumps, no
parallel service, no restart of Studio or external GPU workloads. Confirm
owned resource availability and cooperative lock, preserve existing lock
inode and service behavior. No new downloads or model installation.

    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_review_passages run --expected-commit "$SHA" --frozen "$OUT/frozen.json" --freeze-sha256 "$FREEZE_SHA" --model-resources "$RESOURCES" --output "$OUT/matched"

Optional --review-resource and --glossary only if authenticated current
settings require them. Normal lifecycle environment inherited; offline
flags where applicable. Eight paired cohorts maximum, 16 arms; one normal
proposal and conditional comparator each, ordinary bounded recovery only.
Runner alternates arm order, seals actual HTTP request/response entities
without credentials/headers, checks exact initial prompt/schema delta,
preserves actual checkpoint and selected contracts, verifies current
zero-call resume and real CPU SRT/ASS reproduction. Baseline omits only new
review-only nomination and associated conditional guidance (evaluation
ablation, no production switch); comparison inputs may differ because
actual proposals and atomic ownership differ. No extra Riva or acquisition.
Unselected full-recording context remains primary MT; full CPU render
does not imply full-recording inference. Review budget actual transmitted
2048 for proposal, 1024 for comparator at retained settings; distinguish
from configured max completion, reasoning/control and cache tokens.
Preserve all attempts/retries and errors, no stochastic replay. If a helper
fails after inference, diagnose the saved evidence offline, never repeat
the calls. Runner continues independent safe cases on bounded structural
failures; stop on lifecycle/resource safety failure. No new model call just
to fill diagnostic fields. No mandatory acoustic refinement: A+B did not
establish novel discriminating content; preserve its prior negative result.

## 4. Acceptance and decision-level evidence

Required structural: exact source/primary and canonical occurrence/speaker/
interval ownership unchanged; no new lexical insertion, turn merge, display
grouping/redistribution for review-only nomination; complete #52 keyed
atomic allocation, actual proposal/comparison binding and rollback; no
cross-block transfer or duplicate meaning; no mandatory additional model
stage; intact no-candidate behavior and old connected/Riva path; current
review checkpoint continuation and physical delivery. Confirm at least one
actual candidate atomic comparison or report this live criterion unproven.
Physical output must be actually emitted, not just overflow/unrenderable
lineage. Preserve all differences including valid ordinary splitting;
never treat shared semantic unit ID as display merge permission.

Material utility: compare each independent source construction and adjacent
exchange to baseline/candidate actual proposals and selections, not English
fluency or number of edits. Look for supported omitted participant,
benefactive/grammatical agency, question/vocative, conditional scope, explicit
quantity, chronology and complete independent propositions. Negative control
must not trade a valid neighbor for an unrelated improvement, couple genuine
separate turns or introduce fabricated content. Assess the synthetic
negative construction and role controls without treating the fixture as
population evidence. Source uncertainty remains unresolved when supported
only by ambiguous text. No acoustic same-turn proof is claimed. Mark
positive/negative/ambiguous/unknown and earliest actual failure stage;
separate candidate adequacy, comparator decision and downstream application.
Require supported material gain on more than one representative case and
no material new regression for retaining the new mechanism. A tie, model
ability on a synthetic fixture, or more nominations is not material success.
Cost aggregate provisional <=10% cache-inclusive prompt increase and <=25%
output/elapsed absent material benefit and Central adjudication; report
actual stage budgets, native/control reasoning, prompt cache, actual calls,
recovery, tokens, cold/cache/elapsed effects and hypothetical full batching
displacement. No generalization or speed claim from exposed samples.

For every owned decision/atomic allocation retain original source/evidence/
context, alternatives, exact request/schema/response IDs, independent
source assessment (before reasoning when practical), provider-reported
reasoning and explicit intention or unknown, categorical choice/rationale,
agreement/disagreement/not-assessable, mapping, actual selection/veto/
rollback, derived terms and physical lineage. Do not infer unreported
intention or silently repair outputs. Preserve original data and derived
judgments separately. Reference-assisted post hoc assessment may occur
only after actual generation sealed, no reference in inference. Include
an opportunity/limitations table for separate-turn and residual acoustic
uncertainty; no local substantive design.

## 5. Handback and bounded authority

Return one private mode-0600 tar.gz under OWNER/outputs/handbacks or private
campaign root. Safe unique regular-file members only, relative allowlisted
paths, complete manifest of size/digest and SHA256SUMS covering manifest
and payloads, verify all checksums/member safety/gzip. Exclude full media,
weights, credentials, raw environments, unrelated logs and backups.
Reference accepted A+B archive by digest, include frozen plan, eligibility
matrix and exact required selected source/MT context, all actual wire/
checkpoints/reports/physical output/resume/cost and decision assessments,
source/import/delta and all native test/static receipts, source/primary
invariants and actual prior/post lifecycle/Studio/owner/remote proof.
Return exact archive path, size, SHA256, member count and per-criterion
PASS/FAIL/BLOCKED/UNPROVEN. Central will consume via private chat upload,
not GitHub. Current live ordinary full CLI/Studio acceptance from fresh
representative input is required at consolidation/promotion (D); do not
repeat full episode recognition/translation to establish C stage utility.
No local promotion or issue closure.

Allowed: routine isolated setup, actual path/resource discovery, bounded
mechanical command recovery, offline verifier/packaging correction preserving
frozen data, acceptance, experiment and production source. Preserve actual
failure, distinct execution identity and exact scratch diff. Substantive
code/test/policy failures are Central work; return all useful partial evidence.
No thresholds, prompt changes, semantic workarounds, model substitution,
freshness forcing, source correction, global label remap, new pipeline,
dependency install, remote mutation, owner deployment or PR.

Return canonical COMMAND_SHAPE_FRICTION for nonempty events:
    COMMAND_SHAPE_FRICTION:
      encountered=<yes|no>
      events:
        - scenario=<bounded scenario>
          requested_shape=<sanitized submitted shape>
          effective_shape=<actual shape|same-as-requested|unknown>
          rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
          event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
          execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
          correction_or_annotation=<decisive diagnostic>
          replacement_shape=<corrected shape|none>
          recipe_reference=<GHDEV-10 recipe|none>
          resource_reference=<resource|none>
          contract_conflict=<yes|no|uncertain>
          durable_gap_candidate=<yes|no|uncertain>
      omitted_sensitive_values=<yes|no>
    COMMANDS_MATCH_HANDOFF=<yes|no>

Empty ledger:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

At completion authenticate exact current branch and main, tracked cleanliness,
owner unchanged, reviewer released, listener closed if initially closed,
same lock identity, Studio PID/invocation/health and no unrelated impact.
No branch push. Return actual evidence and Central-adjudication-required.
