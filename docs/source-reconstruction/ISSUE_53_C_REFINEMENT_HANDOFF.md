# Issue #53 C refinement and conditional consolidation-path qualification

Governing AGENTS.md, #51, #53 and Central C adjudication 7335271062. Accepted
main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc, prior C
86f7cae576256bc5aa2f75fc03b315ddef7f1a1a. Exact successor SHA/tree/blob are
in the kickoff. Central authored all production/test/evaluation changes.
One private qualification, no remote mutation or owner deployment.

## 1. Hypotheses and scope

H1: preserving per-constituent and relation assessment before categorical
selection enables recognition of a new modality/role/condition/polarity
loss that an aggregate preference may discount. The deterministic guard
only enforces consistency with the model's own structured verdicts; it is
not independent source evidence or a correctness guarantee. H2: a focused
proposal instruction can improve actual participant continuity and preserve
speculative/conditional scope without increasing mandatory inference.
Explicit dependency status distinguishes coupled allocations from independent
clauses in evidence. All nominated pairs remain atomic for selection, a
deliberately conservative choice in this experiment; evaluate lost isolated
gains as well as unsafe admission. No hybrid, no unadjudicated partial
selection, no new acoustic/speaker/source admission or terminology campaign.

## 2. Host setup and deterministic qualification

Use Build or equivalent authorized host supervisor. Launch from owner
/workspace/nvidia-transcribe. For Codex RTK-enforcing hooks use rtk proxy
for the FIRST host commands and subsequent exact identity/native execution.
Keep JSON stdout apart from advisory stderr. Use separate simple commands,
not nested shell quoting. Bash time -p is a shell keyword; do not assume
/usr/bin/time or rtk proxy command -v time exists. Studio job history records
use state, not status; authenticate actual endpoint and full job coverage.

Authenticate origin, clean tracked owner state, main, existing branch and
jobs. Use umask 077 and mktemp -d under owner outputs for a private root;
candidate worktree must initially be absent. Fetch first, verify FETCH_HEAD,
commit/tree and then materialize detached worktree. No reset/stash/clean or
overwrite of unexplained data. Example native shapes (prefix rtk proxy when
required; collect complete raw outputs and actual exit codes):
    git -C "$OWNER" -c fetch.prune=false fetch --no-tags origin refs/heads/issue/53
    git -C "$OWNER" rev-parse FETCH_HEAD
    git -C "$OWNER" cat-file -t "$SHA"
    git -C "$OWNER" rev-parse "$SHA^{tree}"
    git -C "$OWNER" worktree add --detach "$CANDIDATE" "$SHA"

From candidate, actual owner .venv/bin/python and PYTHONPATH=src:. Authenticate
package/module/script imports. Read current AGENTS and entire net delta,
including review_execution, connected_units, translation_review and fixtures.
Run (prefix appropriate actual harness routing):
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs tests/test_review_passages.py tests/test_connected_units.py tests/test_recording_review.py tests/test_comparator_ownership_experiment.py tests/test_deferred_review.py tests/test_source_recovery.py tests/test_offline_rerender.py
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs -m "not gpu"
    env PYTHONPATH=src:. "$PY" -m compileall -q src scripts
    git diff --check 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc HEAD

Applicable separate Studio suite only if not already included. No test-count
target or rerun for cosmetics. Expected coverage: old singleton and Riva
schemas, C nomination and no display authority, actual assessed response
shape, raw choice and effective veto, atomic rollback, unaffected owner,
malformed/duplicate records, rehashed tamper, current continuation and
scoped policy invalidation, physical output and actual serializer/novel
fixture ownership. A substantive failure stops affected inference; preserve
all safe independent evidence. No production/test/schema modification.

## 3. Freeze exact retained and novel controlled inputs

Private prior C archive:
    /workspace/nvidia-transcribe/outputs/issue53-c.J32bb8FS/nemovox-issue53-c-private.tar.gz
    size 4202433
    SHA256 904765fda8ddfff8471d80f6ee9bac1d0a28f493204cdf9dc01c61bbb4e2b68d
    frozen.json SHA256 6d8aa95ea093ad19868e81d23bfe196c08b1722472a1c6483cba95ef62f6e275

Authenticate exact whole archive, manifest, checksums and safe regular members.
If relocated locate by identity; no replacement or acquisition. Staged
runner reads only exact selected generation-side members, verifies actual
C HTTP entities against normalized persisted requests and replays the
unchanged nomination. It freezes all cases and exact actual inputs.
No agent-authored cohort, prompt, model outputs or answer keys. Run:
    env PYTHONPATH=src:. "$PY" -m scripts.qualify_passage_assessment freeze --expected-commit "$SHA" --archive "$ARCHIVE" --output "$OUT/frozen.json"

Capture real freeze SHA256 and verify before inference. Freeze includes:
- Four historical C fixed comparison requests (indices 0,2,4,7), old actual
  outcomes, exact new prompt/schema only. Do not rerun old C baseline.
- Two novel constructed fixed-control batches (French and Mandarin),
  four complete two-row allocations each. Both C-format and assessed
  arms, same exact source/primary/proposal. Expected choices are sealed
  in evaluator data only and NEVER put in generation requests.
- Two retained C candidate proposal failures (0,4) rerun current ordinary
  native review with actual prior checkpoint seeded; verify unchanged old
  record and new affected policy record, exact declared proposal delta.
- Three natural new-in-this-experiment cohorts (DotSR 56–57, BotG 37–38
  and 55–56); paired accepted baseline without new passage nominations
  versus successor. These are development-exposed recordings, not
  independent recordings. One separate novel French synthetic paired
  proposal-stage specimen, not real Riva or audio evidence.

Before inference independently assess the natural source and primary, and
fixed exact alternatives; record uncertainty and material expectations.
Do not read destination reference subtitles, use case answer keys in
inference or inspect candidate results then change the cohorts. Novel
constructed controls are deliberate challenges, not population evidence.

## 4. Execute one sealed matched campaign

Authenticate actual owner reviewer resource, model and glossary fingerprint
against retained report, existing lifecycle config, unit, admission,
cooperative lock and listener state. Use actual NEMOVOX_LIFECYCLE_CONFIG,
model-resources and offline environment where applicable. No GPU eviction,
parallel reviewer, extra download, dependency upgrade, Studio restart or
new acquisition. Use normal managed lifecycle. Capture native timing,
actual request budgets and raw HTTP usage, keep private.

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_passage_assessment run --expected-commit "$SHA" --frozen "$OUT/frozen.json" --freeze-sha256 "$FREEZE_SHA" --model-resources "$RESOURCES" --output "$OUT/matched"

Optional --review-resource and --glossary only if actual authenticated
configuration requires them. 8 fixed comparison calls + 10 end-to-end
arms with ordinary one proposal and conditional comparison each (up to 28
initial calls). Existing bounded recovery permitted in actual reviewer;
fixed tests are single diagnostic calls, not production recovery. Preserve
failed outputs/attempts. Runner records append-only outcomes, exact wire,
actual mapped fixed alternatives (diagnostic, not physical output), actual
end-to-end checkpoints, selections, continuation, SRT/ASS and initial
request deltas. Baseline ablation is evaluation-only. No retry for favorable
semantics; do not rerun completed inference after evidence helper failure.
If some safe case fails, finish independent cases unless the failure
indicates common structural/authority/lifecycle danger. If resource safety
fails, stop and preserve evidence. Local agent can repair deterministic
readback/packaging helpers or launch shapes, not changed semantic inputs,
model policy, acceptance, source or tests. Return exact repair diff and
actual executed-source identity. Use separate actual stage budgets:
proposals 2048, comparator 1024, cap 8192, actual reasoning effort xhigh.
Record any discrepancy, cache and server/native control token distinction.

## 5. Criterion-specific adjudication evidence

Fixed historical: preserve C dependent-allocation and meal-reference gains,
reject the material speculative-to-asserted tradeoff; tracking subject
remains ambiguous, distinguish new error vs preexisting deficient primary.
Do not require pretending a fully correct alternative exists. Show exactly
what the assessment detects, explicit reported choice, effective guard
selection, and whether it was independently justified. Novel fixed controls:
require correct proposal selection on supported dependent and independent
positive controls; reject the polarity, modality, agency and conditional
loss-for-gain tradeoffs and the semantic tie. All eight candidate fixed
choices and underlying assessment correctness are required evidence;
a mechanically vetoed incorrect reported choice is different from correct
independent semantic judgment. A model which mislabels a material loss as
preserved has not been repaired by the guard. No forced hybrid; document
opportunity cost of rejecting a pair that could benefit from a later
explicitly adjudicated alternative. Record dependency classification
accuracy separately (actual coupling versus discourse context).

End-to-end: actual new proposals and exact selected allocations, not just
fixed comparisons. Preserve original source/primary/timing/speaker and
#52 exact ownership; no cross-block transfer, missing/new proposition,
unsupported identity, automatic turn/source promotion, repeated dialogue or
physical display redistribution. Require supported material gains on more
than one representative case relative to accepted baseline, preserve
supported C benefits and no material new regression. Natural improvement
from better participant/condition/modality or lexical/quantity preservation
must be distinguished from shared baseline repair and stylistic changes.
Novel synthetic is not an independent natural recording. Report any
remaining source ambiguity or model-reported assessment unsupported by
source. Prior fixed C successes and fresh novel outcomes are separate
evidence strata. All actual native selected passage allocations must have
consistent receipt, no mandatory extra inference, zero-call current resume
and byte-stable offline rendering. Existing ordinary/old Riva cases and
#52 selection remain unchanged except where the new passage actually applies.

Cost: retain existing aggregate provisional <=10% cache-inclusive input
and <=25% output/elapsed absent material benefit and Central adjudication.
Report separately matched fixed historical replay vs prior C wire, novel
fixed C-format vs assessed, retained end-to-end vs prior C and new
end-to-end vs accepted baseline. Also combined comparable totals without
double-counting historical evidence. Short constructed control schema cost
is diagnostic, not population-level production cost; do not silently waive
bounds or claim speed from cold/cache differences. Record actual provider
usage, native thinking/control, number of calls and bounded recovery,
managed acquisition/release and wall time. No new inference just for cost.

## 6. Conditional ordinary changed-path exercise (D readiness)

To avoid another host round trip, after the matched campaign, if all hard
structural criteria and eight novel candidate fixed choice controls pass,
historical dependency/lexical gains are preserved and mixed modality
allocation rejected, and preliminary natural assessment has no demonstrated
new material loss, execute ONE short ordinary CLI job if a suitable existing
local media input is available. This is a readiness exercise, not local
semantic promotion or #51 final gate. If criteria fail, input unavailable,
or resource safety uncertain, return NOT_RUN/BLOCKED with exact reason.
Do not ask Central mid-campaign or search/download new media just to fill
the gate. Choose a distinct natural recording, ideally unexposed, from
existing authorized local evaluation materials, approximately 45–90s
(maximum 120s), authenticate content SHA, actual language, duration and
exposure before recognition, without inspecting future outputs/reference.
An existing short recording is preferable; no full-episode run. One
bounded private source/MT acquisition allowed ONLY for this conditional
exercise. No new adaptive acoustic/visual or recovery acquisition; the
normal source/MT/review/renderer path is exercised with source-quality
and review-evidence off to isolate the change. Record this limited mode;
do not claim full default adaptive or Studio job acceptance. If input
contains no eligible assessed passage, report path UNPROVEN, do not choose
a different clip or force candidates. Preserve original media, source,
primary, job and unrelated services. Authenticate actual MOSS/Riva worker
imports/config/model identities and distribution origins; avoid ignored
metadata leakage and do not regenerate metadata or bypass identity guards.

From candidate, actual owner interpreter, lifecycle and resource config:
    env PYTHONPATH=src:. NEMOVOX_LIFECYCLE_CONFIG="$LIFECYCLE" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m nvidia_transcribe.cli generate-subtitles "$CLIP" --source-language "$LANG" --output-dir "$JOB" --source-quality off --refinement off --translator riva --translation-review balanced --review-evidence off --formats srt,ass --episode-stem qualification --model-resources "$RESOURCES"

JOB initially absent. No --fresh flags. Capture actual resource usage and
new checkpoint/selected contract/source/MT and output lineage. Run read-only
staged inspector:
    env PYTHONPATH=src:. "$PY" -m scripts.qualify_passage_assessment inspect-job --expected-commit "$SHA" --job "$JOB" --output "$OUT/smoke-first.json"

Require ordinary source/MT/review completed, actual assessed path executed
and source/primary/allocation/physical evidence. Once completed, invoke
identical CLI command once, require zero new inference (actual native
worker/provider and review counters, not a claim from elapsed time),
current checkpoint/source/primary/selected hash stability. Then rerender:
    env PYTHONPATH=src:. NEMOVOX_LIFECYCLE_CONFIG="$LIFECYCLE" "$PY" -m nvidia_transcribe.cli generate-subtitles --re-render --output-dir "$JOB" --episode-stem qualification --formats srt,ass --model-resources "$RESOURCES"

Use inspector after resume and rerender with separate output filenames.
Require SRT/ASS physical bytes, selected source/MT/text and lineage stable
and no new model calls. Resume/rerender per-run telemetry may differ from
first pass, distinguish from selected artifact stability. A rerender
retains previous review report rather than a new per-run api_calls field;
use actual native runtime/provider evidence for zero calls. Preserve
failed/partial results; no repeated input or fresh-flag rescue. This single
exercise can supply D changed-path evidence if Central later accepts
semantics. Full independent workflow acceptance remains #51.

## 7. Evidence and handback

Return one private mode-0600 tar.gz under private root or owner outputs/
handbacks. Safe unique relative regular members, allowlist, manifest sizes/
digests, SHA256SUMS covering manifest+payload, verify member safety, all
checksums, manifest and gzip. Exclude full media, weights, credentials, raw
environment and unrelated logs; reference old archives by exact digest
instead of duplicating. Include new freeze, per-case observations and
independent assessments, actual wire raw requests/responses and normalized
receipts, exact selected alternatives and mapping/veto, selected contracts,
physical files/lineage and continuation, all failures and helper diffs,
full CPU/static/identity/logs, cost by stratum, lifecycle/host proof, optional
ordinary path inputs identity/actual outputs/continuation. Include enough
actual private source/alternatives and context to independently adjudicate,
not just summaries. Keep generation answer keys separate from actual
inference input. For each owned decision and complete allocation record:
source/primary/proposal and evidence identity, independent assessment before
reported reasons where practical, reported thinking and explicit intended
choice or unknown, categorical reported choice, each structured assessment,
independent assessment agreement, actual effective choice and veto,
ownership, selected text/rollback, term admission, physical lineage where
exercised, materiality/first failure boundary/competing explanations.
For fixed diagnostic selection mark physical delivery not exercised.
No infer unreported intention. No destination reference until generation
sealed, then only separate post hoc witness evaluation. Central owns
implementation/mechanism/direction and final promotion disposition.

Return exact candidate/remote/main/owner identities, import and branch
cleanliness, reviewer returned to expected state, listener and original
lock identity, Studio invocation/PID/health/job history and unrelated
workload preservation. Do not delete lock inode or stop another service.
No owner checkout promotion, push, PR, merge or issue closure.

Canonical friction template: see prior C handoff exact block (unchanged
contract, reproduce in handback, not prose summary):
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

Empty ledger: encountered no, events [], omitted_sensitive_values no and
COMMANDS_MATCH_HANDOFF yes (actual values). Return exact path, size,
SHA256/member count and criterion outcomes PASS/FAIL/BLOCKED/UNPROVEN/
NOT_RUN, including semantic Central adjudication required. No further
unapproved research; finish safe independent work without interposed
handoff. Central reviews private packet before any promotion PR.
