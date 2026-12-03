# Issue 56 / A — Offline residual attribution and intervention selection

Status: Central-authored diagnostic, not production implementation. The only
authorized experimental branch is issue/56, based on retained main
9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc, tree
3c849dea217b79a909170b3cd569a3090cbf87a2. Read issue #56, AGENTS.md, and #51
final acceptance comment 7366696516. #53/#54 remain NONPROMOTE. This is one
consolidated offline campaign, not a renewed #51 gate or model-quality trial.
Central owns later semantic hypothesis selection, intervention code and promotion.

## 1. Admission and private preparation

Build / equivalent Codex host executor. Use owner /workspace/nvidia-transcribe,
verify origin, tracked status and current main, fetch issue/56 with
git fetch --no-tags origin refs/heads/issue/56, prove FETCH_HEAD equals the
exact staging SHA in kickoff, then create a detached isolated worktree at that
commit. No change to the owner checkout. Use native Git/raw exact output;
use RTK proxy only if required by the actual harness. Verify complete delta from
base contains only this script, its focused tests and this handoff; no src,
config, validation-authority, or deployed changes. Authenticate installed owner
interpreter and actual imported candidate modules, record resource configuration
identity (hash/sanitized roles), current service and accepted deployment identity
read-only. No service start/restart, model call, GPU acquisition, network
provider, new media or reference-derived generation. No requirement for an idle
GPU for offline work. If deployment drift is found, label it; do not repair it
or represent retained observations as current-host proof.

Create private run root via umask 077; mktemp -d under owner outputs (outside
the isolated source tree, owner-only). Never publish private evidence in GitHub.
Locate original #51 accepted archives by exact digest, not assumed filenames:
original c187355427adabe6b1581db002f6325ea58d09b8c86a6da6eabd8c539ee8adde,
supplement c606d39da9b3c39b72a7371d4d50a8e6802c422a568f6e9903ba8453a73f81af.
Verify whole archive and existing outer manifest/checksums (the already
adjudicated auxiliary self-hash entries are not outer checksums). Do not read
historical contained NInfer trace or restore logging. A and C were independent
at #51 admission, B was exposed; ALL are development-exposed for #56, no
independent holdout claim. The previous A/B/C counts 55/44/49 and 109 decoded
comparison verdicts are reconciliation aids, not an imposed success target.

Map the original selected completed contract and matching ORIGINAL v5
checkpoint for each A/B/C from the authenticated archive member listing.
Do not pick A continuation/offline merely because it is newer. Verify against
original run phase receipts and parent/recording identity. Construct private
plan.json exactly:
{
  "A": {
    "contract":{"archive":"original","member":"<actual tar member>","sha256":"<member bytes digest>"},
    "checkpoint":{"archive":"original","member":"<actual tar member>","sha256":"<member bytes digest>"},
    "recording_sha256":"<actual selected contract source.content_sha256>"
  },
  "B": {"contract":{...},"checkpoint":{...},"recording_sha256":"..."},
  "C": {"contract":{...},"checkpoint":{...},"recording_sha256":"..."}
}
Use original or supplement as applicable to actual authenticated member identity.
Record mapping basis, exact hashes, exposure and run identity before executing.
Do not substitute similar artifacts or invent missing originals. If one case is unavailable, preserve failure and report usable evidence for
others; use {"unavailable":"<brief factual reason>"} as that case specification.
The script reports a blocked case and continues. If an archive is missing,
pass its intended absent path; available authenticated cases still project,
with a nonzero overall exit. Do not generate replacement media/jobs or hunt
unrelated output trees.

## 2. Deterministic execution

From the isolated candidate root, with actual owner orchestration interpreter
PY (resolve current repository interpreter, normally owner .venv/bin/python):
    env PYTHONPATH=src:. "$PY" -m pytest -q tests/test_issue56_inventory.py
    env PYTHONPATH=src:. "$PY" -m compileall -q scripts/evaluate_issue56_inventory.py tests/test_issue56_inventory.py
    git diff --check 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc HEAD
    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_issue56_inventory --original "$ORIGINAL" --supplement "$SUPPLEMENT" --plan "$RUN/plan.json" --plan-sha256 "$PLAN_SHA" --output-dir "$RUN/inventory" --expected-commit "$STAGE_SHA"

Use actual command exit status, stdout/stderr and elapsed time. Test only
the diagnostic changed surface; no duplicate accepted production CPU/Studio
suite, frontend build, live jobs or old experimental runs. Preserve first
failure. A binding error is not license to weaken the exact production
comparison_ownership / keyed_decisions or source/primary/entry checks.
A case-level failure leaves other cases available; investigate exact inputs
and native artifacts, repair only plan selection/path binding when a proven
mapping error, keep original plan and failure, use fresh output directory and
new plan hash. No semantic source changes. If a real diagnostic bug or unknown
schema appears, return a small exact reproducer and available unmodified
originals to Central in this same handback. No mandatory repeated campaigns.

## 3. One opportunity inventory, not automatic semantic grading

The tool separates original decisions/diagnostics from a source/alternative
worksheet. It does not establish linguistic adequacy, actual audio truth or
delivery correctness. All source occurrences, final comparator ownership
(including unchanged atomic members), unsuccessful/recovery request records,
selected outputs and raw retained diagnostics are preserved. Distinguish
decoded verdict slots, final bound verdicts and occurrence counts; never
treat counts of corrected/rejected as quality scores. The worksheet does not
contain selected English/reason, but prior exposure prevents a blinded
independence claim. Inspect canonical source and surrounding dialogue before
the original model reason where practicable.

Provide a concise private evidence index (not a new general research
report) linking A/B/C original source, raw ASR/manifest, canonical-source,
primary/selected, actual retained checkpoint, SRT/ASS plus lineage and
post-freeze reference disagreement, acquisition and usage/cost receipts.
Return the originals necessary for Central to independently adjudicate; use
already authenticated original member bytes, not reconstructed copies posing
as originals. For delivery, bind actual SRT/ASS/lineage owners; reuse #51's
independent physical replay, spot-check any material residual. Do not rerun
renderer. Include source evidence only to explain actual uncertainties; do
not equate a detector, reference subtitle or model rationale with acoustic truth.

Use the existing #51 adjudication anchors B 00002/00005/00018/00023/00027/00028
and C 00021/00039/00043 as diagnostic prompts, not gold labels. Inspect A
actual atomic owners (positive and mixed/uncertain controls) and ordinary
unchanged/correct and adverse examples across all recordings. Preserve all
148 rows and complete fixed alternatives for Central review. Supply an
optional concise source-backed annotation of obvious contrasts/unknowns
with exact IDs; do not manufacture comprehensive semantic grades. No new
independent assessor, external calls or inference. Central will independently
assess material source meaning, both alternatives, then actual choices.

For each supported material distinction (role, polarity, condition, modality,
quantity, lexical sense, referent, chronology or other), distinguish:
- source/occurrence uncertainty vs interpretation of established source;
- adequate primary / proposal / both / neither / indeterminate, assessed on
  full atomic owner rather than constituent cherry-picking;
- alternative-specific evidence applicable vs present-but-irrelevant vs
  unavailable vs insufficient, independent support vs same-family observation;
- correct choice vs inadequate candidate vs wrong choice vs permitted mixed
  allocation missing vs guard/rollback vs delivery; first demonstrated
  failure, contributing boundaries and uncertainty. No inference from a
  missing field that the phenomenon is absent.
- material positive, negative, genuine ambiguous or unresolved control;
  source-based semantic witness, not exact-English gold.
- actual observed prior call/attempt, input/cache/uncached/output token,
  reasoning/native/server/client/wall and evidence-acquisition costs if
  retained. Record unknowns rather than zero; never multiply request-level
  usage by member count. No new performance or population claim.

Select only a few relevant explanatory #53/#54 witnesses from prior
adjudications, with exact artifact/recording/request IDs and original
exposure. No exhaustive prior archive replay. Useful historical controls:
explicit complete mixture with both endpoints inadequate, wrong alternative
assessment object, source-first propagation, selective lexical evidence.
Keep separate from A/B/C denominators. Include original bounded witness if
already accessible, otherwise cite adjudication and label original absent.

## 4. Handback and stop

Central receives a single private owner-only tar.gz (0600) from a private
0700 directory, transferred as a private ChatGPT upload, not a GitHub commit
or public link. Include plan, inventory/worksheet for every available case,
original selected/checkpoint files, bounded source/physical/reference
evaluation originals/receipts and index described above, actual logs/exit
statuses, source/ref/tree/import/runtime admission, exposure mapping and
limitations, optional annotations, original failures, before/after tracked
status and unchanged deployment/readback. Exclude full media/WAV, weights,
credentials, host-private backups, historical raw token trace, unrelated
logs and environment dumps. Inspect all members for private secrets; if
necessary withhold affected original and record exact digest/omission instead
of silently editing it. Create manifest with path/size/SHA256 for every payload,
then checksums including manifest but excluding the checksum file itself.
Verify archive independently before returning; no symlinks or unsafe paths.
Return exact private path, archive SHA256, size, manifest SHA256, member count,
case counts and status. Preserve prior archives, never overwrite them.

Use direct conversational handback with COMMAND_SHAPE_FRICTION:
count; for each material event phase, tool/workdir, requested_shape,
effective_shape, rewrite_provenance, event_kind, execution_effect, native
diagnostic, recovery and result; none explicitly if zero. Include any guard
rejection even if recovered. No bypass or permission changes.

Allowed autonomous recovery: locating known archives, correcting provably
wrong path/member/plan bindings, choosing authenticated existing interpreter,
private scratch, routine mechanical command correction, preserving and
packaging partial evidence. No source edits, remote writes, publication,
production service/config change, installs or model downloads. Report
READY_FOR_CENTRAL_ADJUDICATION / PARTIAL / BLOCKED / STALE. No automatic
promotion decision, no PR and no issue closure. Central uses the fixed
inventory and original evidence to choose one proportionate B/C intervention
(or reasoned deferral), predeclare competing controls and budgets, and stage
its implementation on this same branch. A does not need to prove an
improvement that has not yet been tested.
