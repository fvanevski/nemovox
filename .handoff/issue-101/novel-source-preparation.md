# Issue #101 — bounded novel source preparation

The prior admission archive establishes 0/3 prepared families and six
screened unused parents. Original archive 10095 B SHA256
cbd67cafc02c5c1cf4c648f12c693af4f0792d8b5a9b00d8f6f9d4c87733e44d;
manifest 3560ee7dfeb6f112cfe88dc693a52447f615380f1268706c2a2ecf32ff14ea10.
The source-only preparation is proposed, not authorized until explicit
operator approval. The original blocked plan remains immutable.

The fixed prior rank over full family/parent digests selects, in order,
parent-zh-01, parent-ja-01, parent-fr-01. All three were screened absent
from the 59 media and 33 family exclusions. No outcome-dependent
substitution or reserve-parent activation. One 90s requested window
200..290s per parent, using its exact original audio container index
2, 1, 2 respectively. French is dubbed audio; do not infer spoken
language caption support from a French audio tag. Preserve original
media; CPU stream copy to isolated clip, original stream identity,
actual output duration 45..120s, requested offset not measured PTS.
Use clip audio ordinal 0 after mapping, not original container index.

Why direct stage preparation: ordinary public CLI review-off deliberately
disables joint MT hypotheses. Use actual MOSS and specialist MT stage
functions with connected_hypotheses=True, then disabled review and the
canonical CPU presentation/render functions. This is an authenticated
pre-review stage-local input, not a full production public-job provenance
witness. No review, Qwen4, model-mediated visual/acoustic acquisition,
source recovery, new models, whole-episode inference or model downloads.
CPU grayscale sampling only, existing ordinary presentation contract.
Canonical source/MT admissions, actual MT receipts and source ownership
must pass. Do not claim an acoustic ground truth or literal caption
presence from grayscale observations.

## Finite proposed budget

Exactly 3 source clips (270s requested, <=360s actual), <=3 MOSS recording
requests (4096 output cap per clip, aggregate 12288), <=3 primary specialist
batches and <=3 canonical fallback batches ONLY on a failed required
primary row. <=80 native rows per clip, <=120 primary rows incl optional
nonoverlapping connected hypotheses, <=720 total row-attempt reservations
including fallback; no rerun of failed/unknown worker or new clip.
30 minutes admission window for dispatching any new stage; record elapsed
and stop before next dispatch after limit. Already admitted owned worker
must finish or reach its canonical timeout/cleanup; this is NOT a hard
30-minute cancellation deadline. MOSS canonical subprocess timeout 3600s;
specialist owned unit runtime max and wait 18000s; never kill/replay an
ambiguous job to enforce the shorter campaign admission boundary.
All three parents and clips preflight before first inference. Actual
canonical resource/lifecycle admission, exact registry and worker
bindings, positive owned release, no unrelated eviction or reconfiguration.
Preserve partial/negative results. No new attempts to fill missing strata.
No semantic review spending until Central assesses the source-only key
and separately authorizes the prospective integrated budget.

## Host execution after explicit approval and exact-head Verify

Reuse original private scratch root from accepted admission handback.
Do not overwrite the old plan or inventory. Create a clean detached
worktree for the new exact TARGET inside a fresh private root:
    umask 077
    OWNER=/workspace/nvidia-transcribe
    PY="$OWNER/.venv/bin/python"
    RUN=$(mktemp -d /workspace/nemovox-101-source.XXXXXXXX)
    cd "$OWNER"
    git fetch origin main issue/101
    git worktree add --detach "$RUN/candidate" "$TARGET"
    cd "$RUN/candidate"
    export PYTHONPATH="$PWD/src:$PWD"
    export PYTHONDONTWRITEBYTECODE=1

ADMISSION_ROOT is the prior accepted scratch root. Use actual original
archive, raw shortlist and exposure files there; do not transfer parent
paths or labels publicly. Construct "$RUN/mapping.json" from the exact
raw shortlist, containing ONLY the three selected slot IDs mapped to
objects {"path": "<original absolute media path>", "source_family":
"<original consistent family identifier used for its SHA256>"}.
This is mechanical host mapping, not case selection. Producer authenticates
archive, raw inputs, full parent hashes, family identifiers, stream mapping
and windows. If mismatch, stop before inference. Do not invent a label.
REGISTRY is actual owner configured resource path; preserve owner config
and lifecycle environment. Authenticate idle Studio, owner lock/journal,
no selected listener 18082, available VRAM, worker assets, resource and
source identity; capture private pre/post evidence using identical scope.
Run once:
    "$PY" -m scripts.prepare_issue101_novel --commit "$TARGET" --archive "$ADMISSION_ROOT/nemovox-101-novel-admission.tar.gz" --raw-shortlist "$ADMISSION_ROOT/unused_parent_shortlist.private.json" --exposure "$ADMISSION_ROOT/exposure_inventory.json" --mapping "$RUN/mapping.json" --registry "$REGISTRY" --output "$RUN/prepared" --confirm-source-preparation

The producer calls the existing cohort admission and freezes plan and
source-only projection after successful preparation. No live qualification
run subcommand. Return prepared or partial/blocked outcome; if a source
defect or unsafe state occurs, retain receipts and stop. Routine host path
mechanics only, no source/test edits, no GitHub push or production mutation.

## Required evidence and delivery

Source identity: exact branch/head/tree, producer/contract blobs, current
trusted Verify, owner interpreter and candidate module imports; command
and actual exit. Novelty: original admission archive commitments, exact
selected slot/full parent/family digests, original stream metadata,
clip-intent, actual clip probe and lineage, measured media/audio digest,
requested vs actual duration, no parent mutation. Native source: MOSS
manifest, recording and generation commitments, exact resource/runtime
and token capacity, source rows/ownership, actual native invocation and
terminal evidence. MT: all batch intents/terminal receipts, original
checkpoint, actual per-owner receipts and connected group admission,
resource binding, known/unknown work and release. Preserve full raw
originals host-private; source-only projection contains actual native
source and context, not generated candidate English or reference keys.
Return screened source/MT admission projections and exact raw hashes;
if a necessary source/MT receipt cannot be transferred safely, state
missing criterion and retain for bounded review. No raw candidate output,
media, audio, frames, model weights, secrets, raw environment or private
absolute paths in transferred packet. Preserve originals and map each
projection to exact raw commitment. CPU presentation/physical baseline:
observation commitment and actual sampled status, render metadata and
artifact commitments; no semantic assessment of MT for cohort selection.
Final admission: inventory/plan commitments and source-only.json; complete
selected owner membership and source-only context, all failures retained.
Host preservation: actual pre/post owner, Studio, registry/config,
lifecycle/journal/listener, GPU/owned-unit observations and release;
distinguish native attempt reservations from settled terminals. No
fabricated release from successful file creation. Private archive
nemovox-101-source-preparation-evidence.tar.gz, mode 0600, complete
allowlisted regular payload manifest (path, bytes, sha256, criterion,
privacy/limitations), archive readback and external SHA256. No remote
evidence publication. No new review, merge, deployment, closure.

COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
For any event use the full GHDEV-10 template: scenario, requested_shape,
effective_shape, rewrite_provenance, event_kind, execution_effect,
correction_or_annotation, replacement_shape, recipe_reference,
resource_reference, contract_conflict, durable_gap_candidate.
