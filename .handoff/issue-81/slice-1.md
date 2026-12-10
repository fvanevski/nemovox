# Issue #81 first evidence-dependent slice: pre-MT caption probe

## Boundary and authority

Central source audit at main 70e8387c740d637087a8520e2104c2af38210986 identified that
presentation geometry is not OCR, current visual acquisition is occurrence-targeted
after specialist MT, and existing source recovery admission uses independent
acoustic support. This staged diagnostic exercises actual owned caption acquisition
on fixed native-independent windows and projects candidate/lead-in/alternative
hypotheses without introducing any production behavior. It does not qualify #81
or authorize caption-based source rewriting. Decision boundary: observed literal
coverage/temporal association, novelty vs existing occurrence, and whether the
existing retained acoustic observations cover those candidates. Central decides
how to extend canonical nominations, admission and downstream receipt binding
after inspecting the private original evidence. No new production path or PR.
No new acoustic, ASR, MT, review or model downloads in this slice. The new
acoustic call ceiling is zero. Exact normalized literal equality is a routing
hint only; substring matches must not suppress polarity alternatives.

Repository: fvanevski/nemovox; branch issue/81; parent roadmap #80.
Launch directory /workspace/nvidia-transcribe, Codex CLI, build-equivalent task
intent. Handing this contract to the agent authorizes all expressly declared
steps, including bounded vision inference and evidence publication; no additional
confirmation for those steps. The agent does not choose admission semantics,
modify production behavior or develop new components.

SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed (only staged diagnostic/test mechanical or unambiguous host-interface repair)
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-81/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
REMOTE_UPDATE=allowed (bounded source/evidence only)
INDEPENDENT_PR_REVIEW=forbidden
Merge, close, PR creation, deployment, production configuration, service eviction,
shared branch reset/rebase, force pushes, unknown-attempt replay and new models forbidden.

## T1 — exact candidate and private inputs

From launch directory check origin via native git; require canonical repository.
Use the kickoff's full commit/tree and instruction blob, not this file's parent.
Fetch only the branch: git fetch origin refs/heads/issue/81
Then git rev-parse FETCH_HEAD; compare exact SHA, git cat-file -t SHA,
git rev-parse SHA^{tree}, git rev-parse SHA:.handoff/issue-81/slice-1.md.
Stop STALE on mismatch. Establish fresh private scratch via
umask 077; mktemp -d /tmp/nemovox-81.XXXXXXXX
and a detached worktree under its candidate child via
git worktree add --detach "$SCRATCH_ROOT/candidate" SHA.
Do not change owner checkout. Use actual absolute paths in commands in fresh shells.
Create scratch/evidence with mkdir (do not pre-create probe output leaf).
Verify candidate git status --short and interpreter/import identity:
from candidate root, PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv/bin/python
-c 'from pathlib import Path; import nvidia_transcribe, scripts.probe_source_captions as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(p.__file__).resolve().is_relative_to(root/"scripts")'
Use owner orchestration interpreter only if it exists and passes identity; otherwise
use verified repository Studio interpreter /workspace/nvidia-transcribe/.venv-studio/bin/python
with same imports. No installation into external env or model changes.
Use native git, ffprobe, Python and original receipts; Serena/GitNexus only
for a specific cross-reference question, Probe supplemental only; no RTK output
compression on exact evidence.

Recover exact paired audit archive hash
de5742707f60e728b89739dc918b79bde0a3b6807f7f339c2595f96145202a62;
manifest b82a0c8336a533950981045c804469ed001ad44e566db1db98838b423741c9e9.
Authenticate existing archive/member integrity and actual original media/native
recording contract paths from receipts; no raw media in evidence archive. Preserve
the earlier 170-occurrence comparison and failed/deferred acoustic nominations.
Freeze exposed windows (up to six, <=12 s each): cover the missing short response
and lead-in, homophone/polarity, positive correction and graphics/music controls
from the existing audit when actual witness times are available. No guessing.
No reference text/expected answer in model prompts. If absent, return explicit
missingness. No new ASR to recreate native baseline.

Admit at most two additional already available original retained native recordings:
one independently unexposed candidate expected to have source captions, one
independently unexposed expected no-caption (video preferred; audio-only useful
separate control). Use only preexisting native contracts and media. At most eight
specifically identified candidates per class, no broad search/download, choose
ascending full media SHA among eligible originals, no target-English outcome
selection. Exclude all known prior exposed parent identities and derived crops.
Record exposure-search scope and provenance; unknown exposure is not novel.
If either novel role is unavailable proceed with other admitted inputs and record
BLOCKED for missing novelty; never substitute after outcomes. All selection occurs
before any new call. Private inventory JSON schema:
{"schema":"nemovox-81-caption-probe/v1","exposure_inventory_complete":true,
 "exposed_parent_sha256":["actual full digest(s)"],"items":[
 {"role":"exposed","lineage":"original_recording","media":"actual absolute path",
  "media_sha256":"full SHA256","parent_media_sha256":"same original SHA256",
  "contract":"actual native recording.contract.json absolute path",
  "contract_sha256":"full SHA256","exposed_windows":[[actual_start,actual_end]]},
 {"role":"novel_caption","lineage":"original_recording","exposure_attested":true,
  "media":"actual absolute path","media_sha256":"full SHA256","parent_media_sha256":"same",
  "contract":"actual native contract path","contract_sha256":"full SHA256"}]}
Optional novel_no_caption has same fields as novel_caption, with distinct original.
The attestation is host evidence, not proof by a boolean alone. Do not mark true
without independent lineage and documented exposure search.

Resolve effective owned registry (explicit NEMOVOX_MODEL_RESOURCES or admitted
owner configs/model-resources.local.json); do not print secret config. No .env
needed unless actual canonical invocation requires it. If required, source
verified owner .env in child Bash with set -a/. file/set +a, then reassert
SCRATCH_ROOT, candidate, registry and PYTHONPATH. Record registry SHA256.
From candidate root use actual interpreter path chosen above (PY below):
PYTHONPATH=src:. "$PY" -m pytest -q tests/test_probe_source_captions.py
PYTHONPATH=src:. "$PY" -m compileall -q scripts/probe_source_captions.py tests/test_probe_source_captions.py
git diff --check
Central owns repository-final Verify; don't duplicate a valid trusted receipt.

## T2 — freeze then acquire and reconcile hypotheses

From candidate root:
PYTHONPATH=src:. "$PY" -m scripts.probe_source_captions prepare --inventory "$SCRATCH_ROOT/inventory.json" --registry "$REGISTRY" --plan "$SCRATCH_ROOT/plan.json"
sha256sum "$SCRATCH_ROOT/plan.json"
Before dispatch record actual plan digest, input hashes, windows, exclusions,
ffprobe stream metadata (only index, codec_type, codec_name, language tag),
GPU admission snapshot via nvidia-smi, owned runtime/resource bindings, and
remaining bounds. Do not infer absent dialogue from absent subtitle track,
graphics, unknown or sparse empty samples. No broad frame scan.
PYTHONPATH=src:. "$PY" -m scripts.probe_source_captions run --plan "$SCRATCH_ROOT/plan.json" --plan-sha256 "$PLAN_SHA" --registry "$REGISTRY" --output "$SCRATCH_ROOT/probe"
Use the admitted owned Qwen4 native Messages path only. 14 physical vision
calls total, six requested seeks each; native wall <900s, work <450000
uncached-prompt+output tokens, elapsed <1800s admission, 180s client timeout.
Record overshoot at completed attempt; stop before next dispatch. No retries,
replay, service evictions, alternate endpoint, or substitute model. A failed or
unknown native attempt terminates new work; preserve journal and partial
receipts. Do not rerun with a new output root. Continue offline independent
analysis of already completed observations. Audio-only inputs must have zero
vision calls. Observation failure/uncertainty is not evidence of absence.

Compare actual literal observations against immutable native ledger and the
paired audit's existing acoustic crops/deferred nominations. Use original
source recovery binding and windows/case observations only when their recording
identity, parent PCM, crop sample coordinates and case receipt digests can be
authenticated; record exact original files/hashes. For each projected candidate
record whether prior acoustic crop fully covers observed seeks, overlapping but
not fully covered, not acquired, or unknown; retain actual independent and MOSS
crop hypotheses where available. Separate disagreement, lead-in, distinct
concurrent speech and unknown ownership. Do not turn caption dwell into a
speech interval, label a model hypothesis truth or author source changes.
No scored treatment or same-model self-grade. Central independently inspects
blinded bounded source-relative evidence. New independent acoustic acquisition,
canonical source admission, MT alternative handling and delivery are NOT_RUN
for this slice; their prospective design depends on these observations.
Stop when frozen inventory and available probe evidence are delivered, not on
finding a favorable caption. No resampling.

## T3 — evidence delivery and preservation

Required matrix:
- D1 input/cohort admission -> frozen inventory, plan and SHA256, original
  lineage/exposure proof and exclusions -> prepare exit, immutable native/media
  hashes, actual stream metadata -> same source and parent, pre-outcome -> private.
- D2 acquisition -> all per-call intents, terminal/failure response/receipts,
  per-window observations and lifecycle/cost -> run exit, actual request/log
  correlation and identity -> frozen plan, owned resource, actual calls and bounds
  -> private raw; screened counts/typed outcome public-safe.
- D3 reconciliation -> each projection plus original native excerpts, nearby
  occurrence IDs/seek offsets, retained prior acoustic case receipts and
  coverage/missingness -> deterministic producer plus source-relative comparison
  -> no claimed speech truth or canonical changes, no duplicate acquisition
  assumed -> private.
- D4 preservation -> pre/post SHA256 native contract/media/registry and candidate
  tree/clean status, owned lifecycle/release proof, no ASR/MT/review calls,
  focused test receipts -> exact executing commit and actual owned lifecycle
  -> screened summary plus private raw.
- D5 novel availability and limitations -> inventory exclusions, failure ledger,
  all deferred or missing input roles, no reruns -> frozen input scope -> private
  identities, public-safe counts only.
Supporting: sampled picture geometry, GPU device-level snapshot; neither proves
dialogue nor actual resource ownership.

Keep raw dialogue, paths, media, screenshots, native responses and host logs
private. Archive only bounded private JSON/report/receipt/excerpt artifacts needed
for Central inspection; no full media/audio, weights, secrets, unrelated logs.
Manifest lists relative path, bytes, sha256 for every member other than manifest
itself. Seal tar.gz and return path, byte count, SHA256 and manifest SHA256;
operator attaches archive in conversation. No raw private evidence in GitHub.
Publish only screened summary.json, checks.json, friction.yaml, manifest.json
under .handoff/issue-81/evidence/slice-1, with counts, outcomes, exact source
SHA/tree, source diff or none, private archive hash (no absolute paths), missingness
and zero canonical changes. No dialogue, actual media hashes or host paths.
Verify all staged paths, exact remote parent (git ls-remote origin refs/heads/issue/81),
one non-force commit for allowed mechanical fixes (only the two staged diagnostic
and test files; never change expected values, tests' meaning or limits), and one
evidence-only commit. If repair needed inspect full diff, rerun focused checks
then commit, check parent and non-force push; read back ref and restart admission
at new SHA before inference. After inference no source edit without Central
adjudication. Evidence commit does not relabel original execution identity.
Read back remote branch and exact evidence blobs. Any head movement STALE.
If publication blocked preserve private screened packet, no new PR or force.
Return actual role, full source SHA/tree, branch/PR, each D1-D5 PASS/FAIL/BLOCKED,
per-command exit, cost, result, deviations with complete diff and reason, commit
parent/readback, packet paths/hashes, private archive identity, cleanup, residuals.
Escalate semantic changes, test weakening, scope/authority conflicts, secrets,
unsafe mutation or resource admission failure; continue independent safe work.
Do not ask operator to reauthorize declared steps.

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

Empty form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
