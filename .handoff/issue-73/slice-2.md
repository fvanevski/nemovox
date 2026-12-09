# Issue #73 slice 2 — consolidated implementation qualification and research execution

## Authority and boundary

Read AGENTS.md, issue #73, and docs/ISSUE_73_NARRATIVE_CONTEXT.md in the exact
kickoff checkout. Central authored the implementation, tests and runners.
This is host-bound execution, evidence and integration qualification, not
delegated development. Antigravity CLI build-equivalent role. Passing the
kickoff to the agent authorizes the bounded operations here, including live
diagnostic inference after the gates below. No merge, PR, deployment, default
activation, independent-quality promotion, issue closure, new model, new
media, general discovery, production config/service modification or source
repair. Semantic and mechanical source remediation forbidden; routine
scratch, shell, argument, path and data projection correction allowed.
SOURCE_REMOTE_UPDATE=forbidden; EVIDENCE_REMOTE_UPDATE=allowed only as below.
No source, test, threshold or assertion edits. Stop affected boundary on a
source defect and return precise failure; continue independent safe work.
No repair of unrelated operator workspace changes or /workspace/pyannote.

Accepted control main a82103d8b38616b556eb6049073f96ccbf55c69c.
Prior evidence 9534f49495582674aff7728a786a71d3bd7755a5 and
b544e4af18e59e7b84689a4092ef5ec33bd79854. Implementation parent of kickoff
db14e4355bc090ac3e34f1c8ed14f76e29c16167. Exact final kickoff SHA/tree/blob
are in the controlling local-agent kickoff. Central exact-target Verify
workflow dispatch was refused by MCP_GH_ALLOWED_WORKFLOW_DISPATCH_TARGETS;
no run was created. Use the unchanged workflow's local verification fallback
below, not a new dispatch or permission change.
Prior corpus and discovery dispositions accepted; do not repeat them.
No primary professional reference or independent human comparative label
admitted. Old v5 and #69 labels are not current labels; no self-grading.
Do not represent diagnostic comparison-only choices as final subtitle output.
Retain unresolved gates and conclude this bounded campaign.

## T1. Exact source, full local Verify fallback and disabled parity

From /workspace/nvidia-transcribe (OWNER), check origin is the named repo,
status and exact HEAD/tree; preserve owner checkout even if dirty. Fetch
the exact working branch and main. Compare origin/issue/73 to kickoff SHA
before creating disposable worktrees. Use immutable object proof, not
branch names alone. Commands below run in bash with explicit variables
set from kickoff; quote every path. Do not delete or reuse a scratch root.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    RUN=$(mktemp -d /workspace/nemovox-73-s2.XXXXXXXX)
    CAND="$RUN/candidate"
    BASE="$RUN/control"
    PY="$OWNER/.venv/bin/python"
    RES="$OWNER/configs/model-resources.local.json"
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$BASE" "$MAIN"
    git -C "$CAND" rev-parse HEAD 'HEAD^{tree}' 'HEAD:.handoff/issue-73/slice-2.md'
    git -C "$CAND" status --porcelain
    git -C "$CAND" diff --check "$MAIN" HEAD
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    "$PY" -c 'import nvidia_transcribe, scripts.qualify_narrative_context as r; from pathlib import Path; print(nvidia_transcribe.__file__,r.__file__); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd()/"src"); assert Path(r.__file__).resolve().is_relative_to(Path.cwd()/"scripts")'
    "$PY" -m pytest -q tests/test_narrative_context.py tests/test_narrative_experiment.py tests/test_reference_qc.py tests/test_corpus_source_check.py
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -m "not gpu" -ra
    (cd "$CAND/web" && node --version && npm --version && npm ci --offline && npm test && npm run build)

Full fallback matches unchanged .github/workflows/verify.yml backend and
frontend verification commands, using the existing host Python environment
and offline cached lockfile dependencies. Record actual versions and
dependency/toolchain differences (workflow Python 3.13 / Node 22), command
exits and complete logs. npm ci --offline is a disposable-worktree
dependency setup, no source or lockfile updates; no install of new model
assets or environment upgrades. If existing dependencies unavailable or
version/command drift invalidates verification, report BLOCKED; do not
change accepted requirements. A successful local suite is local evidence,
not a GitHub Actions result. All full fallback checks must pass before
any live work; T2/T3 offline tasks may continue independently. Any actual
source defect stops live work and is returned to Central; no new workflow
dispatch, permissions changes, source/test edits or gate bypass.

Use identical Central-authored parity script from candidate, import each
checkout's actual code, and compare bytes of all five named files.

    (cd "$BASE" && PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" "$CAND/scripts/narrative_disabled_parity.py" --source-root "$BASE" --expected-commit "$MAIN" --output-dir "$RUN/parity-A")
    (cd "$CAND" && PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" -m scripts.narrative_disabled_parity --source-root "$CAND" --expected-commit "$HEAD_SHA" --output-dir "$RUN/parity-B")
    for f in requests.json review.checkpoint.json selected.json rendered.srt rendered.ass; do
        cmp "$RUN/parity-A/$f" "$RUN/parity-B/$f" || exit 1
        sha256sum "$RUN/parity-A/$f" "$RUN/parity-B/$f"
    done

No network/model/media access in parity. Preserve both originals and exact
hash/exit receipts. Parity or focused test failure blocks live candidate
qualification, not independent T2 diagnostics.

## T2. Reuse sealed roster; source-only development checks

ROSTER=/workspace/nemovox-73-corpus.0aXW3qzh/private/corpus-roster-private.json
ROSTER_SHA=68f71cd937f8ff82bf6d5ed5e7091c2836a7c2e475d456cacbc5a00b9e4f7c7e
86205 bytes, canonical digest
069455b5a3c02bec6603f12f1f00ddf39a4df7d0aff985570bb1f31c27b8e74a.
Archive /workspace/nemovox-73-corpus.0aXW3qzh/nemovox-73-corpus-admission-private-evidence.tar.gz
6650 bytes SHA256 8ace248242d5c60557c48b318c14b164e7a1afeaf572ab58d0ef8191825ced06;
manifest SHA256 78ae2bcb1b0cb58fd5724c072bfc3693791efe8acd838b93e3fb1c77628d17cf.
Authenticate archive before reading the named member:

    tar -xOzf "$CORPUS_ARCHIVE" r2-alias-readiness-projection.json > "$RUN/admission.json"
    sha256sum "$RUN/admission.json"

Expected member SHA256 63d464e05f892873d74604d0f3c5e9bc198e7dc0326f5f7f345aae008496cd52.
Validate raw roster and canonical digest using recording_context.digest.
Produce "$RUN/source-projection.json" by mechanical field projection from
the exact actual roster entries, no discovery or source development. Input
schema nemovox-corpus-source-check/v1, roster_sha256, rows (all 20 admitted
candidate/reserve aliases if available, or exact omitted-alias reasons).
Each row: alias, language fr/ja/zh, split development only when
target_split=development AND slot_role=candidate in admission.json;
otherwise reserved or prospective_holdout; roster_entry_path (JSON array
of dictionary keys/list indices locating original entry), roster_entry_sha256
(canonical recording_context.digest of original entry); development rows:
media_path, media_sha256, audio_index, source_track (null when absent or
object with language, codec, forced, commentary, sdh, kind embedded/index
or sidecar/path/sha256). Bind the exact selected metadata, no substitution,
false flags or invented audio index. If actual roster shape cannot project,
report concrete blocker, do not alter code. All nine protected C10 holdouts
remain outside content access; no source or destination text from prospective
holdouts or reserves. No source fidelity or spoken-language proof by script.

Use actual /opt/ffmpeg-custom/bin/ffprobe and /opt/ffmpeg-custom/bin/ffmpeg
from C10. Authenticate both binaries, versions and resolved libavformat/
libavcodec identities against retained C10 toolchain receipts; no install
or upgrade. If drift blocks the exact extraction authority, return it.
Record header-only probes and subtitle-only extraction, no audio/video
decode. Source raw text stays in memory/owner-private, no output text.

    cd "$CAND"
    "$PY" -m scripts.corpus_source_check --manifest "$RUN/source-projection.json" --manifest-sha256 "$PROJECTION_SHA" --roster "$ROSTER" --roster-sha256 "$ROSTER_SHA" --admission-projection "$RUN/admission.json" --admission-projection-sha256 63d464e05f892873d74604d0f3c5e9bc198e7dc0326f5f7f345aae008496cd52 --ffprobe /opt/ffmpeg-custom/bin/ffprobe --ffmpeg /opt/ffmpeg-custom/bin/ffmpeg --library-root '/media/filip/Media Library/Library/Anime' --library-root '/media/filip/Media Library/Library/TV Shows' --library-root '/media/filip/Media Library/Library/Movies' --output "$RUN/source-checks.json"

PROJECTION_SHA is sha256sum of actual frozen JSON. Review outputs as
script-only, report source subtitle absence, suspect script and blockers.
Reconcile six development candidates, other slots sealed, origin/actual
language/fidelity still unestablished. No new audio inference, no new
provenance search campaign. Record any already documented independent
provenance or source verification from existing retained evidence only.
Use capability-tier function only on facts independently established;
unknown remains provisional. Do not create new professional attestations.

## T3. Freeze fixed alternatives before live

Reuse authenticated slice1 scratch /tmp/nemovox-73-s1.clVoill2/private
and original retained inventory/cohort maps; archive
/tmp/nemovox-73-s1.clVoill2/nemovox-73-slice1-private-evidence.tar.gz
16247 bytes sha256 45d177be977fe9551d375f42f5bdb60014f9925f72ee444ea1346c976f374c63.
Reuse known #67 preparation and #69 slice3 A operational first-repetition
retained objects only where current native v6 final-contract replay succeeds.
Recover actual translated.contract.json plus exact matching native review
checkpoint from retained private inventory/host map, not refined.contract.json,
not v5 or a proposal-only checkpoint. No reconstructing missing final outputs,
no broad rediscovery, no re-ASR/MT or proposal generation. Authenticate exact
source/media/contract/checkpoint digest against retained identity and record
the relationship. Current FR 15 exposed cases known, not necessarily all
eligible under runner; JA/ZH v5 old grades excluded; #69 first operational A
actual alternatives may qualify only with exact same current runtime identity
and full replay. Select one recording per fr/ja/zh deterministically by
ascending retained checkpoint SHA among eligible same-language input pairs,
prefer previously admitted current v6 pair. Keep all failed admissions and
reasons. For bounded stratum select first eligible recording in fr,ja,zh
order where actual omission occurs and the same owner set can be frozen.
At most three ordinary recordings + one bounded stratum, max eight whole
batches each. Full-context and deliberately bounded 1024 bytes separate
diagnostics; no natural bounded cohort claim. No resampling based on results.

    "$PY" -m scripts.qualify_narrative_context prepare --source-root "$CAND" --expected-commit "$HEAD_SHA" --contract "$CONTRACT" --contract-sha256 "$CSHA" --checkpoint "$CKPT" --checkpoint-sha256 "$KSHA" --plan "$PLAN" --max-batches 8

For bounded add --context-max-bytes 1024, different PLAN. PLAN must be
absent in fresh private RUN. CSHA/KSHA exact sha256sum of original artifacts,
reconciled with retained commitments. Use printed canonical plan_sha256
(not file hash) for execution. Freeze all plan hashes, owners, coverage,
exposure and per-language eligibility/gaps in a private pre-live manifest.
Do not access destination references or labels before freeze, never use
old selections/reasons in prompts. Current fixed-alternative evidence is
exposed developmental, not independent. No requirement to fabricate
positive count if no plan meets all gates.

## T4. Live engineering and bounded comparator diagnostics

Require T1 focused/parity/full local Verify fallback pass, correct runtime/resource config,
measured available VRAM meeting actual owned resource admission, verified
owner service/lease state and sufficient disk. Snapshot config digest,
nvidia-smi --query-gpu=timestamp,name,memory.total,memory.used,memory.free
--format=csv,noheader,nounits, relevant processes/owned session/service
state before/during/after. No eviction, external service changes, config
changes, downloads, substitute model, manually bypassing lifecycle,
unbounded retries or restarting ambiguous requests. Use managed lifecycle
in authored runner. Keep native actual attempts and logs, correlate exact
LF-inclusive start/done log hashes, request/response IDs and wire hashes
to receipts; no invented session paths. Record owned release and restoration;
if ambiguous transport or ownership, stop all live work. Ordinary observed
malformed semantic outputs are terminal evidence, not a repair mandate.

    cd "$CAND"
    "$PY" -m scripts.qualify_narrative_context synthetic --source-root "$CAND" --expected-commit "$HEAD_SHA" --model-resources "$RES" --output-dir "$RUN/synthetic" --confirm-live

Synthetic controlled proposals through actual native comparator, canonical
A disabled/B enabled. Verify source/MT/timing/owner/atomic invariants,
catalog exactly once, actual admitted/rejected arcs, no extra B catalog
on completed resume (do not invoke another live run to check; deterministic
tests cover resume), native request schema, outputs and receipt identities.
Model quality not acceptance from synthetic; empty/invalid catalog or
missing comparator path is an explicit limitation/failure. After successful
engineering gate, run only frozen T3 plans, one run each:

    "$PY" -m scripts.qualify_narrative_context run --source-root "$CAND" --expected-commit "$HEAD_SHA" --contract "$CONTRACT" --contract-sha256 "$CSHA" --checkpoint "$CKPT" --checkpoint-sha256 "$KSHA" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --model-resources "$RES" --output-dir "$OUT" --confirm-live

OUT unique absent leaf within RUN. Actual A/B/C/D use same fixed strings
and strict owner schema; no regeneration. C is matched byte-length literal
non-narrative excerpt control, not abstractive summary; D perturb owner
links only; if unavailable record blocked. Catalog generation source-only.
Native controls and cost screens in protocol/runner, cap one catalog and
one physical request per admitted batch/arm, at most 32 comparisons per
stratum; no retries or adaptive budget. B plus catalog <=2x matched A
uncached+output tokens and wall provisional engineering screen, not quality
criterion. Record actual session/cache/prefill, cost and order; no causal
latency equivalence claim. Preserve failures and incomplete evidence, no
repeat. Do not run E. Natural outputs are comparator-only, not full pipeline.
No claims of benefit from flips absent independently assessed labels.

## T5. Isolated QC gate and handback

Tests cover QC freeze, exact media binding, provenance, offset/drift,
many-to-many/atomic alignment, SDH, unaligned/ambiguous and no production
imports. Disabled parity separately covers actual pipeline outputs. Existing
natural T4 seal.json only if all requested arms terminal and release proven.
No destination text opening for protected holdout or before seal; no
C10 unrelated references for comparator inputs. Only if exact natural
recording has independently documented professional origin evidence
already available, admitted track and exact media hash, and all relevant
plans sealed, run evaluator preparation once after all live inference:
    "$PY" -m scripts.reference_qc prepare --seal "$OUT/seal.json" --seal-sha256 "$SEAL_SHA" --media "$MEDIA" --track "$TRACK_JSON" --ffprobe /opt/ffmpeg-custom/bin/ffprobe --ffmpeg /opt/ffmpeg-custom/bin/ffmpeg --output "$RUN/qc-prepared.json" --questions-output "$RUN/qc-questions.json" --provenance-evidence "$PROVENANCE_FILE"
SEAL_SHA is recording_context.digest of actual seal JSON, TRACK_JSON is
exact private metadata projection under the evaluator schema, provenance
file must match digest. Use --anchors only on existing independent time
anchors; otherwise explicitly uncalibrated. No synthetic provenance for real
media. No unknown/fan/machine reference content extraction this slice,
no --allow-diagnostic for actual media. As current primary count=0,
expected real QC/assessment BLOCKED unless actual existing authority
established. No judge calls, local grading, label fabrication or selection
from references; if no labels, do not summarize as if graded. Preserve
blinded package privately for future independent adjudication. Test and
fixture engineering remains separately assessable.

Evidence matrix (each row PASS/FAIL/BLOCKED/NOT_RUN plus decisive original
receipt and missing evidence; PASS means actual criterion, not merely
command exited zero):
E1 exact source/full local Verify fallback/CPU parity: exact head, command
exits, import/compile, complete non-GPU backend and frontend logs, versions,
five exact paired file hashes and cmp exits. No GitHub run exists for this
candidate; report fallback as local qualification only.
E2 corpus: roster+archive+member hashes, projection hash, split/alias
reconciliation, source checks counts and safe detailed readiness, exact
tool/library receipts, protected holdout preservation.
E3 native synthetic: actual source/selection invariants, catalog/owner
receipt hashes, physical attempt/status/token counts, source-only input
projection and no reference, failed/empty arcs, owned release.
E4 frozen natural cohort and execution: pre-live plan commitments and
admission/exclusion reasons, per recording/stratum/arm denominator,
exact request/schema/source/alternative invariants and native start/done
receipt identities, terminal states, C/D eligibility, flips and cost;
partial/no viable plan explicit. No independent quality assertion.
E5 QC: tests/real freeze if available, eligibility and alignment receipts
or exact blocker; no new grades, independent-label and promotion blockers.
E6 preservation: owner checkout, existing configs, services, model
resources, media, historical holds, zero unauthorized access/mutation;
before/after owned lifecycle/GPU receipts. E7 privacy/integrity and friction.

Public GitHub packet only .handoff/issue-73/evidence/slice-2/
{summary.json,checks.json,preservation.json,friction.yaml,manifest.json}.
Safe aggregate facts/opaque aliases/hashes/statuses only; no private media
names/paths, user library structure, dialogue/subtitles, prompts/reasons,
tokens or encoded/reversible private content, raw response/log dumps,
credentials, model config secrets. Required private archive (operator attach)
contains screened detailed evidence per E1-E7, actual receipt projections
and hashes, exact denominators, omission reasons, manifest, friction; raw
private originals stay host-only with private locators/commitments, do
not transfer original private dialogue or full logs. Preserve original
attempts, seals, manifests, plans, all partial output and owner-only scratch.
Do not cleanup historical artifacts. Archive unique name outside input
tree, regular relative safe members only, no duplicates/links/traversal,
manifest all nonmanifest members size/SHA256 and actual verified external
archive size/SHA256, chmod 0600 under 0700. Inspect actual content before
publication, including encoded data. Public manifest binds tested source,
artifact hashes and private archive commitment. No self-hash.

One evidence-only commit from detached exact kickoff, parent must equal
HEAD_SHA. Stage only five allowlisted public files, inspect git diff
--cached --check and --name-status. Compare remote branch to HEAD_SHA
immediately before publication, nonforce push HEAD:refs/heads/issue/73.
If moved, STALE, no merge/rebase/retry. Verify exact remote head, tree,
parent and file digests, evidence-only diff. No PR or closure. If publication
blocked preserve archive and report BLOCKED. No further campaign.

Return SLICE2=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|BLOCKED|FAIL|STALE;
E1-E7 dispositions, implementation/engineering/quality/operational
promotion separated, blockers/limitations, exact source/head/tree/blob,
GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA,
EVIDENCE_PACKET_REQUIRED=yes, EVIDENCE_REQUIRED_ARTIFACTS,
EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS,
EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK,
EVIDENCE_ARCHIVE_REQUIRED=yes, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes,
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes, CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes,
EVIDENCE_ARCHIVE_STATUS=READY|BLOCKED, EVIDENCE_ARCHIVE_PATH,
EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST,
manifest SHA256, deviations. Return original receipts not unsupported PASS
summaries. Operator attaches archive for Central; no self-acceptance.

### Canonical friction report (required)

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

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
