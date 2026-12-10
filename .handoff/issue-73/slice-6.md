# Issue #73 — Slice 6 frozen reference assessment

## S0 authority and role

Read AGENTS.md, live #64 and #73 including the operator-authorized
reference adequacy assumption, docs/ISSUE_73_REFERENCE_ASSESSMENT.md,
scripts/assess_frozen_reference.py and its tests. Historical
.handoff/issue-73/slice-4.md S2/S5 supplies retained locators and evidence
format, NOT authority to repeat inference. Central authored the full
assessment, protocol, tests and replay. Antigravity CLI build-equivalent:
host Verify, exact input freeze, reference extraction, fixed independent
local judge binding/execution, offline projection and screened delivery.
Only bounded S6 mechanical corrections allowed. No further design.
No new generation, model download, cloud judge, reference provenance
campaign, human-label recruitment, new corpus, holdout, source or
production changes, rendering, config/dependency install, unrelated
service eviction, PR/merge/deployment/closure.

Prior test/evidence:
Slice 4 source 327550293972190646a5f64fba69b6bd748666c1,
tree def9175bf7194a13bc98defbe9b15cc6d1cda22c;
evidence ecb62ee95bf5594c7e3ef396d4f33510bbb4c00a.
Slice 5 source 015ffa7cba6551455662d75dfd9b0acc8d05a288,
tree 900d4c347128d45a3b1d4785c5c79b6c2c8b1a9b;
evidence 6c1c41877ecb1ba281d007456f7c6ea1b89ae910,
tree 4ce39b73a229879bf35dd16293eca799189f1908.
74 focused,947 CPU,88 Studio passed; both natural tracks complete;
92 generation requests consumed, zero additional in this slice.
Separate max14 assessment HTTP POSTs, not generation. Actual prior
3x wall screen failed; no waiver. Independent quality still unscored.

## S1 source and deterministic Verify

Set HEAD_SHA, EXPECTED_TREE, INSTRUCTION_BLOB, PROTOCOL_BLOB from kickoff.
Use Bash, umask077, actual producer exits and logs under private scratch.
Run from owner /workspace/nvidia-transcribe; no owner checkout mutation.

    umask 077
    OWNER=/workspace/nvidia-transcribe
    MAIN=a82103d8b38616b556eb6049073f96ccbf55c69c
    PRIOR=6c1c41877ecb1ba281d007456f7c6ea1b89ae910
    FROZEN=/workspace/nemovox-73-s3.TFNPFYON
    PREV=/workspace/nemovox-73-s3-contract.WFJ8mTur
    S4=/workspace/nemovox-73-s4.XqZO4KO2
    S5=/workspace/nemovox-73-s5.305VqZzh
    PRIOR_ARCHIVE="$PREV/nemovox-73-slice3-contract-continuation-private-evidence.tar.gz"
    S4_ARCHIVE="$S4/nemovox-73-slice4-private-evidence.tar.gz"
    S5_ARCHIVE="$S5/nemovox-73-slice5-private-evidence.tar.gz"
    RUN=$(mktemp -d /workspace/nemovox-73-s6.XXXXXXXX)
    CAND="$RUN/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    mkdir "$RUN/host-private" "$RUN/evidence-private" "$RUN/public" "$RUN/logs"
    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/issue/73)" = "$HEAD_SHA"
    test "$(git -C "$OWNER" rev-parse refs/remotes/origin/main)" = "$MAIN"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA^{tree}")" = "$EXPECTED_TREE"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:.handoff/issue-73/slice-6.md")" = "$INSTRUCTION_BLOB"
    test "$(git -C "$OWNER" rev-parse "$HEAD_SHA:docs/ISSUE_73_REFERENCE_ASSESSMENT.md")" = "$PROTOCOL_BLOB"
    git -C "$OWNER" diff --name-status "$PRIOR" "$HEAD_SHA"
    git -C "$OWNER" worktree add --detach "$CAND" "$HEAD_SHA"
    cd "$CAND"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    COMMON=(--source-root "$CAND" --expected-commit "$HEAD_SHA")
    git status --porcelain
    git diff --check "$MAIN" HEAD
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.assess_frozen_reference as a, scripts.reference_qc as r, scripts.qualify_proportionate_narrative as p; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (a,r,p))'
    "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.assess_frozen_reference as a, scripts.reference_qc as r; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert all(Path(m.__file__).resolve().is_relative_to(root/"scripts") for m in (a,r))'
    "$PY" -m compileall -q src scripts tests
    "$PY" -m pytest -q tests/test_assess_frozen_reference.py tests/test_reference_qc.py tests/test_proportionate_narrative.py tests/test_narrative_situation.py tests/test_staged_narrative_review.py
    "$PY" -m pytest -m "not gpu" -ra
    "$STUDIO_PY" -m pytest -m "not gpu" -ra tests/*studio*
    git status --porcelain

Expected delta from PRIOR: four added files only:
scripts/assess_frozen_reference.py, tests/test_assess_frozen_reference.py,
docs/ISSUE_73_REFERENCE_ASSESSMENT.md, .handoff/issue-73/slice-6.md.
No src/web/config/workflow/dependency edits. Reuse prior frontend/disabled
parity by exact changed-path exclusion. Actual zero exits and full
denominators, not predeclared test count; prior trusted Actions dispatch
not admitted, repository-native local fallback. Capture actual exit before
display; e.g. if command > "$LOG" 2>&1; then rc=0; else rc=$?; fi;
printf 'PRODUCER_EXIT=%s\n' "$rc". Gate failure blocks live; S6 only
for nonsemantic defects. Do not test by opening actual reference text
or sending actual media into a test suite.

## S2 authenticate and freeze existing results (offline only)

All prior roots remain read-only. Prior archives:
S3 13854 bytes SHA f654b3d09017dba114cd8f966ec4eecaf483b22efef8638e37b19712286f8cd5;
S4 122369 SHA 023f45384686dc428108f2722705b6ea94023bb9193692031735235cfd181a47;
S5 121947 SHA 9b2df516f1c94c4469526bcb178457da52ac26fae85d28c5b818fbdebcc62e51,
S5 manifest 8b3bf7e359e8dd2d110bb1a60907d04724f33c7e8fb62dcb02de73b8e6631bc0.

For rec_04 then rec_11 set ALIAS and actual CONTRACT, CKPT, MEDIA
from retained exact private locator receipts (S3 original frozen
admission, prior S4/S5 handbacks). No new corpus/library scan.
Use these actual known path shapes; if a locator differs recover exact
prior artifact by authenticated hash/size in admitted scratch/producer
root; never fabricate missing raw data. Contract/checkpoint/provenance/
plan commitments in existing S4 S2 and runner, not rederived cases.
Expected media hashes:
rec_04 5d2fc0564eaddfc58224b61b34794cb9a86ebf133d3f69597da307af3d584e04
rec_11 cf7fa8f758ab6e75ca8249bcd672826ea8fc359c5db0988e9d28e0c486ee02a0
English ASS index2, non-forced/non-commentary/non-SDH, origin unknown.
No provenance inspection beyond exact stream identity.

    PROV="$FROZEN/admission/$ALIAS.provenance.json"
    PLAN="$FROZEN/admission/$ALIAS.plan.json"
    PRIOR_RUN="$PREV/$ALIAS"
    INPUTS=(--alias "$ALIAS" --contract "$CONTRACT" --provenance "$PROV" --retained-checkpoint "$CKPT" --plan "$PLAN" --prior-run "$PRIOR_RUN" --prior-archive "$PRIOR_ARCHIVE" --slice4-run "$S4/$ALIAS" --slice4-archive "$S4_ARCHIVE" --slice5-run "$S5/$ALIAS" --slice5-archive "$S5_ARCHIVE")
    "$PY" -m scripts.assess_frozen_reference freeze "${COMMON[@]}" "${INPUTS[@]}" --output "$RUN/host-private/$ALIAS-frozen.json"

Require both attempted freeze commands before opening any reference.
Only freeze-admitted alias may proceed. This authenticates full archives,
original A and both historical native runs/receipts and replays exact
decisions, packages and screened projections without model calls.
Actual Slice5 variants collection must contain4 per recording; earlier
reported0 is bookkeeping discrepancy, record actual count and original
reported count. Verify actual frozen cohort12/recording, actual A selected
allocations independent of A comparison count, historical partial arms,
target availability. Private freeze includes raw dialogue/allocations;
do not print/cat/upload it. Capture canonical hash from actual command
stdout or compute from retained file without exposing contents:

    FSHA=$("$PY" -c 'import sys; from scripts.reference_qc import read; from nvidia_transcribe.recording_context import digest; print(digest(read(sys.argv[1])))' "$RUN/host-private/$ALIAS-frozen.json")

Persist alias, freeze SHA and actual paths host-only. If prior admission
missing, do not regenerate or open that reference. Continue independently
admitted alias; return missing evidence.

## S3 exact reference extraction and alignment (no inference)

Operator-authorized adequate assumption is sufficient; do not investigate
professional origin, recruit humans or access other tracks. Read-only
actual media, extract exact bound stream with repository runner. Resolve
actual ffprobe/ffmpeg using command -v and record versions/paths privately.
No ffmpeg rebuild or install. No Plex operations. For each admitted alias
restore actual MEDIA and FSHA from S2. Use:

    FFPROBE=$(command -v ffprobe)
    FFMPEG=$(command -v ffmpeg)
    "$PY" -m scripts.assess_frozen_reference prepare "${COMMON[@]}" --frozen "$RUN/host-private/$ALIAS-frozen.json" --frozen-sha256 "$FSHA" --media "$MEDIA" --ffprobe "$FFPROBE" --ffmpeg "$FFMPEG" --output "$RUN/host-private/$ALIAS-prepared.json"
    PSHA=$("$PY" -c 'import sys; from scripts.reference_qc import read; from nvidia_transcribe.recording_context import digest; print(digest(read(sys.argv[1])))' "$RUN/host-private/$ALIAS-prepared.json")

Record canonical hashes, actual extraction/event commitments and strict/
ambiguous/unaligned counts, full graph and target case denominator.
Identity timing initially (uncalibrated, not a claimed independent fit).
Only if actual timing incompatibility before scoring, a single optional
--anchors "$ANCHORS" using >=3 independently evidenced time anchors
over>=60s per protocol; fresh absent alternate prepared path, preserve
original, use actual selected prepared path/hashes in S4. No alignment
tuning from candidate agreement or judge outcomes. Genuine extractability/
alignment block is evidence, do not substitute media, invent source
timing, or repeat generation. Contextual ambiguity remains separate.
Do not print natural reference/candidate/question text into harness or
external services; all such files stay host-private. Continue with any
admitted alias providing usable questions.

## S4 bind one fixed local independent judge, score once, offline project

No generation model calls. Use one existing distinct local OpenAI-compatible
reasoning service, preferably already running. Before scoring establish
actual process, listener/backend and weights binding and actual context
capacity; direct 127.0.0.1/v1 only, no external/proxy service. Follow protocol
priority: eligible running model; configured Qwen3.8-27B if actual,
then distinct Nemotron reasoner, otherwise one suitable installed distinct
local reasoning model. No requirement to use stale named model if not
present. Do not use Qwen4 comparator, same weights repackaged or alias,
translation-only model, cloud model, or orchestration agent as judge.
If needed an already configured operator-owned local service may be
started/restored only after verifying actual ownership, config/asset
identity, initial state and sufficient resource capacity; no new serving
stack, installs, downloads, changes, unrelated eviction or bypass.
Restore initial service state only if task changed it and actual
owned service restoration safe. Unknown attempt stops any further
calls; do not kill unrelated process or pretend uncertain terminal.
Record runtime pre/post, actual asset/model family, actual context
limit, service config/identity and capacity; sample VRAM at 3s cadence
where relevant, no inference from available memory alone. Use read-only
current known service configuration/status, bounded process/listener
checks; no broad host discovery. If no eligible admitted judge, return
prepared evidence and explicit blocker, not self-grading or cloud upload.

Write one host-private judge-identity.json from actual evidence, before
seeing any scores. Required top-level fields:
port integer (direct local HTTP listener), model_id exact served id,
model_family actual distinct model, model_artifact_sha256 (canonical
digest of actual content-hashed checkpoint inventory or single actual
weight file; reuse authenticated inventory if current identity proven),
runtime_identity_sha256 (digest of actual backend/version, effective
config/served assets and process identity receipt), context_limit integer
(actual effective max, not advertised), host_local_only=true,
distinct_from_comparator=true. Include private observed supporting
identity details and actual artifact/runtime evidence, not an attestation
without observations. Do not include secrets. The comparator checkpoint
SHA 7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072
and runtime 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598
are excluded. Verify no pending prior native attempts. Bind judge spec
deterministically using staged API:

    JUDGE_EVIDENCE="$RUN/host-private/judge-identity.json"
    JUDGE_SPEC="$RUN/host-private/judge-spec.json"
    "$PY" - "$JUDGE_EVIDENCE" "$JUDGE_SPEC" <<'PYCODE'
    import sys
    from scripts import assess_frozen_reference as a, reference_qc as qc
    from nvidia_transcribe.recording_context import digest
    ev=qc.read(sys.argv[1])
    spec={k:ev[k] for k in ("port","model_id","model_family","model_artifact_sha256",
                            "runtime_identity_sha256","context_limit")}
    spec["identity_evidence_sha256"]=digest(ev)
    a.validate_judge(spec,ev)
    qc.write_new(sys.argv[2],spec)
    PYCODE

Run heredoc without indentation. If already-required local endpoint
authentication, use existing authorized secret only via environment
NEMOVOX_REFERENCE_JUDGE_TOKEN; never expose or save it. No credential
discovery/exfiltration. Existing model listing verified before/after
each POST; host prove actual serving process/model binding pre/post.
Construct ordered cohort arguments from successful S3 outputs only:

    ASSESS=()
    # For each admitted alias in rec_04, rec_11 order, restore actual
    # FSHA, PSHA and PREPARED path (default below; alternate if calibrated).
    PREPARED="$RUN/host-private/$ALIAS-prepared.json"
    ASSESS+=(--frozen "$RUN/host-private/$ALIAS-frozen.json" --frozen-sha256 "$FSHA" --prepared "$PREPARED" --prepared-sha256 "$PSHA")
    # Repeat only the array append for the second admitted alias.
    "$PY" -m scripts.assess_frozen_reference judge "${COMMON[@]}" "${ASSESS[@]}" --judge-spec "$JUDGE_SPEC" --judge-evidence "$JUDGE_EVIDENCE" --output "$RUN/host-private/judge-run" --confirm-local-assessment

One invocation. No retries, no second judge, no new scoring prompts.
Maximum14 POSTs (control1, 8 owner groups,4 passages,1 target), fixed
temperature0, max_tokens16384, direct loopback. Historical generation
92, new0. Actual HTTP attempts/terminal receipts, not invented native
physical counts. Controls must pass; no natural calls if fail. Known
malformed/length terminal without complete JSON is rejected, independent
valid groups continue; ambiguous/unknown transport or binding drift
stops further live. Preserve original requests/response/judgement and
aborted attempt; exit0 = terminal schedule with control pass, not full
quality score coverage; exit3 = control/binding/attempt blocker, may
have earlier valid observations. Never rerun attempted judge call for
export or packaging. Record actual producer and source/tree.

Offline exact projection, even if control fails or a staged aborted
attempt exists; no model calls and no re-extraction:

    PRODUCER_SHA="$HEAD_SHA"
    "$PY" -m scripts.assess_frozen_reference project "${COMMON[@]}" "${ASSESS[@]}" --judge-spec "$JUDGE_SPEC" --judge-evidence "$JUDGE_EVIDENCE" --run-root "$RUN/host-private/judge-run" --producer-commit "$PRODUCER_SHA" --output "$RUN/evidence-private/reference-assessment-projection.json"

Actual producer commit, not inferred latest after mechanical correction.
Verify exact private prepared reconstruction, request/response/receipt
replay, control labels, actual case grades/mappings and metrics. If
unexpected abort without typed result, preserve existing original
preimages and safe prior receipts, explicitly missing criteria; do not
claim a completed judge or rerun. Actual per-case strict/contextual
reports, all four known B/C changed choices, pool opportunity,
primary/A/actual selected allocations, complete windows, S4 partial,
revision target and continuity. Report missing/uncertain/unavailable
denominators, not invented labels; identical C/D output no measured
incremental benefit. Keep grade authority model-mediated exposed reference,
not human/source truth or held-out. Prior cost screen remains FAIL.

## S5 evidence and delivery

Criterion -> required artifact -> actual observation/identity/privacy:
E1 exact source Verify -> public checks.json plus private safe
verify-receipts.json -> S1 actual command exits/counts/import paths
sanitized, source/tree; raw logs host-only; unaffected gate exclusion.
E2 frozen reuse -> private freeze-admission.json -> S2 actual authenticated
archives and plan/A/S4/S5 observations, exact freeze SHA, actual variant
counts (correct 0 ->4 each), member/arm/target denominators, original
prior failure and cost identities. No raw allocations.
E3 reference extraction/alignment -> private reference-readiness.json ->
S3 actual media SHA/stream identity, ffmpeg/ffprobe versions, extraction
and parsed event hashes, calibration/coverage/ref graph counts, strict/
contextual/unavailable cases, prepared SHA, absent/rejected cases;
origin unknown operator_assumed, no provenance campaign or raw text.
E4 fixed independent judge -> private judge-runtime.json -> actual
distinct model family/weight/runtime identity commitments and observed
process/backend/loopback/context/lifecycle proof, control and actual
HTTP attempt/terminal/abort count, provider token/wall receipts;
no secrets/private paths/process argv or raw model response.
E5 scored quality -> private reference-assessment-projection.json ->
S4 exact offline producer-bound replay, screened per-case categorical
grades and ID/hash mappings, cohort metrics and missing denominators,
all changed B/C cases or explicit absence, paired opportunity/selection,
actual passage and revision diagnostic; control/failure/partial outcomes.
If blocked, include actual preparation and safe receipts with reasons
rather than empty PASS. No invented scores; no independent human
requirement for scoped operator-assumed benchmark.
E6 preservation and resource -> public preservation.json plus private
judge-runtime.json -> actual owner checkout, prior roots/archive/media
preservation, observed service initial/final state and no pending
unresolved known owned attempts or explicit ambiguity, zero generation
and separate bounded assessment counts. No new source/runtime config.
E7 delivery/friction -> public friction.yaml and manifest.json, private
manifest.json -> actual exact inventory/hash/privacy/readback,
criterion missing reasons. Stop at Central adjudication.

Public root .handoff/issue-73/evidence/slice-6, five files:
summary.json, checks.json, preservation.json, friction.yaml, manifest.json.
Private screened archive under RUN:
nemovox-73-slice6-private-evidence.tar.gz (0600 under 0700).
Only required detail beyond public files; include exact projection and
safe E1-E6 receipts, explicit missing reasons. Raw natural subtitle
reference, source, translated/candidate text, questions, prompts,
provider thoughts, reasons, paths/titles/library/config/credentials/
encoded raw content remain host-only; never put raw judge-identity
file in archive. Screen all member contents. Manifest each regular
member name/criterion/bytes/SHA256/producer+exporter identity/privacy/
limitations, exclude manifest itself. Archive outside payload; unique
regular relative names, no traversal/symlinks/duplicates; verify exact
member-to-manifest inventory/hash and archive byte count/SHA, manifest
SHA. Public manifest binds private archive commitments and all other
public members. Evidence-only nonforce commit to issue/73 from exact
effective head; verify remote precondition, parent/tree/five paths,
independent remote readback and manifest. No blind retry. If publication
blocked, safe screened private fallback and explicit missing proof.
No new PR. Original raw artifacts remain host-only.

## S6 bounded technical remediation

MECHANICAL_REMEDIATION=allowed, REMOTE_UPDATE=allowed for exact existing
issue branch, SEMANTIC_REMEDIATION=forbidden. Only demonstrated nonsemantic
import/CLI/artifact/serialization/fixture/projection defects in new
scripts/assess_frozen_reference.py and tests/test_assess_frozen_reference.py
may be fixed. Preserve original failure, actual response and test meaning;
no changes to objective, scoring, grade/control policy, reference
admission, privacy, candidate/owner binding, model identity, prompt
meaning, resource/context/call caps, inference or terminal requirements.
Add relevant regression, exact narrow diff and fresh S1 deterministic
checks, one nonforce child with exact parent/readback. Before live
requalify source; after live only offline exporter corrections if prior
actual request semantics unchanged, preserve producer/exporter identities
and original outputs, no rerun. Genuine architecture/semantic/provider
integration issue returns Central; continue independent admissible offline
work. No guard bypass.

Return SLICE6=COMPLETE_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE.
Complete denotes all terminal assessment/delivery evidence adjudicable,
not guaranteed quality improvement. E1-E7 actual dispositions and exits;
starting/effective source/tree, actual producer/exporter per phase,
control main, prior evidence, protocol/instruction blobs, freeze/
prepared/assessment identities, model asset/runtime/serving proof,
actual historical92/new generation0, separate assessment attempts/
terminals/cost and unresolved outcomes, strict/contextual/missing
denominators, material quality results and independent/model-mediated/
held-out limitations. Preserve 3x wall FAIL. Report actual model name
(non-sensitive) and rationale for selection, no external/private paths.
Required delivery fields GITHUB_EVIDENCE_ROOT/COMMIT/TREE/PARENT,
EVIDENCE_PACKET_REQUIRED, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS,
EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS and reasons,
EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED,
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED,
CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS/PATH/BYTES/
SHA256, EVIDENCE_MANIFEST, PRIVATE_MANIFEST_SHA256, PUBLIC_MANIFEST_SHA256.
Operator attaches screened archive. Stop at Central adjudication.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded sanitized requested command>
      effective_shape=<bounded actual command|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction, decisive error or guard annotation>
      replacement_shape=<successful corrected command|none>
      recipe_reference=<GHDEV-10 recipe key|none>
      resource_reference=<plugin/repository resource|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
COMMANDS_MATCH_HANDOFF=<yes|no>

Zero-event form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
