# Issue #52 C — consolidated production qualification

Governing #51/#52, AGENTS.md and Central/local contract. Production candidate
uses native-review-progress/v4 and mt_postedit_v23_direct_comparator_ownership.
A+B has a Central-positive mechanism disposition, not independent
generalization or production approval. Exact base:
97aa20cf96a8630c5b53a1106adebb7e40e9130f.
Use the exact final staged head/tree supplied by Central kickoff; no changes
to main, owner checkout, active Studio jobs, service policy or model assets.
One qualification campaign and at most one PR, created by Central after evidence.

## 1. Isolated setup and deterministic verification

From the authenticated owner workspace (/workspace/nvidia-transcribe), record
origin/status and read the actual tool/harness policy. Use Build, with only
bounded mechanical recovery. Fetch before object proofs:

    git -c fetch.prune=false fetch --no-tags origin refs/heads/issue/52
    git rev-parse FETCH_HEAD
    git cat-file -t "$CAND_SHA"
    git ls-remote origin refs/heads/main refs/heads/issue/52

Match supplied exact commit/tree and unchanged base; verify base object; create
private scratch via umask 077 and mktemp -d under owner outputs, separate absent
base/candidate worktree leaves, detached at exact commits. Reuse previous base
worktree only if identity, cleanliness and isolation verified. Do not change
owner checkout. Verify complete diff, nearest AGENTS.md, actual interpreter and
candidate imports including scripts, native comparator, semantic context and
translation review. Run from candidate root (PY=owner's admitted .venv/bin/python):

    env PYTHONPATH=src:. "$PY" -m pytest -q -rs -m "not gpu" tests/test_comparator_ownership_experiment.py tests/test_recording_review.py tests/test_connected_units.py tests/test_semantic_evaluation.py
    env PYTHONPATH=src:. "$PY" -m compileall -q src scripts
    git diff --check 97aa20cf96a8630c5b53a1106adebb7e40e9130f HEAD
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs -m "not gpu"

Use appropriate RTK routing if enforced by admitted harness; use raw/native
output for identity, diagnostic failures and lifecycle evidence. No skip or
test-count targets. Record all actual commands, exits/skips and failure logs.
Current-version resume, bounded invalid response recovery, deferred primary
preservation, atomic ownership, policy/schema invalidation and rehashed
receipt tamper tests are included. The controlled CPU test uses a fake
comparison reply and must not satisfy the actual HTTP gate. No test/contract
weakening. Narrow mechanical recovery only, with exact diff; Central adjudicates
semantic failures. No remote writes.

## 2. Reuse previous A+B evidence, no repeated inference

Authenticate the prior live private archive SHA256
a74cb4aec5139e203297e274b59b364b3002de37ca82589de668657375df9876
and its sealed freeze:
cd7a4abb7d3d424cd21fe1590c63c127b189a8b73872b1a154f5ec36541076a2.
Locate the actual prior campaign evidence/diagnostic-freeze/frozen.json using
the original manifest or private archive; do not reconstruct paths or modify
bytes. From candidate root:

    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_comparator_ownership verify-ab --ab-frozen "$AB_FROZEN" --freeze-sha256 cd7a4abb7d3d424cd21fe1590c63c127b189a8b73872b1a154f5ec36541076a2 --expected-commit "$CAND_SHA"

Central already executed the exact production review_execution.py blob in an
isolated environment and matched all six candidate messages/aliases/schemas.
This local check confirms actual package imports. Do not run original six
matched calls again. Historical experimental implementation remains available
only at its exact old commit d1c931cf19c7d26fc4d03179380f595f89c2c6b0.

## 3. Independent, bounded real recording controls

Prior inventory contained zero authenticated independent controls. Do not repeat
that broad search or relabel exposed recordings. Prefer already available,
genuinely unused independent source/primary contracts or exact-base v3
checkpoints with verifiable exposure history. If these do not exist, select
two short previously unexposed recordings before candidate evaluation; at least
one non-Japanese, preferably distinct languages. Select using source and
ordinary recording metadata, not destination subtitles, comparator outcomes or
known reveal. Record original media content SHA, provenance, selected stream,
offsets and clip identity; remuxes or excerpts of the same recording are not
independent. One predeclared reserve recording is allowed only if initial
admission yields no eligible comparison. No full episodes, serial retries for
success, new model or general ASR/MT campaign. When new source input is needed,
a 30–90 second ordinary dialogue clip is appropriate; up to roughly two minutes
if needed to cover meaningful context. Preserve original media. Use a bounded
audio-only extract if appropriate, e.g. (bind real verified variables):

    ffmpeg -nostdin -ss "$START" -i "$MEDIA" -t "$DURATION" -map "0:a:$AUDIO_INDEX" -vn -sn -dn -map_metadata -1 -c:a flac "$CLIP"

Use absent destination paths and ffprobe to verify actual stream, duration and
no subtitle tracks. Authenticate that operator glossary/examples contain no
destination reference derived content. Existing references may be opened only
after all candidate outputs are frozen; mark disagreement/uncertainty honestly.

Generate exact-base ordinary v3 review artifacts for the two selected inputs,
if not already available with authenticated current base execution identity.
Use actual original retained recording contract when available to skip ASR;
otherwise ordinary bounded source and primary generation once per new clip.
From base root, command shape (bind actual input, language, resources, optional
recording contract and owned lifecycle policy; avoid unsupported overrides):

    env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$CLIP" --source-language "$LANG" --output-dir "$BASE_OUT" --source-quality off --refinement off --translator riva --translation-review balanced --review-evidence off --formats srt,ass --episode-stem "$STEM" --model-resources "$RESOURCES"

If using an authenticated recording contract add --recording-contract PATH
(and supply media only when bound). Explicit evidence-off is comparator-only
qualification, not a claim about broader adaptive acquisition or final #51.
Preserve baseline output, checkpoint, MT/source, resources, raw logs and
actual identity. No reference file enters inference. Use normal admitted
NEMOVOX_LIFECYCLE_CONFIG, NEMOVOX_MODEL_RESOURCES and exact resource names only
where appropriate. Record lifecycle/locks/Studio health, exact model provider
and runtime; do not evict unrelated services. If the host harness owns an
incompatible active lease, use established safe release or provide exact
operator command; never bypass it.

Select 2–4 successful initial comparator requests from at least two independent
recordings, including actual alternatives, skipped/unchanged context or
distinctive reactions where available. Freeze selection rationale before seeing
candidate outputs, with baseline execution source proof (not just declaration).
If a genuinely atomic independent example is present retain it; otherwise
reuse A+B atomic representation evidence and deterministic atomic regressions,
explicitly limit generalization. Do not force new linguistic labels or
regenerate until desired choices appear. Use existing v3 checkpoint and
translated.contract.json, actual initial comparison request SHA, not audit
projection hashes. Private plan shape:

    {"schema":"nemovox-issue52-independent/v1","cases":[
      {"checkpoint":"/actual/path/translation-review.checkpoint.json",
       "checkpoint_sha256":"actual digest","contract":"/actual/path/translated.contract.json",
       "contract_sha256":"actual digest","request_sha256":"actual v3 request key",
       "baseline_commit":"97aa20cf96a8630c5b53a1106adebb7e40e9130f",
       "recording_sha256":"contract source.content_sha256",
       "exposure":"independent","cohort_reason":"predeclared actual selection rationale"}]}

Plan contains real paths and values, 2–4 cases, at least two distinct original
recordings and a non-Japanese source. Include provenance/exposure and reference
isolation receipts separately. Do not claim that different clip hashes alone
prove independence. Same effective resource as A+B; no substitutions.
From candidate root:

    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_comparator_ownership freeze --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$MATCHED_OUT" --expected-commit "$CAND_SHA"
    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_comparator_ownership run --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output-dir "$MATCHED_OUT" --expected-commit "$CAND_SHA" --freeze-sha256 "$FREEZE_SHA" --model-resources "$RESOURCES"

MATCHED_OUT absent for freeze; FREEZE_SHA actual frozen.json SHA. Add
--review-resource only if exact admitted role binding requires it.
The harness compares actual retained exact-base request projection with the
current production serializer, same schema/context/alternatives, same native
model/settings, alternating arms, one fresh call per arm, no experiment
retries; candidate mapping uses actual production serializer and mapper.
Baseline mapping is diagnostic historical projection, not v4 resume.
All valid/invalid/incomplete outputs preserved. 4–8 paired comparator calls,
plus one controlled synthetic batch under same managed service (normal bounded
production recovery permitted in controlled probe; capture it). If independent
inputs are genuinely blocked, execute the standalone synthetic probe once
as useful separate evidence, no independent claim:

    env PYTHONPATH=src:. "$PY" -m scripts.evaluate_comparator_ownership controls --output-dir "$CONTROL_OUT" --expected-commit "$CAND_SHA" --model-resources "$RESOURCES"

Never run standalone again if the paired run already executed the probe. The
synthetic probe deliberately injects fixed proposals, not comparator responses:
negative role/term and spatial relation, positive correct occupation term,
unchanged rows and equivalent paraphrase. It uses the live production review,
selection, accepted terminology ledger, v4 checkpoint resume and real SRT/ASS
renderer. It is not an independent recording and does not qualify ASR/MT.
Expected material choices/ledger and real HTTP must pass; report equivalent
tie separately. No answer keys in model messages. Preserve all failures.
No prompt changes or repeated calls to obtain favorable judgments.

## 4. Actual ordinary CLI continuation and delivery

Use ONE of the independently admitted ordinary base jobs for public candidate
exercise. Copy its complete private output directory into a separate absent
candidate job leaf, preserving original base artifacts. Authenticate v3 review
checkpoint, source/MT checkpoint, exact model/config, actual output filenames
and paths. Reuse same media/recording contract and exact arguments as its base
run, changing only candidate root and output directory. Do NOT use --fresh or
--fresh-translation: they mask the required incompatibility check. Run
generate-subtitles normally. Verify v3 is retired, v4 state created, source/MT
and compatible checkpoints reused, fresh comparator uses ordered_passage,
ordinary selection and emitted SRT/ASS/lineage preserve actual owned strings
or record legitimate downstream veto. Inspect primary MT/cache receipts; a
cache miss is a diagnostic, not permission to claim reuse. Compare pre/post
source, MT, checkpoint and selected contract digests, genuine request identities,
proposal and selection outcomes. Record candidate output before assessing
reference. No artificial exact English equality to stochastic baseline.

Run ordinary current-version continuation once with same config; require
completed review reuse/no new proposal or comparison calls and stable selected
contract semantics. Separate service activation from actual inference counts.
Then save SRT/ASS, translated.contract.json bytes and lineage metadata, run
documented offline CLI rerender using same episode stem/formats/layout:

    env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles --re-render --output-dir "$CAND_OUT" --episode-stem "$STEM" --formats srt,ass --model-resources "$RESOURCES"

Require byte-identical subtitle files, same selected contract bytes and
lineage, no model inference. Do not claim final rendered correctness from
comparator-only projection. Preserve source/MT/selection/render identities and
actual managed lifecycle release. Studio health check, no production deployment.

## 5. Evidence and disposition

Freeze paired outputs before semantic assessment. For each case/owner/atomic
member report reason target correspondence, actual alternative factual
accuracy, material choices, preservation, inferior-proposal rejection,
terminology, ambiguity, legitimate context and actual delivery where exercised.
Separate native response/wire entity/decoded/parser, comparator-selected
projection and final pipeline-selected/actual subtitle text. Central owns
semantic assessment. No population accuracy claims; shared residuals #53,
not new campaigns. Use existing A+B provisional cost thresholds: <=10%
aggregate prompt token increase and <=25% elapsed/output-cost increase absent
material benefit and Central adjudication. Sum cache-inclusive input tokens
(input plus provider cache fields), output/reasoning, calls, failures and
elapsed; isolate cold-start/cache effects, separately report fixture, new
control-source generation and production continuation costs.

Return exact source/import/complete diff, focused and full CPU/static logs,
A+B equivalence, independence/admission and freeze provenance, all actual
paired requests/responses/entity bytes, mappings, synthetic checks/ledger/
render receipts, public v3 invalidation/current continuation/offline reproduction,
semantic matrix, lifecycle and host/ref readback. Keep private dialogue,
reference, host receipts off GitHub. Private allowlisted regular-file tar.gz,
mode 0600, safe member inventory, manifest size/SHA256, SHA256SUMS covers
manifest/payload excluding itself; verify all members/outer digest and bounded
secret screen, exclude full media, weights, secrets, unrelated logs. Reference
previous archives by digest; no duplicate campaign artifacts. Include canonical
COMMAND_SHAPE_FRICTION block per kickoff. Report PASS/PARTIAL/BLOCKED for
execution and each criterion; no assertion of promotion or approval. If a
lane blocks finish independent safe work. Central will independently review
exact-head evidence and decide single PR creation. No PR, merge, deployment,
remote update or issue closure by local agent.
