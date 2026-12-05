# Issue #60: quality-first capability-ceiling execution

This development probe is not production qualification. P0 and P1/P2
evidence accepted; none of the prior treatments qualified. Interpretation-
first architecture deferred. Freeze v24 semantic prompts, ownership,
selection guards, source and primary MT. Retain rolling DFlash2. No new
tight-budget grid, prompt sweep, model selection, protected holdout,
ordinary qualification, production adoption or PR.

Authority:
- accepted main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc
- predecessor Central 39a52a3472db9403f670a17d4b2aa5f74682c96b
- previous local d7d9a657b1462a80a623848d48c74486579d7aff (whitespace only)
- exact v24 9690ccf9859236b0e502d1eb70fa406c70e5cc82
- target/tree/blob in Central kickoff.
- prior screened archive 114003 bytes SHA256
  307781916bf4845eed5809fa910572dd19161699348ee09f5f8c14e682716e19.
- private Phase 0 labels 39372 bytes SHA256
  99245460cdd224e3e11697d0c379b6f4a44ffd3e33fc45a7d8416aaaa846a27e.
- private semantic join ZIP 98042 bytes SHA256
  7db7b7912a4f79a11d041932a646a2d60198c976669d60fded12790aa9452895.
- original ordinary /workspace/nemovox-issue60-ordinary.ZW6BXBhD
- P0a /workspace/nemovox-issue60-p0a.38dGoppS
- prior screen /workspace/nemovox-issue60-screen.F38cdufW.
No new label transfer. Bounded actual path/name/hash discovery if relocated.
Prior sealed proposer assessment remains Central authority, no local grading.

LOCAL_AGENT_PRIMARY=build
LOCAL_SUBSYSTEM_REMEDIATION=allowed
MECHANICAL_REMEDIATION=allowed
REMOTE_UPDATE=forbidden
ROLLBACK_REQUIRED=yes
CENTRAL_REVIEW_REQUIRED=yes

Local authority: isolated experimental code/tests/support compatibility,
safe paths/permissions/configuration, actual native interfaces, positive
owned resource recovery, one bounded adjacent-source acquisition if needed.
Correct mechanical support defects independently with exact local diff/
commit, rationale and affected verification. No test, source, label,
guard, experimental factor, receipt or ownership weakening. No architecture
rewrite disguised as support. Preserve owner checkout including intentional
AGENTS edit, shared assets/config/services, historical artifacts and refs.
No downloads, engine build, original target regeneration, remote mutation,
merge or deployment.

## E1: source and offline verification

Launch workdir /workspace/nvidia-transcribe, Build role. Branch-first
detached candidate preparation, not strict-start against owner HEAD,
not a PR target-lifecycle assessment. First read-only command in actual
owner tool workdir: rtk proxy git status --short --branch (prior RTK
prefix guard). Use bare literal proof where actual current authority
requires, separate call with correct tool workdir. Never self-mint or
bypass persisted authority. Agent-executed Bash setup (bind actual
variables in same shell or persist literal paths across calls):
    umask 077
    scratch=$(mktemp -d /workspace/nemovox-issue60-capability.XXXXXXXX)
    git -C /workspace/nvidia-transcribe fetch origin refs/heads/issue/60
    git -C /workspace/nvidia-transcribe worktree add --detach "$scratch/candidate" "$TARGET_COMMIT"
Use admitted RTK proxy for native commands when required. Set candidate
workdir explicitly thereafter. Separate HEAD proof from movement.
Authenticate target/tree, complete predecessor delta, governing blob
and six refs; native git serialization need not equal connector diff
digest. Preserve owner dirty AGENTS; candidate tracked state clean.
No pre-clean/reuse unknown roots; leave producer-owned leaves absent.
    py=/workspace/nvidia-transcribe/.venv/bin/python
    export PYTHONPATH="$scratch/candidate/src:$scratch/candidate" PYTHONDONTWRITEBYTECODE=1
    "$py" -c 'import nvidia_transcribe.review_execution as r; import scripts.issue60_capability_ceiling as c; print(r.__file__,c.__file__)'
    "$py" -m py_compile scripts/issue60_phase0_calibration.py scripts/issue60_capability_ceiling.py tests/test_issue60_capability_ceiling.py
    "$py" -m pytest -q -m 'not gpu' tests/test_issue60_capability_ceiling.py tests/test_issue60_phase0_calibration.py tests/test_issue60_policy_screen.py tests/test_recording_review.py tests/test_qwen4_rolling.py
    git diff --check "$PREDECESSOR_COMMIT" HEAD
Verify candidate imports, actual exits/counts, exact v24 object/dependency
continuity and original singleton guard reproduction via freeze. Prior
267 passes not new-head authority. Fix bounded support defects and rerun
affected checks. No full unrelated Studio/frontend suite. Serena focused
semantic navigation, Probe supplemental, native git/gh/runtime authority,
RTK lossless, OpenViking not mutable authority.

## E2: genuine context and high-capacity admission

C0 complete original clips. C1 adds actual adjacent native dialogue up
to 120s before and 120s after each original clip. Preserve original source,
MT/timing/speaker/owner and detailed local evidence, only augment
recording-wide projection. Byte limit alone no treatment. Bounded
inventory of original parent/clip lineage and retained MOSS parent or
adjacent recording contracts. If unavailable, one source-only acquisition
per available contiguous adjacent span (max six across three original
parents). Only same verified parent, known language, original audio stream
and outside original clip. No target re-ASR, MT/review, new media/corpus
campaign, supplementary visual/acoustic acquisitions. If lineage/offset/
stream not proven, C1 NOT_EXERCISED for that language; continue C0.
One-sided context permitted. No generated target explanations or
invented speaker continuity.

Use actual verified parent, audio-relative stream index, span_start and
span_duration <=120. Extract only adjacent audio to absent private output.
Authenticate actual offset/duration/stream and source linkage from
original extraction receipts/native media inspection.
    ffmpeg -nostdin -n -ss "$span_start" -i "$parent" -t "$span_duration" -map "0:a:$audio_index" -vn -sn -dn -c:a pcm_s16le "$adjacent_wav"
    NEMOVOX_LIFECYCLE_CONFIG="$lifecycle" "$py" -m nvidia_transcribe.cli process-media "$adjacent_wav" --output-dir "$adjacent_output" --source-language "$language" --audio-stream 0 --model-resources "$resources"
Use authenticated named --asr-resource if original binding required it.
Actual CLI inspected: process-media uses MOSS + ModelLifecycle, no MT.
Verify positive source-resource release before Qwen4. New ASR fallible,
not acoustic truth. Untimed adjacent events excluded explicitly. If
source-only work blocked retain available context and continue C0.

Optional private manifest (replace placeholders with authenticated values):
    {
      "schema":"issue60-adjacent-context/v1",
      "recordings":[{
        "language":"ja",
        "clip_start_s":<actual parent offset>,
        "clip_end_s":<actual parent end>,
        "parent_clip_binding":"verified_host_retained_lineage",
        "binding_evidence":"/absolute/private/lineage.json",
        "binding_evidence_sha256":"<actual sha256>",
        "sources":[{
          "source_contract":"/absolute/recording.contract.json",
          "source_contract_sha256":"<actual sha256>",
          "media_path":"/absolute/actual media if accessible",
          "parent_offset_s":<0 for full parent, extraction offset otherwise>
        }]
      }]
    }
One or two native contracts per language; omit media_path only if
authenticated retained contract/media linkage independently verified
and media unavailable. Runner validates native MOSS contract, file hash,
bounded rows; host independently proves parent/clip hashes, stream,
offsets/extraction and actual source binding. Manifest not proof by
assertion. No invented context or grades in model input. Omit
--adjacent-manifest if no actual additions.

Current compatible rolling Qwen4 NInfer DFlash2 D7/full/adaptive.
Reuse prior evidence where exact continuity established; historical
hashes/revisions not permanent pins. Authenticate actual model/engine/
config/template/tokenizer/linked and loaded libraries, source HEAD,
effective backend and speculation counters. Preserve original cooperative
lock, port, journal, GPU/disk readiness and Studio/Plex/desktop. Private
resource/config derivative allowed for actual paths and native capacity
only before grid; no shared overwrite. Same actual identity/config for
all matched calls. No build/download. Vision outside exercised scope.

Default high xhigh/131072 thinking, common cap147456 L/H; low proposer
2048 and low comparator1024, temp0. High-only escalation xhigh/196608
cap212992 once per planned H profile after confirmed forced close or
native output limit, never semantic-triggered. Preserve both outputs;
use escalation for capability assessment if invoked, not favorable
output selection. Reserve16384 for answer/control. Configured262144
not physical proof: verify actual native API limits, context pools/
capacity estimate, effective rendered prompts. If initial131072 cannot
fit before freeze, one authorized capacity fallback --high-budget 65536
(common cap81920), not another semantic sweep. If still inadmissible
record capacity-limited, not null. No artificial tight xhigh cap.

Reuse actual previous tokenizer/template procedure to prove conservative
full wire JSON UTF8 byte count + --input-overhead-bound (default8192)
covers rendered tokens including schema. This bound needs current
tokenizer/template evidence, not just an assumption. For generated
comparisons too, use supported overhead or tighter actual render method
via bounded mechanical support correction. Native prompt<=bound and
prompt+cap<=admitted context checks. Aim expanded input <=32768 tokens;
no arbitrary trimming if actual capacity admits larger. If escalation
doesn't fit, retain initial and blocked disposition. Do not change
per-arm common cap or geometry. Costs telemetry only.

## E3: freeze and run

Set actual private labels, semantic_join, ordinary, resources, lifecycle.
Set high_budget=131072 or documented capacity fallback65536; actual
context_limit <=262144 and verified_overhead_bound based on E2.
For Bash optional flags, use set -- with no arguments, append actual
--adjacent-manifest and --glossary only if applicable using:
    set --
    # If C1 admitted: set -- "$@" --adjacent-manifest "$adjacent_manifest"
    # If historical glossary nondefault: set -- "$@" --glossary "$glossary"
    actual_head=$(git rev-parse HEAD)
    "$py" scripts/issue60_capability_ceiling.py freeze --expected-head "$actual_head" --labels "$labels" --semantic-join "$semantic_join" --ordinary-root "$ordinary" --high-budget "$high_budget" "$@" --output-dir "$scratch/freeze"
    freeze_sha=$(sha256sum "$scratch/freeze/capability-freeze-private.json" | cut -d ' ' -f1)
    "$py" scripts/issue60_capability_ceiling.py run --expected-head "$actual_head" --labels "$labels" --semantic-join "$semantic_join" --ordinary-root "$ordinary" --high-budget "$high_budget" "$@" --frozen "$scratch/freeze/capability-freeze-private.json" --freeze-sha256 "$freeze_sha" --resources "$resources" --lifecycle "$lifecycle" --context-limit "$context_limit" --input-overhead-bound "$verified_overhead_bound" --output-dir "$scratch/results"

Require nine C0 frozen comparator requests/47 decisions (44 retained
+3 authored), six C0 proposal requests/63 owners, exact labels and
first-delivery/checkpoint/v24 identities, original singleton guard
reproduction. Preserve whole requests. C1 additions only where exercised.

Factorial L/L, H/L, L/H, H/H on C0; same four C1 where available.
Frozen pair track 18 C0 + max12 C1. Proposal 12 C0 +max12 C1.
Freeze actual admitted initial proposals into candidate bank; compare
both levels with identical bank and v24 keyed serializer/system prompt.
Up to24 integrated C0+24 C1. Unchanged rows read-only; all unchanged
bank no comparison; invalid bank both invalid_bank, not silent success.
Exact singleton guards; actual raw and guarded selected hashes.
No connected flattening. Frozen historical advisory snapshots;
supported_terms validated; no new evidence nominations executed.
Diagnostic initial-proposal selection, not ordinary ledger evolution or
delivery. Fixed four repeats: L/H on full original C0 callback proposal
request and full persistent punishment frozen comparator request.
Repeated proposals assessed separately, not fed into first banks.
Predeclared randomized paired scheduling seed, actual native seeds;
no deterministic inference claim. No result-selected combinations.
Max102 base +4 repeats, max53 high-only escalations (159 intended
dispositions, fewer for missing C1/invalid or no-change banks). Preserve
every actual attempt. No retry for semantic choice or unrelated malformed
response. Don't stop for latency, tokens or regressions.

Default7200s per call, existing unit RuntimeMaxSec18000; rotate only
between settled requests as needed. Same observed identity and loaded
library continuity across sessions, positive release. Compatible timeout
adjustment within existing unit limit allowed. Stop live after unknown
in-flight/ownership/identity problem and restore positively. Safe
continuation of explicitly unattempted planned work after positive
recovery allowed with identical frozen/runtime identity and complete
intent/attempt accounting; never replay terminal or unknown calls
except authorized capacity escalation. Preserve partial results.
No extra benchmark/sweep, production prompt or gate change.

Native evidence exact wire and native response_id/request_done join,
actual effort/budget/cap/context, model-origin thinking, forced flag
and actual injected suffix, naturally emitted close marker, native
finish/complete answer, strict schema/owner, sampling and seeds,
spec rounds/draft/accept/commit/bypass/fallback, latency/resources.
Normal stop != natural closure. p50/p95/max thinking and zero/one-token
closes. Null requires decisive high witnesses and essentially all
admitted high workload naturally closed; missing/forced capacity
means inconclusive. No inference replay for log extraction/formatting.

## E4: handback and restoration

Capability discovery measures directional gains, not promotion. Central
assesses new options before mapping; previous grades unchanged.
Expected denominators including invalid/missing; A/N/M/U, unsupported
meaning, clean degradation, material repair/previously-unsolved recovery,
proposer recall/oracle ceiling, conditional comparator accuracy, raw
versus guarded. No local semantic grading or Qwen4 self-assessment.
Regression measured/decomposed, not exploratory kill. Production gates
unchanged. C1 can change uncertainty under new evidence; shared C1 view
includes C0/C1 options, separate original C0 and frozen supplemental
evidence view. No revision of historical sealed labels.

E1 PASS/FAIL/BLOCKED/NOT_ASSESSED: exact source/ref/import/diff/tests,
freeze and original guard reproduction.
E2: adjacent lineage/contract hashes, timed/untimed and side coverage,
retained vs acquired, positive source-only release, actual Qwen4/
effective DFlash2/profile/capacity admission.
E3: scheduled/actual dispositions incl initial and escalation,
wire/native joins, actual controls/closure/usage/cost/capacity, bank
and owner binding, structural results, raw/guarded hashes, repeats,
sampling/speculation and explicit no-op/blocked/missing.
E4: positive release every acquired resource, original lease available,
port free, no owned journal/unit, protected service/ref/owner/shared
config/model/retained artifact continuity. Exact actual commit/diff/
tests if amended. No ordinary qualification/generalization claim.

One screened owner-private tar.gz mode0600, safe unique regular members,
manifest + SHA256SUMS. E1-E4 evidence, exact identities/diff, opaque
request/profile/owner/native telemetry and selected attempt commitments,
frozen known grades, generated structural/selection commitments (no
new grades), context lineage screened, preservation/friction. Count actual
wire calls, not intent count. No natural text, reasoning, raw requests/
responses, secrets, media or mapping in screened archive. Retain raw
private artifacts locally. Return exact paths, bytes, SHA256 for archive
and runner-generated:
    capability-assessment-private.json
    capability-mapping-local-only.json
Operator uploads archive + assessment only; mapping stays local until
Central seals judgments. Direct conversational handback with limitations.
Central adjudicates A reasoning lift / B context lift / C no demonstrated
lift within exercised scope / D inconclusive. No automatic Bcal or
production promotion, PR, remote mutation, merge, closure.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<bounded scenario>
      requested_shape=<sanitized submitted shape>
      effective_shape=<actual runtime shape|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<actual evidence>
      replacement_shape=<successful shape|none>
      recipe_reference=<GHDEV-10 recipe|none>
      resource_reference=<actual resource|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
If none:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
