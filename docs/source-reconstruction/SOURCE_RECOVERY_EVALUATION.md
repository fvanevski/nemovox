# Source coverage, timing and speaker evidence: first implementation package (#32)

## Purpose and decision boundary

Base: 89f888857c3374bec7d810c644c08a746980170b (merged #31).
#30 and #31 are accepted. #29 admitted the two-recording source evidence with
explicit limitations. This package is the necessary bounded mechanism-selection
step inside #32, not another broad baseline campaign. It stages a Central-authored
trace and managed exact-parent-PCM crop evaluator and synthetic regressions.
It deliberately does not modify the ordinary pipeline, choose a new ASR or
diarization dependency, or apply corrections before the actual mechanism is proven.
Keep one branch and one eventual PR for #32; no diagnostic-only PR.

The production direction is original immutable native observation + selective
source-bound evidence + explicit interpreted occurrences, then existing Riva,
contextual review and renderer. Independently supported overlap detection can
nominate intervals inside dominant dialogue; VAD alone cannot. Crop recognition
may recover context-dependent omissions but shares the MOSS model's errors.
Never map crop speaker labels to recording labels by string equality. Timing
corrections require lexical occurrence evidence, not energy-only trimming.
Central will design the actual integration and regression gates from the returned
evidence, including downstream state invalidation. No general diarization
platform, full-episode multi-model rerun or forced reference matching.

## Local execution (Build or equivalent authorized host supervisor)

1. Work from the exact remote issue/32 commit supplied in kickoff. Fetch the
   branch first, prove fetched commit, then materialize a clean isolated worktree
   under /workspace (do not change the owner checkout, Studio or prior jobs).
   Check source imports using the owner orchestration interpreter, PYTHONPATH=src:.
   Use the existing separate Studio interpreter for Studio tests. Authenticate
   remote, source, host config, model and worker identities; never print secrets.
   Read AGENTS.md and applicable current model-resource/lifecycle docs. Reuse
   the admitted private #29 and #31 material. No download or weight relocation.
2. CPU first, from the candidate root:
   PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv/bin/python -m pytest -m "not gpu" tests/test_source_recovery_evaluation.py tests/test_source_assessment.py tests/test_moss_recording.py
   PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv/bin/python -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
   PYTHONPATH=src:. /workspace/nvidia-transcribe/.venv-studio/bin/python -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py
   Confirm actual existing interpreter paths before executing; if orchestration
   uses a different authenticated interpreter, record and use it. Record native
   commands, outputs, exits, counts and imports. No Actions receipt was configured
   at #31 closure; recheck rather than infer CI PASS. Do not alter tests to pass.

## Evidence plan

Use the original two private media identities from #29, not an unrelated file:
HOB S02E12 (cf7fa8f758ab6e75ca8249bcd672826ea8fc359c5db0988e9d28e0c486ee02a0)
and AWE S04E21/EP186 (5a21d721d43401355c824ae3aff2d0ff681d7586589218ca4bcc76d18dfcff7a).
Recover paths from admitted host archive/job metadata; if identity differs report
it and do not substitute silently. HOB original 422 occurrences; AWE 223,
original failed review/salvage is diagnostic, prefer ordinary completed #31
comparison output where genuinely compatible, keeping original baseline separate.
Do not claim a full current v3 AWE episode was already run.

For each recording authenticate native generation, recording, canonical,
translated contract and current export metadata/files from an admitted compatible
job. Trace:
    PYTHONPATH=src:. "$PY" scripts/evaluate_source_recovery.py trace --raw "$RAW" --recording "$RECORDING" --canonical "$CANONICAL" --translated "$TRANSLATED" --metadata "$METADATA" --output "$PRIVATE_OUT/trace.json"
Check the hashes against retained receipts and verify actual emitted ASS/SRT bytes,
cue counts/IDs against metadata. Trace output proves occurrence membership and
changed fields, not lexical accuracy or complete emitted meaning. When a retained
stage/receipt is absent, report the exact gap; do not manufacture it or run full
inference just for membership. Use admitted native baseline ledger for remaining
cases. For each material reference discrepancy distinguish no matching native
observation, ambiguous lexical/temporal correspondence, canonical loss,
translation meaning loss, renderer loss/overflow and reference-only/non-dialogue.
Inspect source audio, visible Chinese captions where present and source context.
A reference style or translation mismatch is not acoustic ground truth.

Freeze separate private JSON plans before any new probe, with exactly these keys:
    {"schema":"nemovox-source-recovery-evaluation/v1","media_sha256":"<actual>","recording_sha256":"<actual>","windows":[{"id":"case01","start_s":12.0,"end_s":20.0,"class":"secondary_candidate","partition":"development","moss":true}]}
Use measured recording clock; no episode-specific text in plan, code, prompts or
generic tests. The numeric example is illustrative, not an actual case.
Allowed classes: secondary_candidate, short_speech_candidate, timing_candidate,
speaker_candidate, single_speaker_control, music_singing_control,
echo_repetition_control, silence_control, reserved_comparison.
Partition development versus reserved_comparison. HOB_H1/AWE_H2/AWE_H3 exposed;
HOB_H3/AWE_H1 are reserved comparison windows, not blind. Exclude known exposed
intervals from reserved claims and document other exposure. Selection and
adjudication may use prior private diagnostics, but probe input is audio only.
Keep embedded English extraction and evaluation strictly separate from probe
and runtime files. No target-language bytes or expected strings in model requests.

Use the already traced five HOB candidate native omissions and inspect the other
five secondary lines with multi-native timing matches; four HOB primary
unmatched, five AWE possible short omissions (four activity corroborated), and
HOB event-00272 (1064.64–1069.88 s, music and early speech activity). Cover material
suspected speaker merge/fragmentation cases with same/different-voice controls,
and ordinary speech, echo/repetition, singing/music and no-overlap negatives.
Select a useful spread across both recordings; no forced recovery of credits,
titles, TN, paraphrase, or another track. Trace all material classes; only
re-query selected unresolved positives and representative negatives. A modest
initial set of 3–6 MOSS crops per recording is appropriate, with additional
bounded cases if needed to discriminate a concrete mechanism. The evaluator
supports up to 12 MOSS windows / 360 seconds total per recording, each <=60 s.
Other windows need not be re-recognized. Preserve reasons and costs.

## Host acoustic feasibility (after CPU and plan freeze)

Check nvidia-smi, active jobs, actual local model assets and current normal
Nemovox lifecycle before inference. Existing resources only for this package.
No automatic eviction, unrelated service stop, implicit download, CPU fallback,
model replacement or host-global configuration change. If host capacity requires
an operator release or harness exit, complete CPU/available probes first and
return precise remaining command/condition; never bypass admission.

Run the staged managed MOSS evaluator for each plan:
    PYTHONPATH=src:. "$PY" scripts/evaluate_source_recovery.py probe --source-root "$WORKTREE" --expected-commit "$TARGET" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --recording "$RECORDING" --media "$MEDIA" --model-resources "$MODEL_RESOURCES" --output-dir "$PRIVATE_OUT/probe"
Use the actual private configured ASR resource (add --asr-resource only if the
job explicitly selected that resource). The evaluator authenticates exact
parent decoded audio, cuts samples on its clock, uses the production managed
worker, verifies worker PCM and retains raw crop generations and crop-local
speaker scope. It does not inject results into the pipeline. Resume matching
completed cases with the same plan/output/commit; optionally repeat --case ID
for a subset of already-frozen MOSS windows, for example to complete other cases
after an isolated failure. Do not bypass resource admission. A genuinely incompatible
input requires a distinct private directory, never rewrite identities. Record
failed or truncated inference and resource dispositions; a crop's same-model
result is not independent evidence even if it agrees with the baseline.

Inventory existing local overlap/diarization/independent recognition or
speaker-embedding capability, including the read-only /workspace/pyannote
reference environment if useful. Inspect actual installed entrypoints, model
files, runtime/device and supported inference interfaces before selection.
Choose the smallest feasible independent acoustic method(s) using existing
documented invocation or simple disposable inspection snippets; do not build
an adapter, implement a new model pipeline or install/download a model.
Prefer existing CPU capability where meaningful; otherwise use an admitted
managed GPU route. An external tool without an established safe resource route
is not authorized to launch simply because a GPU is free. Demonstrate actual
overlap/voice evidence on selected concurrent/ordinary/music/echo controls and
speaker same/different pairs, not merely package presence. If available, compare
independent lexical observations on true secondary/short speech windows.
Do not assume generic VAD is overlap detection or one embedding score is
character identity. Record the exact method, raw bounded output, actual
operating threshold or uncalibrated status, crop clock and identity, positives,
negatives, resource/time costs, failures and uncertainty. Where no suitable
method exists, return an explicit feasibility gap with concrete installed
capability evidence and the minimal candidate interface/model requirements.
No new full recording ASR, benchmark suite or open-ended model search.

For each material case supply an adjudication row:
- recording/case/partition, native/canonical/translated/render membership,
  source and display intervals, relevant native/crop observation IDs;
- source evidence for distinct speech, lexical meaning, timing, speaker,
  repeated dialogue versus duplicate/echo, source-caption association where
  relevant; distinguish acoustic observations and human/source interpretation;
- candidate recovery, false addition, duplicate, already present, other loss,
  unsupported or uncertain; timing delta only where supported, no word times
  from VAD; speaker merge/split only with independent support;
- recommended minimal production method and why it is sufficient or
  insufficient, negative controls and resource cost. If source-language
  competence or listening access is unavailable, mark lexical adjudication
  unverified, do not invent human confirmation.

## Allowed remediation and stop

Within the isolated workspace, agent owns ordinary path/command/config binding,
scratch/output handling, deterministic test execution, source-only diagnostic
selection and bounded retry of transient host failures. Mechanical source fixes
are allowed only if demonstrably semantics-preserving (formatter, whitespace,
safe import cleanup); inspect complete diff, rerun focused/static checks,
return patch privately for Central publication. No remote update, no semantic
repository changes, no production service deployment, no PR/issue mutation.
Do not weaken runtime or validation gates. Preserve owner checkout, existing
jobs, user configs and services; confirm before/after health/ownership. Resolve
routine within-scope host friction autonomously. Return material source/model
defects with exact reproducible evidence; do not invent production architecture.

## Evidence delivery and handback

Return one private archive (tar.gz), with manifest of payload paths/sizes,
SHA256SUMS, archive SHA256 and exact local path. No private content to GitHub.
Include exact source/ref/import identity, test logs, frozen plans, input hash
manifest, trace summaries and bounded relevant rows, stage/artifact bindings,
case matrix, bounded raw crop generations/contracts/observations, independent
model receipts and actual control results, metrics/costs/resource pre/post,
failures and any mechanical patch. Exclude full media/full PCM, weights, venvs,
credentials, full target subtitle dumps and unrelated private logs. Small
bounded source snippets/frames only where materially needed, private delivery.
Use NUL-safe filename handling; verify manifest/checksums and archive readable.
Return direct conversational summary and provide archive to Central via user
attachment. Preserve private output/failed cases for subsequent Central audit.
Read back current remote issue/32 and main identities; report source drift rather
than mixing evidence across commits.

Handback: RESULT=READY_FOR_SOURCE_INTEGRATION | PARTIAL_FEASIBILITY | BLOCKED |
STALE; exact tested commit/tree, base, remote readback; CPU/focused/Studio
results; actual model/resource/clock evidence; case counts by class/partition
and disposition, false additions/duplicates/uncertainty; independent overlap
and speaker feasibility; remaining blocker(s); recommended selected mechanism
with observed tradeoffs; prior state restoration; no source/GitHub mutations
or explicit mechanical diff. READY means enough evidence to select the next
production implementation, not #32 PASS. Do not close #32/#29.

Return the canonical GHDEV-10 receipt, including successful recoveries and material guard annotations. Use the complete event fields for nonempty ledgers, sanitize secrets, and use events: [] when none:

    COMMAND_SHAPE_FRICTION:
      encountered: yes|no
      events:
        - scenario: short task scenario key
          requested_shape: sanitized bounded submitted invocation
          effective_shape: actual shape|same-as-requested|unknown
          rewrite_provenance: none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown
          event_kind: pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other
          execution_effect: not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown
          correction_or_annotation: decisive bounded evidence
          replacement_shape: corrected requested/effective shape|none
          recipe_reference: GHDEV-10 key|none
          resource_reference: recovery resource|none
          contract_conflict: yes|no|uncertain
          durable_gap_candidate: yes|no|uncertain
      omitted_sensitive_values: yes|no
    COMMANDS_MATCH_HANDOFF: yes|no

Return directly to Central, not only in a file. Do not conflate product or test failures with command-shape defects.
