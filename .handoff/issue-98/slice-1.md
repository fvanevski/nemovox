# Issue #98 — B1+B2: retained-evidence contribution, source coverage and B3 design inputs

Authority: #98, parent #96, accepted #97 predecessor and current AGENTS.md. Main baseline 37493b3abc88fbe903404e148802a6dc86096f5d, tree e9b7f02675acb220f8b92e0e3e0c84749b9c8270. #97 final acceptance: issuecomment-7755705300; explicit residual disposition issuecomment-7755578733; B transfer issuecomment-7755712777. Main Verify 49682940934 passed. No existing open PR; this branch is the sole B working branch. No shipping PR for this diagnostic.

## Objective, scope and authority

Complete B1 and B2 together, including the actual opportunity inventory necessary to choose and freeze B3. B3 causal qualification and B4 integration depend on these private observations and remain Central-owned. Do not select or implement a new production policy, invent an answer key, launch new inference, or declare that a no-correction observation was wasted. B3's numerical budget, sample size, benefit thresholds and specific candidate implementation will be fixed by Central after the returned observations and before any candidate inference. This is the actual design dependency, not a per-file split. B2 lack of independent listener is a scoped residual, never a reason to stop B1. #96's useful-class integration obligation applies.

LOCAL_AGENT_PRIMARY=build (task intent; not native OpenCode role)
LOCAL_AGENT_HARNESS=codex (standing Antigravity interchangeability)
REPO_ID=fvanevski/nemovox
ISSUE=98
GATE=96
BRANCH=issue/98
PR=none
LAUNCH_WORKDIR=/workspace/nvidia-transcribe
ASSURANCE=standard diagnostic; strict source/ownership/privacy/accounting
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (scratch/invocation/evidence formatting only; no production/test/criteria edits)
SOURCE_REMOTE_UPDATE=forbidden
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=forbidden except one evidence-only commit on issue/98
EVIDENCE_ROOT=.handoff/issue-98/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
INDEPENDENT_PR_REVIEW=forbidden (Central-owned)
GPU_INFERENCE=forbidden
NEW_EVIDENCE_PROVIDER_CALLS=forbidden
DEPLOY/PROMOTION/MERGE/CLOSE/PR_CREATION=forbidden

Operator delivery of kickoff and this pinned contract authorizes all declared effects. No further confirmations for routine setup, local read-only evidence, scratch, bounded mechanical recovery or the single evidence commit. Continue independent work on blocked criteria. Do not edit application, tests, configs, dependency manifests, acceptance standards, global harness, services, original jobs/media or /workspace/pyannote. No new ASR/MT/Qwen4/MOSS/specialist acquisition, remote assessment services, provider calls, model loads/downloads, live job submission, service stop/restart/eviction, new index or memory campaign. No replay of failed/ambiguous native intents. No secret exposure, no raw dialogue/media/paths/credentials/reversible token IDs on GitHub. Raw inspection is limited to the authorized task and private evidence plane; no new external transfer or assessment instrument. Escalate source conflict, semantic design decisions, protected-surface mutation, actual permission denial, unexpected remote movement, unsafe or out-of-scope operations; continue independent admissible work. Record every deviation and reason. Use current actual harness RTK route from first read; preserve native raw evidence when needed with supported passthrough only if required. Native Git/source primary, Serena exact semantic navigation, GitNexus fresh read-only dependency graph only for real graph questions, Probe supplemental; no new indexing.

## T1 — exact admission and private inputs

From launch directory verify origin owner/repo without printing credential-bearing URL, actual harness, current owner status; use literal separate native Git operations:
    git status --short
    git fetch --no-tags origin refs/heads/issue/98
    git rev-parse FETCH_HEAD
    git cat-file -t "$STAGED_SHA"
    git rev-parse "$STAGED_SHA^{tree}"
    git rev-parse "$STAGED_SHA:.handoff/issue-98/slice-1.md"
    git ls-remote --exit-code origin refs/heads/issue/98

STAGED_SHA/TREE/INSTRUCTION_BLOB from kickoff. Match all, read complete controlling instruction; mismatch STALE, no writes. Do not switch/reset/pull owner checkout. Use child Bash or tool workdir; no persistent operator shell flags. Use explicit bindings in each new tool shell:
    umask 077
    OWNER_REPO=/workspace/nvidia-transcribe
    SCRATCH_ROOT=$(mktemp -d /workspace/nemovox-98-b12.XXXXXXXX)
    mkdir "$SCRATCH_ROOT/private"
    mkdir "$SCRATCH_ROOT/private/logs"
    TARGET_WORKTREE="$SCRATCH_ROOT/worktree"
    git worktree add --detach "$TARGET_WORKTREE" "$STAGED_SHA"
    PY="$OWNER_REPO/.venv/bin/python"
    test -x "$PY"
    export TMPDIR="$SCRATCH_ROOT/private"
    export PYTHONDONTWRITEBYTECODE=1

No env file needed; do not source credentials/model env. In TARGET_WORKTREE:
    git rev-parse HEAD
    git status --short
    PYTHONPATH=src:. "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_semantic_review as e, scripts.semantic_evidence as f; root=Path.cwd().resolve(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(e.__file__).resolve().is_relative_to(root/"scripts"); assert Path(f.__file__).resolve().is_relative_to(root/"scripts"); print("candidate imports verified")'

Record actual interpreter/version and source baseline. Read nearest instructions. Verify accepted #97 runtime identity and effective settings only through bounded read-only process/config/retained acceptance evidence; do not run a new job. Distinguish current deployed identity, frozen control and old producing job (historical full source/loaded Studio identity UNVERIFIED). Preserve effective source-quality/review-evidence settings separately; #97's no-media off witness is not B evidence. If actual deployed state moved, report and do not pretend equivalence; historical B1 still admissible. No full test rerun on this instruction-only commit.

Private kickoff supplies AUDIT_ARCHIVE, RETAINED_EXPORT, MEDIA, PRIOR_A1_ARCHIVE and exact original job ID. Accepted audit bytes 419022, SHA256 7099cc109c5198e520166c8172aa8a52cfb8e061c0d178bce73eb2d092b56a9c, manifest SHA256 8dbc8afd89f9bc607a029079b9d0634d37cc4aff51bc2105a41e5309ad1f8ea8, 25 regular members, 24 payload commitments. Prior A1 archive SHA256 8b08bc88473a15655ef8630d283c541c940cf84fafc6cc7b7f9bc3d1d059ba56; reuse only authenticated relevant members. In private logs:
    stat -c '%s %a' "$AUDIT_ARCHIVE"
    sha256sum "$AUDIT_ARCHIVE" "$PRIOR_A1_ARCHIVE"
    tar -tzf "$AUDIT_ARCHIVE"
Use Python tarfile read-only; reject symlinks, nonregular, duplicate/absolute/traversal members; verify exact manifest bytes and every recorded size/hash, complete membership. No arbitrary extraction. Private retained export/job identify by original request/job and source/stream digests, not filename similarity. Recover native ledger, actual source/effective contracts, source quality/recovery/advisory receipts, translation and review checkpoints, emitted artifacts, actual request/response/native attempt journal, lifecycle receipts and reference provenance from authenticated audit/retained originals. Compare exact commitments; if absent, mark missing not zero. Do not rerun to recover missing records. Before/after SHA256+size actual used originals, including media hash if inspected. Do not include raw media or model weights in packet. Preserve original job and owner checkout. If archive unavailable or mismatched, continue only independently authenticated evidence and flag criterion blocked.

Done: exact source/artifact admission; retained vs current provenance explicitly separated; no new inference.

## T2 — B1 actual evidence chain and attribution

Central inspected current source at baseline: source_assessment e823c9e3d95dd074b91989f88fe548e00e11a672; source_recovery a788886ff97b5f4642b5d816252269044f4d9698; source_recovery_runtime 7d494a628fa8bf66ef7cfc327a1d89e219699278; review_evidence ad8f00713c60218c3532fbe358f4a7e280c58f65; caption_gap_advisory 0ec481aac2019f25a8859c51f029f2fcdfbc1f0d; review_uncertainty a1e7ef9de35039b65851170c8d3253261a0b2fd5; translation_review 660d037cd22a8373e6d3647a34512e612a61a341; review_execution 8f2cf89256caa59b729359176d4483140fb2a8f3; review_projection c82b982576f22bd7e88de47ea4193899c4fcda63; adaptive_admission 7b1895c796ad58a23982c61da188a131bc987d4c; ninfer_request_log 37de8bad6ee0d2f66dc9e034975f5906758c29a4. Paths src/nvidia_transcribe/<module>.py. Inspection establishes current shape, not historical producer. Complete source/consumer and regression adjudication for any actual B3 production delta remains Central-owned. Local inspect these host-evidence joins and associated current tests only to interpret original observations. In particular:
- source_assessment.assess_native_dialogue nominates timing/coverage questions; source_recovery.windows/reconcile and source_recovery_runtime.recover_source/validate_interpretation distinguish acquisition, interpretation and positive canonical edit.
- ReviewEvidenceProvider.collect, validate_retained_visual, validate_retained_progress, restore and visual/acoustic receipt association distinguish request from observed and compatible reuse.
- translation_review._supplemented_proposals iterates atomic ownership groups, uses terminal checkpoint observation reuse, batch budget and waiting/limited state; if any actual observed receipt, forms evidence-conditioned proposal with exact affected targets, initial_affected_proposals, supplementary_observations, admissible_caption_ids, caption_literal_alternatives, read-only other proposals; successful replacements preserve initial_proposal, caption_observations_used, supplement_request_sha256. Native recovery path is distinct. Evidence presence alone does not prove changed decision utility; no general suppression proposal yet. review_projection.replay_comparisons verifies actual retained request/owner/selected allocation. Compare actual historic bytes and current replay only where schema-compatible; no migration or re-creation.
- Use actual native terminal log receipts and attempt journal, not inferred request count. scripts/native_cost_receipt.py cost_receipt projects complete native receipt fields (session_id, client_request_id, response_id, http_request_id, request/response/native_log/native_start hashes, native_request_id, engine_request_id, max_tokens, controls, prompt/uncached/cached/output work and wall_s). It does not itself authenticate historic logs or assign stage; don't use it to turn absent work into zero.

Reuse previously authenticated #97 A1 foundation for unchanged original bytes. If needed and complete, canonical offline producer in candidate root (all input paths/digests established from original commitments, pre-overlay contract for review):
    FOUNDATION="$SCRATCH_ROOT/private/foundation"
    PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review export-foundation --source-root "$TARGET_WORKTREE" --expected-commit "$STAGED_SHA" --contract "$CONTRACT" --contract-sha256 "$C_SHA" --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$R_SHA" --mt-checkpoint "$MT_CHECKPOINT" --mt-checkpoint-sha256 "$M_SHA" --metadata "$METADATA" --metadata-sha256 "$META_SHA" --srt "$SRT" --srt-sha256 "$SRT_SHA" --ass "$ASS" --ass-sha256 "$ASS_SHA" --output "$FOUNDATION"
    PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review verify-foundation --bundle "$FOUNDATION"
No rerun if already authenticated and equivalent; optional MT omitted as paired flags only with explicit missing criterion. Don't pair incompatible pre/post-overlay outputs; if current exporter rejects history record failure and retain authenticated original, no source adaptation. No native-client execution. Do not call any evaluation mode except these offline exporters.

Create private contribution.jsonl (one row per complete owned allocation and per distinct source investigation/window; plus unique attempt records in costs.jsonl). Fields defined here, no new schema/interface in production:
    case_id, domain(source|review), original_owner_ids, batch_key, interval, original_input_commitments, native/effective_source_refs, mt_ref, initial_allocation_ref, requested_observations, admitted_observations, observed_receipt_refs, consumed_request_refs, actual_evidence_payload_refs, final_proposal_ref, comparator_ref, actual_selected_allocation_ref, decision_status, missingness, new_information_class, contribution_disposition, evidence_basis, protected_risk, attempt_ids
Use stable private identities and exact original payload pointers, no nearest-text matches. For connected/split owners keep complete ordered allocation, no partial acceptance; join actual request and observation including scope/offset, exact associated literal caption/visual observations, receipt digest and actual downstream exposure. Preserve initial proposal vs evidence-conditioned proposal vs selected (and primary); a selection change is not by itself a quality gain. Keep alternative text privately and compare practical material meaning source-relative without reference leakage. Distinguish observed citation, inferred exposure, actually used evidence, decisive/necessary evidence only where the counterfactual is authenticated. Disposition vocabulary: demonstrated_material_contribution (actual supported effect with evidence), plausible_material_contribution (not isolated), redundant_information (same decision-relevant information demonstrably already available), irrelevant_to_material_question (evidence-supported), unsupported_or_unavailable, unresolved_material_uncertainty, indeterminate. Unchanged text, no correction, rejection or abstention alone never proves waste. Compare protected M1/M2/M4/M6/M7 and no-media/off/failure cases using actual prior observations, not regenerate or invent positive outcome. Record missing alternative/counterfactual and confounding. Source acquisition: 442 nominations, 12 recovery windows, 10 lexical observations, zero admitted corrections are diagnostic anchors, not prescribed pass counts. Track materiality, overlap, budget/deferred/rejected and positive evidence separately.

Costs.jsonl unique physical attempt records keyed by actual native session/request identity; each includes stage (MOSS recovery, specialist evidence, Qwen4 visual, evidence_proposal/recovery, initial proposal, comparator, other), request/response/log commitments, owner/batch references, terminal state and accounting source, uncached_prompt_tokens, output_tokens, cached_prompt_tokens, known_work_tokens=uncached+output only when both known, unknown_work boolean, native wall_s, lifecycle scope and time boundaries, reuse/ref linkage. Do not count a shared request once per owner or cache receipt reuse as a physical request. Aggregate by stage and separately by owner/batch attribution (shared cost unallocated unless exact attribution available; no fabricated prorating). Count successful, verified errors, rejected/failed/recovery/ambiguous attempts, dedup reuses; unknown work remains unknown and totals lower bounds. Distinguish native wall sum from elapsed lifecycle wall and overlap; don't add nested scopes. Reconcile historic anchors 105 successful terminals + one verified error unknown work, 2,130,057 known work tokens, visual plus evidence-conditioned proposal 653,114 (~30.7%) against actual retained inventory; exact discrepancies reported rather than adjusted. Use explicit missingness for MOSS/non-native unknown costs and release receipts. If original native journal unavailable, preserve verified reported aggregates as historical only and mark complete attribution BLOCKED.
Done: per-owner/batch and source evidence matrix, independently traceable attempt/cost ledger, aggregate reconciliation, positive/negative/indeterminate findings; no causal net utility claim without comparison.

## T3 — B2 bounded source-first coverage adjudication

Authenticate original media bytes, selected stream and actual absolute timing/offset via original media/request and ledger commitments. Read-only:
    sha256sum "$MEDIA"
    ffprobe -v error -show_entries format=duration:stream=index,codec_type,codec_name,start_time,duration:stream_tags=language -of json "$MEDIA"
Bind stream index from original request/ledger; don't guess first audio track. If ambiguity, block acoustic claim only. Recover F03/F04 and all high-priority isolated reference candidates from the accepted audit inventory by case and interval. Freeze before listening: original material nominated intervals, bounded preceding/following dialogue, controls matched by source/time class (speech present, silence/music, boundary displacement/backchannel, overlap); one matched existing control per represented class if available, record omissions, no whole-episode playback or favorable replacement. Do not expose reference English or proposed correction to listener until source-first observations committed. Existing audit references are exposed diagnostic only. No ASR, VAD rerun, provider observation, external upload or new inference; existing VAD/waveform may corroborate timing only. Native MOSS repeat, English reference and text-only reasoning are not independent acoustic evidence.

If actual capable independent Mandarin listener is available within authorized private host route, establish identity/capability (private), independence from source proposal/reference, playback stream/time and absolute interval. Capture source-first transcript/meaning, speech/non-speech, occurrence, lexical certainty, speaker confidence, overlap, contextual ambiguity and limitation, before revealing reference. Local playback or bounded non-inference clip only if needed for actual listener, in private scratch, never share audio in packet. If no qualified listening input (expected for text-only Codex), do NOT claim listening or invent transcript; no solicitation of new external service or model. Prepare private source-first question sheet with case IDs, exact intervals, stream, native/effective source and ownership hidden from first-pass listener where possible, controls, and separately sealed reference/context evidence; mark F03/F04 and other dependent claims unresolved; no need to halt B1 or demand operator round trip during campaign. If listener already exposed, record actual independence limits; do not treat as blinded. No canonical edits.

For each nominated/controlled case record classification: verified material omission, adjacent coverage/segmentation displacement, lyric/sign/out-of-scope, backchannel/immaterial, uncertain lexical recognition, diarization/overlap, recovery admission, unsupported hypothesis, unresolved; may retain competing hypotheses. Verified requires actual independent positive evidence and clear timing/ownership. Distinguish material coverage effect and denominator restricted to inspected windows. No WER/CER, whole-recording recall or unsupported ASR causation; 89.4% temporal overlap is not recall. F01/F02 prior accepted limitations stay as such. If positive independent evidence, describe demonstrated failure mechanism and evidence required for a general regression; Central designs expected values/implementation.
Done: all material nominated source questions explicitly verified, unsupported or honestly unresolved, bounded controls and privacy-protected source-first evidence/limitations; criterion-specific deferral, not fabricated hearing.

## T4 — freeze diagnostic opportunity inventory for B3 and protected controls

Before new inference (none authorized here), commit opportunity membership and evidence basis privately, hash exact membership and retained exposure inventory. Classify existing opportunity strata: necessary material observation, redundant/equivalent information, irrelevant observation, unsupported uncertainty, unavailable media, source-language visible caption with association, conflicting evidence, compatible exact reuse versus incompatible receipts, budget exhaustion, ambiguous transport, protected rare acquisition (M1/M2/M4/M6/M7 where actually applicable). Include no-need/explicit off and positive material repair controls. Existing Frostwork and prior A cases diagnostic/regression, never novel. Report availability of independently screened novel family sources (only already retained admissible inputs, no new inference, don't inspect candidate output or make a reference key); if absent identify the concrete acquisition/independent instrument decision required. Freeze inventory before observing any new candidate; don't choose examples based on expected favorable savings. All actual observed positive cases retained irrespective of rarity. If control/candidate inputs unavailable do not synthesize a successful contrast.

Central's prospective comparison framework: compare actual accepted #97 policy with only the supported acquisition/reuse/reproposal intervention changed; hold source/MT, ownership, configured model/resource, generation settings and alternative set fixed where appropriate. Separate contrasts for acquisition versus reproposal versus source triage; record actual exposure, selected full allocations, protected outcomes, unknown costs and release. Deterministic compatible reuse proves avoided physical acquisition only when identity/evidence and actual no-call behavior established, not a counterfactual estimate. Material benefit: either demonstrably avoided work with preserved defensibly adequate protected result or consequential resolved meaning at justified cost; no aggregate quota. Zero tolerance for fabricated evidence, unsupported canonical source rewrite, veto/owner/receipt/unknown-attempt bypass or new unmitigated consequential harm in admitted class. Separate uncertainty and unchanged baseline defects; record failure and stop rather than retry for favorable outcome. Central will fix numerical request/token/wall ceilings, cohorts/independent labels and exact acceptance threshold before candidate execution, using this inventory; no local agent design or grade-key fabrication. Opportunity ledger per class: actual evidence-supported problem; observable input before decision (not future labels); protected dependencies and bypass; candidate-relevant evidence; measured/unknown cost; missing comparison; possible deterministic reuse or existing stage-local boundary; no design choice or production authorization. #96 requires integrated useful classes or explicit operator disposition of concrete blocker and considered alternatives. No blanket budget cut, global controller or ASR replacement.
Done: hashed opportunity/exposure ledger, protected control inventory, exact causal questions and missing prerequisites for Central's B3 freeze.

## T5 — evidence, privacy, preservation and publication

Required matrix (R required; S supporting):
- T1/R admission.json: exact fetch/ref/commit/tree/blob/import proof, archived commitment verification, original versus current source and effective settings, pre/post retained commitments; public safe counts/hashes and status, private paths/raw config.
- B1/R contribution-summary.json: by-domain/stage/allocation disposition and missingness counts, protected contribution results; private contribution.jsonl + exact original alternative/receipt/request pointers and necessary bounded originals, actual source/effective/MT ownership. No private owner IDs public.
- B1/R cost-summary.json: unique physical attempt counts, known work, unknown work counts, reuse, stage totals and lifecycle scopes; private costs.jsonl and actual receipt/log provenance, no fabricated attribution; S historic reported totals separately.
- B2/R coverage-summary.json: case IDs F03/F04 and aggregate category/control/status counts, independence/limitations, inspected denominator; private frozen case inventory, source-first observations or bounded question sheet, separately held reference provenance, timing and stream binding. No raw dialogue/audio.
- T4/R cohort.json: strata counts/availability, exposed/novel status and hashes, protected control and missingness; private full frozen inventory and opportunity ledger. S current-stage source navigation.
- T5/R preservation.json, commands.json, friction.yaml: actual sanitized commands/workdirs/exits, requested/effective shape, original input before/after digests, no new inference/acquisition/services/config/user-data mutation, owner checkout pre/post and exact executing source. Distinguish runtime observation from absence of attempted execution; no new inference just to prove absence.
- T5/R README.md per criterion PASS/FAIL/BLOCKED/STALE and evidence pointers, private archive size/hash/manifest/membership commitments and omissions; manifest.json size/SHA256 of every public packet member except manifest itself.

Private archive: owner-only 0600 in private scratch, regular normalized members only; no symlinks/credentials/weights/full media/raw unrelated logs. Include sufficient original exact bounded payloads, matrices, coverage sheet/actual observations, frozen inventory, receipts and logs to permit independent Central adjudication; reference already authenticated archive member by hash when not duplicating; record unavailable artifacts. Include manifest with each member size/hash; verify archive content and membership against manifest after creation. Keep private archive path only in conversation, not Git. Return exact path, size, SHA256, manifest digest and member/payload counts; operator attaches privately for Central. Do not publish raw private source/dialogue/English, original media filenames/paths, owner IDs, raw checkpoints/logs, credentials or reversible token encodings. Screen complete public packet bytes.

At TARGET_WORKTREE create only .handoff/issue-98/evidence/slice-1/{README.md,admission.json,contribution-summary.json,cost-summary.json,coverage-summary.json,cohort.json,preservation.json,commands.json,friction.yaml,manifest.json}. Use explicit path list:
    git diff --check
    git status --short
    git ls-remote --exit-code origin refs/heads/issue/98
Require exact STAGED_SHA. Stage only:
    git add -- .handoff/issue-98/evidence/slice-1/README.md .handoff/issue-98/evidence/slice-1/admission.json .handoff/issue-98/evidence/slice-1/contribution-summary.json .handoff/issue-98/evidence/slice-1/cost-summary.json .handoff/issue-98/evidence/slice-1/coverage-summary.json .handoff/issue-98/evidence/slice-1/cohort.json .handoff/issue-98/evidence/slice-1/preservation.json .handoff/issue-98/evidence/slice-1/commands.json .handoff/issue-98/evidence/slice-1/friction.yaml .handoff/issue-98/evidence/slice-1/manifest.json
    git diff --cached --name-status
    git diff --cached --check
    git diff --cached
Inspect full staged diff privately; all allowed files only, no source changes. Commit even scoped partial evidence if safe:
    git commit -m "Record issue 98 B1 B2 offline evidence"
    git rev-parse HEAD
    git rev-parse HEAD^
    git rev-parse HEAD^{tree}
    git diff-tree --no-commit-id --name-status -r HEAD
    git diff --check HEAD^ HEAD
    git ls-remote --exit-code origin refs/heads/issue/98
Require exact parent and remote STAGED_SHA; then one ordinary non-force push:
    git push origin HEAD:refs/heads/issue/98
    git ls-remote --exit-code origin refs/heads/issue/98
    git fetch --no-tags origin refs/heads/issue/98
    git rev-parse FETCH_HEAD
Require observed new commit, exact tree and complete packet readback from remote-fetched commit, manifest hash/member verification. A raced ref = STALE, no reconciliation, no force. Ambiguous push read state first; no blind retry. Preserve private evidence if blocked. No PR, production or test mutation, branch cleanup, deploy, merge or closure. Do not duplicate baseline CI just for diagnostic packet; Central verifies actual final production head when B3/B4 are ready.

## Handback and stop

Stop when T1–T5 admissible evidence obtained, or actual blocker leaves no further independent tasks. Return to Central in conversation: actual harness/task intent/launch directory, exact baseline/staged/executing/source tree/instruction blob and remote readbacks; interpreter/imports; original artifact admission/producing limits; B1 cost/contribution and B2 case dispositions and controls; T1..T5 PASS/FAIL/BLOCKED/STALE; protected/negative and unknown results; scope deviations/diff/reason; no new inference/acquisition and preservation proof; commit/parent/tree/full changed paths/public packet path/manifest hash/readback; private archive exact path/size/SHA256/manifest digest/member counts; missingness and residuals; candidate-freeze prerequisites, not production implementation recommendations presented as approved. No PR-ready or issue-completed claim. Return full canonical friction ledger even if PASS; Central adjudicates separately.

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

For nonempty events retain all canonical fields, successful corrections, guard annotations, unknown outcomes and sanitized requested/effective differences; COMMANDS_MATCH_HANDOFF reflects actual deviations, not substantive result. Don't rerun to improve friction receipts. Central adjudicates separately.
