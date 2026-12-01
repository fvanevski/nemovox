# Issue #45 — bounded pyannote telemetry remediation qualification

Central owns the implementation and final independent review. Operator accepts the newly documented recognition limitation, retains v22, and terminates semantic/ASR optimization under #45. Authority: issue #45 comments 7319306610 and 7319470894. This branch fixes only the application-owned source-evidence worker environment. No new research, model replacement, global network policy, dependency upgrade, shared pyannote edits, production deployment or GitHub mutation. No further four-arm campaign. Existing production main 836b48dcbeafa3580f0a688a4eba82dacfa3729d, tree b22d92ac39412e012eb507f34ebf0350e1d1992b. Exact candidate commit/tree in kickoff.

## A. Identity and deterministic verification

Use Build (safe fetch, isolated worktrees and private host execution required), owner /workspace/nvidia-transcribe, authenticated owner interpreters. Apply the known current RTK-prefix route from the first shell invocation, including instruction reads; use raw `rtk proxy` when that live requirement applies, e.g. `rtk proxy cat AGENTS.md`, `rtk proxy git status --short`, `rtk proxy git rev-parse HEAD`. Use `rtk proxy which strace` rather than attempting shell-builtin command -v as a proxy executable. Native Git/runtime evidence remains authority. Serena focused symbols/references; Probe supplemental only; OpenViking bounded historical context, never runtime authority.

Authenticate owner origin, exact base commit/tree/status, installed policy v22, current remote refs (main, issue/45, issue/46, issue/48) and prior jobs/config/service/GPU state. Preserve experimental branches and all existing owner data. Fetch without pruning: git -c fetch.prune=false fetch --no-tags origin refs/heads/issue/45. Prove fetched FETCH_HEAD equals kickoff candidate; verify object/tree/parent and complete candidate diff. Use umask 077; create fresh private scratch under authenticated owner outputs via mktemp -d; create two absent leaves by explicit git worktree add --detach "$BASE" "$BASE_SHA" and git worktree add --detach "$CAND" "$CANDIDATE_SHA". Do not check out candidate in owner or mutate deployed source. Record actual source imports and interpreter from each worktree (PYTHONPATH=src:.).

The only production-source change must be the explicit PYANNOTE_METRICS_ENABLED=0 in source_recovery_runtime.cpu_env(), used by both worker_identity() and worker() subprocesses. Confirm complete diff, optional voice and overlap call paths and unchanged source-policy, worker script, resource and cache semantics. Check installed pyannote 4.0.7 implementation/config and exact asset identities against prior authenticated evidence; verify actual environment opt-out precedence at import/model init, no global installation changes. If runtime differs, authenticate actual supported opt-out before proceeding. Do not launch intentionally enabled baseline telemetry or send any probe to the telemetry endpoint.

RED: copy the exact candidate tests/test_source_recovery.py file to private scratch (not base tracked tree), verify its byte identity, and run from the base root:
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs "$SCRATCH/test_source_recovery.py" -k test_cpu_evidence_launch_disables_pyannote_metrics
Require all four cases fail at the missing or enabled child metrics assertion, not unrelated import/runtime errors. Verify imports resolve base. GREEN from candidate root:
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs -m "not gpu" tests/test_source_recovery.py tests/test_source_recovery_evaluation.py tests/test_source_assessment.py tests/test_model_resources.py tests/test_resource_integration.py tests/test_offline_rerender.py
    env PYTHONPATH=src:. "$PY" -m pytest -q -rs -m "not gpu"
    env PYTHONPATH=src:. "$PY" -m compileall -q src
    git diff --check "$BASE_SHA" "$CANDIDATE_SHA"
Record exact commands, exit codes, test logs, skips, imports and actual candidate tree. No test weakening. Prior Studio 62-pass and integrated real API job evidence retained; no frontend or broad GPU suite repetition.

## B. One fresh affected public source-recovery run

Authenticate retained final-gate archive at /workspace/nvidia-transcribe/outputs/issue45-final.wJPX5oCv/nemovox-issue45-final-retained-scope-acceptance.tar.gz, SHA256 2e09ca8e8ebc204dd4b3ea7b8f22dda674d89ca85afc64862af08da3cb9e18b2, 2968575 bytes. Verify its safe inventory/manifest and checksums. Use original NO_SUBTITLE_TRACKS arm, not a new remux or new native ASR.
    MEDIA=/workspace/nvidia-transcribe/outputs/issue45-final.wJPX5oCv/matched-media/NO_SUBTITLE_TRACKS.mkv
    RECORDING=/workspace/nvidia-transcribe/outputs/issue45-final.wJPX5oCv/NO_SUBTITLE_TRACKS/asr/recording.contract.json
    expected media SHA256=c42b65be7223611b280278c6fec071bd5dacbdfaeec41e52c35024e3337fad4b, bytes=18097269
    expected recording SHA256=1757efbaab495a62944f290d2fec55471d3bb467ffa75ae9b91f33c183e8a40f
    expected worker PCM WAV SHA256=a350af0c0ec609b775c7e957c14a623ced7583235b37cea8f506f9be71d140e9
Verify actual original paths and hashes (no modifying paths embedded in native contract). Use new empty private output directory, no cached overlap/voice receipt or mock provider. Reuse actual admitted local model resource configuration and installed runtimes. Inspect authority/pyannote-network-finding.json, original NO_SUBTITLE_TRACKS/generate-subtitles-invocation.json, retained raw overlap and voice receipts and existing model identity. Verify both source_overlap and source_voice roles as previously configured and local assets admitted; voice optional in product but present in retained specimen. If current runtime genuinely differs or capacity blocked, preserve and report, do not substitute/evict unrelated workloads. No implicit download. Keep actual Studio invocation unchanged.

Run from candidate worktree using authenticated owner interpreter. Use the exact prior public invocation settings below; intentionally supply parent PYANNOTE_METRICS_ENABLED=1 only for this candidate process after RED/GREEN and installed opt-out precedence checks pass. This is an inherited-enable challenge to the fix, NOT permission to run a metrics-enabled worker or intentionally contact the endpoint. Do not set a global opt-out, block network with a firewall, alter shared pyannote config, or mask a failed opt-out with an observer. Use raw strace process ancestry plus connect/socket scope (no full env or payload dump). Example:
    env PYANNOTE_METRICS_ENABLED=1 PYTHONPATH=src:.       strace -f -ttt -s 8192       -e trace=execve,execveat,clone,clone3,fork,vfork,socket,socketpair,connect,bind,listen,accept,accept4,getsockname,getpeername       -o "$TRACE" "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA"       --recording-contract "$RECORDING" --output-dir "$OUT"       --source-language zh --target-language en --audio-stream 0       --refinement off --translator riva --translation-review balanced       --style natural --review-evidence auto --ass-layout auto --ass-max-lanes 3 --formats srt,ass
Use the same admitted effective resource selection as the original invocation, including an authenticated explicit private model-resources binding if required by isolated source root; do not change host config. Record all substitutions and actual settings. Never print secrets, raw environments, or decrypted TLS payloads. Retain raw trace privately and prepare digest-bound bounded process/socket projection. Where feasible capture allowlisted PYANNOTE_METRICS_ENABLED only from actual worker /proc environments; source constructor/launch tests and traced real worker execution establish binding if short-lived worker sampling unavailable (disclose scope). Do not require a synthetic connection as positive control. Compare to retained prior actual external connection evidence.

Require genuine fresh identity and inference launches with actual local overlap model and voice model initialization (where voice targets are present, as prior specimen); trace worker threads/descendants, including post-inference identity, through exit. No AF_INET/AF_INET6 socket/connect operations from affected worker process groups is the strong pass; if any appear, classify actual destinations and cause, require no external telemetry or other unexplained external activity. No claim of universal no-egress outside observed coverage. Expected local review/Riva service traffic belongs to separate process groups. Record any other external traffic rather than suppress it. If telemetry still occurs, preserve evidence and fail; don't start a new experiment. If optional voice isn't exercised, qualify that adapter with one actual small retained PCM crop via candidate worker_identity/worker() and the same inherited-enable challenge and trace, no new ASR/MT/review. No repetition just for favorable translations.

Verify actual successful CPU result receipts, finite valid overlap intervals/voice vectors and matching input/asset identities; preserve source/native/MT ownership and rendering contracts. Compare raw overlap/voice results and source recovery window/ownership outcomes against retained prior where same PCM/assets; report differences honestly (numeric variation is not automatically a semantic regression). Binding hash intentionally includes runtime source bytes and may create a new run directory; do not weaken caching or claim identical old/new binding. Confirm public command completes, both formats and lineage valid, native contract and media bytes unchanged, v22 retained, source/recovery semantics unchanged. The already operator-accepted recognition residual is not a new quality gate; no new semantic comparison campaign or expectation of identical stochastic review strings. Preserve any genuinely new material issue. Record actual stage/call/runtime receipts, no fresh primary recognition (bounded recovery crops are legitimate), resource release, final healthy Studio/owner/config/external GPU and locks, remote refs unchanged. Do not deploy candidate. No second full public job.

## C. Private evidence and stop

Return a bounded self-contained private archive mode 0600, unique safe relative regular members, manifest allowlist with per-member bytes/SHA256, SHA256SUMS covers payload and manifest but not itself, full-member privacy/credential screening (including executed scripts and traces), archive size/SHA256. Keep actual source dialogue, media, request payloads, host-private config/backups/credentials, model assets and excessive raw logs off GitHub; no full media/weights in archive. Include bounded actual native/selected/renderer artifacts, actual raw CPU receipts, trace/projection with complete affected-process network coverage or explicit gaps, runtime/asset fingerprints, original archive digest and relevant authenticated prior projection, test RED/GREEN logs, exact source/import/remote proof, lifecycle/preservation evidence and friction ledger. Upload archive through private Central conversation by operator; never public GitHub. Do not duplicate prior archive. Report independently safe checks even on failure.

Return RESULT=PASS_FOR_CENTRAL_ADJUDICATION|PARTIAL|FAIL|BLOCKED|STALE, TESTED_SOURCE_SHA, EXACT_TESTED_TREE_SHA, REMOTE_MAIN_SHA, REMOTE_BRANCH_SHA, RED_REGRESSION, FOCUSED_VERIFY, CPU_VERIFY, STATIC_VERIFY, INSTALLED_TELEMETRY_CONTRACT, INHERITED_ENABLE_CHALLENGE, ACTUAL_OVERLAP_WORKER, ACTUAL_VOICE_WORKER, AFFECTED_PROCESS_NETWORK_SCOPE, TELEMETRY_RESULT, PUBLIC_RECOVERY_RESULT, OWNERSHIP_AND_RENDER, PRIOR_EVIDENCE_REUSE, RESOURCE_AND_CONFIG_PRESERVATION, RESIDUALS; EVIDENCE_PACKET_REQUIRED=yes, EVIDENCE_ARCHIVE_REQUIRED=yes, PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SIZE_BYTES, EVIDENCE_ARCHIVE_SHA256, GITHUB_EVIDENCE_ROOT=none, GITHUB_EVIDENCE_COMMIT=none.

Return canonical friction ledger (empty example when no events):
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
For nonempty ledger use:
    COMMAND_SHAPE_FRICTION:
      encountered: yes|no
      events:
        - scenario: short scenario
          requested_shape: bounded sanitized actual submitted shape
          effective_shape: actual shape|same-as-requested|unknown
          rewrite_provenance: none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown
          event_kind: pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other
          execution_effect: not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown
          correction_or_annotation: decisive bounded evidence
          replacement_shape: corrected shape|none
          recipe_reference: GHDEV-10 key|none
          resource_reference: recovery resource|none
          contract_conflict: yes|no|uncertain
          durable_gap_candidate: yes|no|uncertain
      omitted_sensitive_values: yes|no
    COMMANDS_MATCH_HANDOFF: yes|no
Routine private host setup, evidence-probe adaptation and mechanical launch recovery allowed; no production-source/test changes, dependency or config mutation, new inference experiments, remote push, PR, deployment, merge or closure. Stop at Central exact-head adjudication.
