# Issue #80 — merged-main activation and scoped operational acceptance

Operator authorized formal review, squash merge and post-merge operational qualification on 2026-12-12. Central owns final adjudication and tracker closure. One reversible deployment of the approved default-off feature set, one small authored contract job and one offline child; no further research campaign. Codex CLI Build (Antigravity equivalent if operator selects); host execution and bounded mechanical recovery only. No tracked production/test changes, model/config/default activation changes, new dependencies, external service stops, destructive cleanup, additional PR, main write, or issue closure.

## Immutable authority
- Repo fvanevski/nemovox; owner /workspace/nvidia-transcribe; prior deployed #78 acceptance https://github.com/fvanevski/nemovox/issues/78#issuecomment-7599785244
- OLD 70e8387c740d637087a8520e2104c2af38210986; OLD_TREE 658e2397d9a61be8e60013967402288d30fcbd41
- Reviewed head 392091ebb729395ab6b42df398876b3fca99fa00; formal APPROVED review 6315452879; PR Verify 49024569521 attempt 1, Codex receipt 7659696526.
- TARGET 50f1f53213d5b45f50961ca4342cc761e6a9597e; TREE 303beacd7a3020a699243d33912d9019ec211a7c, sole parent OLD, identical reviewed tree; merged PR #85. Main Verify 49026796459 attempt 1 push main SUCCESS, 1067 non-GPU backend/Studio, 16 frontend, compile/import/diff/locked build; complete combined log SHA256 b4d227674e6873334155352d56d04c5ec83847d4894b73761aacc7480e53ac2c.
- Read TARGET AGENTS.md and .handoff/issue-80/{central-final-adjudication,scoped-promotion-refinement}.md. Original protected M15 gate FAIL preserved (28.89 to 30.56 CPS, same material meaning); bounded reversible presentation tradeoff, not universal benefit. M7 advisory only, native positive absent; no speech claim. M13/M14 prior physical evidence, existing M6 actual reuse, Studio concurrency and current exact-head engineering evidence reused. Do not rerun original ASR, native media or 106-attempt campaign. No need for another natural positive.
- Historical deployment method: #78 carrier 67bb7077c29995ec8c303adfe595a25ed8d172bd:.handoff/issue-78/deploy-main.md blob 65062ca0ec5ac82259066529a76956bd9822e993; #76 c710f9399602c1716f5e643f2337673623bf54eb:.handoff/issue-76/deploy-main.md blob e655bfceede58e06938f98facc00e71649b3ad99. Use only preservation/activation mechanics, not their obsolete migration or witness authority. This document controls.
- Accepted registry SHA256 d252e78723987fb578efb3b7dc6d02747a3373c6b750684b66f3fe4cb2d56b47; lifecycle 801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f; MOSS 57826061bf43c59bcb2cbf024760a65a52c8117e9f3cabf703af6748b37dc50b; Hy-MT3 1da458055c002a62cda334f79795516724d006c23ecdac1bd8de018a7de97e2c; PLaMo a70126513419f14c7b2647800442ffa475b8c45b999ee0ec0640191c65770b50; specialist manifest 491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca. Qwen4 binding 5474733b116557ae10f4928466ada052d76d9266d507d157e6a8ea8d84b73a56; prior observed runtime 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598. Current valid rolling runtime advance is not automatically a failure: freeze actual admitted snapshot; compare actual execution and postcheck, document drift. Binary/source binding remains unverified; no engine changes. No unrelated GPU workload stops. Operator prefers embeddings already running before owned model startup; preserve existing resident service and record actual capacity. Do not start/stop embeddings yourself.

## D1 — admission, prospective preservation, build
First command rtk proxy pwd -P. Use Bash for multiline commands. Raw host evidence commands via rtk proxy when required by effective harness (RP-01); no output reduction on identity/status/receipt evidence. Resolve ordinary path/shell errors without changing acceptance requirements. Verify origin before fetch; no credential-bearing origin in handback. From authenticated OWNER:
```bash
cd /workspace/nvidia-transcribe
umask 077
OWNER=$PWD
OLD=70e8387c740d637087a8520e2104c2af38210986
TARGET=50f1f53213d5b45f50961ca4342cc761e6a9597e
TREE=303beacd7a3020a699243d33912d9019ec211a7c
RUN=$(mktemp -d /workspace/nemovox-80-deploy.XXXXXXXX)
mkdir -m 700 "$RUN/host-private" "$RUN/evidence"
PY="$OWNER/.venv/bin/python"
STUDIOPY="$OWNER/.venv-studio/bin/python"
UNIT=nemovox-studio.service
rtk proxy git remote get-url origin
# Separate call after origin authentication:
rtk proxy git fetch origin main
rtk proxy git rev-parse HEAD 'HEAD^{tree}' refs/remotes/origin/main
rtk proxy git rev-parse "$TARGET^{tree}" "$TARGET^"
rtk proxy git status --porcelain=v1 --untracked-files=all
rtk proxy git diff --exit-code
rtk proxy git diff --cached --exit-code
rtk proxy git diff --name-only "$OLD" "$TARGET" -- web pyproject.toml configs
rtk proxy systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestamp -p ExecMainStartTimestampMonotonic -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecStart
rtk proxy ss -H -ltnp
```
Require origin exact, remote main TARGET, target tree/parent exact, tracked-clean owner OLD on main or detached OLD, or already TARGET (authenticate provenance; do not rewind). No unexplained deployment drift, untracked collisions or active/queued jobs. Read actual unit/ExecStart/cwd/CLI interpreter, loopback port 8765, actual PID/invocation/start. Preserve actual unit/env/config bytes and mode/owner; capture /proc/<PID>/environ privately as NUL-delimited bytes, use Python subprocess env dictionary (never shell-eval). Resolve StudioConfig.from_env in actual effective environment, ModelLifecycle().lock_path and selected_journal, configured resources using load_model_resources and actual resource fingerprint, Qwen4Snapshot.observe(resource).check(source=True); capture actual identity/receipt (inspect actual schema), specialist manifest and asset identities. Check pre/post registry/lifecycle and stable env values by hashes. No migrations needed. Unrelated user files/outputs untouched. Verify current dist manifest and GET / plus every referenced served JS/CSS/asset byte. Backup old dist and app-owned config/unit/env privately.

Actual quiescence: before stop check all API/disk jobs, no live owned workers, no listener :8001, journal absent. Verify actual advisory lease, NOT merely lock file existence/empty bytes: for existing lock regular no symlink, open O_RDWR|O_NOFOLLOW, acquire fcntl.flock(fd, LOCK_EX|LOCK_NB), record successful acquisition/time, check journal absent while held, release and close. If lock absent record absent and no active owners; do not manufacture historical lease observation. Repeat immediately before stop; no job submissions from operator during phase. Never recover/clear unknown journal. Record GPU capacity and nonowned process state.

Before mutation capture all prospective per-file preimage evidence: all existing historical job directories, job.json, artifacts, checkpoints/metadata/observations, uploads, export reports and actual application-owned exported files/directories under resolved export roots. No symlink traversal or unrelated media scans. Use actual export receipt schema (exports.json / job export_report.items with item.destination; report.directory); deduplicate destinations but preserve receipt count and duplicates. Explicit present/absent probe for EACH receipted destination, including absent ones; safe scope verified within effective roots. Include all existing app-owned export directories, original per-job/file and export/upload maps, sizes, SHA256 and presence, private path-key mapping stable pre/post, counts and opaque keys. Original path mapping/private backups stay local; return BOTH screened maps, no reconstructed preimage. Preserve any relevant retained artifact absent marker. Record timestamps and actual map commitments before stop. Block activation if required preservation preimage unavailable.

Frontend changed (ReviewPanel.tsx, api.ts, config-options.ts/test, web README); package/lock and runtime config unchanged. Build candidate from exact target, no install of new environments:
```bash
rtk proxy git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"
rtk proxy git -C "$RUN/candidate" rev-parse HEAD 'HEAD^{tree}'
rtk proxy git -C "$RUN/candidate" status --porcelain=v1
cd "$RUN/candidate/web"
rtk proxy node --version
rtk proxy npm --version
rtk proxy npm ci
rtk proxy npm run build
rtk proxy git -C "$RUN/candidate" diff --exit-code
rtk proxy git -C "$RUN/candidate" diff --cached --exit-code
```
Record actual exit/log and Node/npm identity. Trusted main CI already ran all suites; do not duplicate them. Inventory candidate dist relative files/hash/size, verify all entrypoint asset references. Use actual owner interpreters with candidate PYTHONPATH and cwd to check imports/resource contract preactivation. Preserve old dist; same-filesystem atomic reversible promotion (stage fresh sibling, verify bytes, rename old dist to unique retained backup, rename staged dist into place). Do not overwrite unrelated directories or rebuild old assets. If target dist already byte-identical and authenticated preserve it.

## D2 — one reversible activation
Recheck remote main, tree, exact live unit identity and tracked-clean owner, preimage unchanged, idle jobs/lease/journal and no owned listener. Stop only idle Studio, verify old PID/listener gone:
```bash
cd "$OWNER"
rtk proxy systemctl --user stop "$UNIT"
rtk proxy systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p Result
rtk proxy ss -H -ltnp
```
At OLD/main fast-forward using rtk proxy git merge --ff-only "$TARGET"; detached OLD use rtk proxy git switch --detach "$TARGET"; already TARGET no source move. Verify HEAD/tree/status. Promote candidate dist as above, verify exact manifest; no config or unit changes, no daemon-reload needed. Start:
```bash
rtk proxy systemctl --user start "$UNIT"
rtk proxy systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestamp -p ExecMainStartTimestampMonotonic -p WorkingDirectory -p ExecStart
rtk proxy curl --fail --silent --show-error http://127.0.0.1:8765/api/health
rtk proxy ss -H -ltnp
```
Bounded health observation 60s. Prove fresh invocation/PID/time, loopback, effective cwd/exec/env and owner module origins with fresh PY/STUDIOPY using actual environment. Fresh interpreter import evidence is not in-process introspection. GET / and each served asset, byte/hash match staged installed dist. Stable effective env/config and bindings match preimage (classify invocation-only changes). If activation fails, quiesce only verified owned work, stop Studio, retain candidate dist and switch clean owner to detached OLD without rewriting main, restore authenticated previous dist, start same service, verify health and old bytes. Unsafe rollback -> BLOCKED. No second activation after material failure. If operator already activated exact target, authenticate existing fresh consumer and actual old preimage; do not repeat deployment to manufacture evidence. Missing irrecoverable preimage stays unverified.

## D3 — actual public capability (one authored native-shaped import, one offline child)
This is an operational witness, not independent speech or translation research. Freeze the authored fixture BEFORE executing any model request. No ASR/audio acquisition, source recovery or vision request. Use admitted owner/outputs under effective media roots; new unique fixture directory, not historical job or upload root. Create exactly one fixture from the fixed French p01/p05 text (exposed cases) with isolated owner intervals 1.0–3.1 and 10.0–12.1, declared duration 15.0. Explicitly artificial native-shaped import; NO claim of actual MOSS recognition or audio hash. The helper below follows the actual repository fixture pattern; synthetic generation metadata is construction metadata only. Use absolute interpreter and current source; preserve fixture bytes and digest:
```bash
cd "$OWNER"
FIXTURE=$(mktemp -d "$OWNER/outputs/issue80-activation.XXXXXXXX")
export FIXTURE
PYTHONPATH="$OWNER/src:$OWNER" "$PY" - <<'PY'
import json, os
from pathlib import Path
from nvidia_transcribe.moss_recording import build_native_recording, validate_moss_contract
out=Path(os.environ["FIXTURE"])/"recording.contract.json"
contract=build_native_recording({"path":"issue80-authored-activation.wav","duration_s":15.0},
    "fr", {"model":"authored-operational-fixture-not-recognition"},
    {"text":"[1][S01]Il faut absolument partir avant la fermeture du pont.[3.1][10][S01]Merci.[12.1]",
     "generated_tokens":120,"max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},
    15.0,"authored-fixture-no-audio")
validate_moss_contract(contract)
assert len(contract["utterances"])==2
out.write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding="utf-8")
PY
```
If current effective roots do not admit OWNER/outputs use a new unique directory inside an existing authorized application-owned media root; never relax roots. Record exact source file identity, ensure synthetic fixture does not alter old job maps. Capture actual default serialization of Options(), SemanticProcessingConfig(), CLI admission; M7/M13/M14/M15 off, ordinary balanced comparison unchanged. GET /api/resource-status and /api/translation-backends. No extra model starts for status.

Actual API negatives on same fixture: M7 with review off; M15 with no schedule-aware dwell; M15 with only SRT; M15 with comparison_context omitted. HTTP422 and zero allocated jobs, check before/after each; unexpected success stop and preserve actual job. No broad probes. Prepare valid payload once, using actual fixture path and JSON serialization:
```json
{"source":{"kind":"contract","value":"<FIXTURE>/recording.contract.json"},"task":"subtitles","options":{"source_language":"fr","target_language":"en","translator":"specialist","translation_review":"balanced","style":"natural","source_quality":"off","review_evidence":"off","review_context":"bilingual","review_evidence_per_batch":0,"formats":["srt","ass"],"ass_layout":"standard","max_chars":42,"max_lines":2,"min_display":0.6,"max_display":2.1,"target_cps":12.0,"schedule_aware_dwell":true,"constituent_srt_lines":true,"semantic_processing":{"version":1,"staged_selection":true,"comparison_context":"practical","advisory_gap_nomination":true,"primary_pressure_conditioning":true}}}
```
Use supported 12 CPS target only to exercise bounded pressure, not assert quality improvement or tune after results. Serialize actual path into private request JSON, no placeholder sent. POST exactly once:
```bash
rtk proxy curl --silent --show-error -o "$RUN/host-private/witness-submit.json" -w '%{http_code}' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$RUN/host-private/witness-request.json" http://127.0.0.1:8765/api/jobs
```
Require 202 and actual returned ID. No retry on unknown POST; reconcile job inventory. Poll actual GET /api/jobs/{id}, observe fresh CLI child PID/argv/cwd/interpreter and exact semantic config digest. Concurrent status/history GETs during metadata transitions (bounded observation, no stress campaign; unexpected 404/error on known active job is a defect). One specialist batch + objective failure-only PLaMo, canonical owned native Qwen4 review. No new model settings, no manually added calls or resubmit for outcome. Observe within 900s, continue only to actual terminal within canonical timeouts or return PARTIAL with active ownership. If startup fails, preserve all logs/journals/release; no retry by changing device/resource configuration. Capture actual Qwen4 snapshot/owned stage/native attempts and specialist receipts, raw original logs privately, before/during/after capacity, process/lock/journal/listener observations, released ownership. Embeddings remains stable if already running; no causality claim.

On completion validate actual source IDs, language, source text, speaker/times, primary MT and selected contract via canonical validators, actual selected_snapshot and validate_physical_delivery(root,raw,contract), both formats and physical lineages. Verify translation_review.semantic_processing exact effective flags, actual physical_display_budgets and initial/supplement wire binding via replay_comparisons; expected opportunity for long owner, short owner bypass if actual MT adequate. No fabricated active budget; if actual selected native input legitimately fails eligibility, record no-op and preserve measured reason, reuse prior real native positive and deterministic targeted activation test for scoped utility; not grounds for a new inference run. Review comparison only when proposals change; legitimate no-op recorded. Independently assess selected English against two authored French meanings (must leave before bridge closes; thanks); report actual risks without reintroducing universal efficacy or CPS-improvement gate. Material semantic/authority defect stops. Actual M7 report present empty (no observations) and GET review first-page advisory array equal; not a positive missing-speech event. GET /api/jobs/{id}/review?limit=1, receipt-bound pagination if applicable, recompute sha256((contract_sha+checkpoint_sha).encode("ascii")); actual report and exact checkpoint receipt. GET retention and artifacts; raw checkpoint public denial 404, stale receipt GET 409, no exports. Existing historical parent remains readable without modifying it.

Exactly one public offline child from completed witness, using actual parent contract SHA and same render parameters with both display flags on. POST /api/jobs/{id}/rerender, same headers and private JSON file; options formats SRT/ASS, ass_layout standard, max_chars 42, max_lines 2, min_display .6, max_display 2.1, target_cps 12, schedule_aware_dwell true, constituent_srt_lines true. No semantic overrides, no export. Poll 120s, no replay; use canonical verify_offline_delivery(child_root,child_record["rerender"],child_record["request"]["options"]["formats"]), compare parent/child contract byte-identical, inherited review receipt and M7 advisory output, actual physical files/lineages, selected bytes and parent checkpoint unchanged. Verify skipped ASR/source quality/MT/review, complete render, no inference, release, no export. No requirement that every enabled display mechanism actually change this fixture; actual M13/M14 qualified prior physical outputs and deterministic positive consumer paths remain binding.

On actual deployed owner run only the focused deterministic consumer witnesses in the existing Studio interpreter with owner import identity (no model acquisitions; these tests use fixtures and prohibit inference at offline boundary). Capture actual producer rc and private complete log:
```bash
cd "$OWNER"
PYTHONPATH="$OWNER/src:$OWNER" "$STUDIOPY" -m pytest -q -ra \
 tests/test_schedule_dwell.py::test_studio_render_options_and_actual_offline_job \
 tests/test_constituent_srt_lines.py::test_studio_offline_constituent_pair_with_dwell \
 tests/test_recording_review.py::test_independent_caption_gap_report_and_zero_call_toggle \
 tests/test_recording_review.py::test_pressure_preview_from_unbound_primary_reaches_proposal_and_replay \
 tests/test_recording_review.py::test_fixed_layout_pressure_preserves_ordinary_presentation_acquisition \
 tests/test_studio_api.py::test_job_status_snapshot_serialized_against_atomic_replacement \
 tests/test_studio_api.py::test_scope80_independent_gap_and_pressure_config
```
These are narrow actual consumer/positive and adverse fixture proofs in the installed interpreter, not replacement native inference or live service observations. Browser smoke existing browser only, no install; verify fresh served asset hashes and controls reachable, no need to automate UI if unavailable.

## D4 — preservation and terminal stop
Recompute full D1 maps using same opaque keys, including explicit absent export probes, all old job files and job.json, uploads and app-owned exports; original unchanged, only expected one fixture directory and two job roots added. No exports/uploads added. Compare actual config/env/registry/lifecycle, resource snapshot, source/tree/main, assets and invocation; all owned stages released, no listener :8001, no pending/terminal attempt journal, actual idle lease check, unrelated processes unchanged within observed scope. Keep rollback material. Failed/incomplete witness -> retain original receipts and evidence, no cleanup/replay; return terminal state or active ownership and blocker. No issue closure.

## D5 — evidence and private handback
Required matrix (record criterion, actual command/producer rc/observation, time, identity, comparison and missingness):
D1 admission.json + pre-map files: exact merged/source/config/resource/service identity, actual pre-stop lock probe, full prospective historical job/upload/export map incl absent paths, old/new dist commitments and build receipt. D2 deployment.json: old/new invocation, source/asset promotion/health/rollback, actual served asset hashes, stable effective settings and module origins. D3 public-capability.json, offline-delivery.json, focused-tests.log, synthetic-witness receipt files: actual API request/response screened, job IDs, source and selected text (authored synthetic only), actual primary/semantic report/checkpoint/physical SRT ASS and exact digests, model work/ownership, actual advisory/pressure eligibility and consumer replay, no-op classification and material meaning assessment; new fixture only raw evidence if screened safe. Preserve full raw logs/requests/response and checkpoints locally; include safe bounded synthetic originals when no secrets/host-private values; otherwise include exact hashes and screened projections with explicit missingness and provenance. D4 preservation.json and paired individual pre/post map files, runtime-lifecycle.json (all resource/journal/lease/ports/GPU and actual releases); not aggregate only. D5 manifest.json and friction.yaml. Archive only allowlisted screened relative regular files, all bytes and SHA256, no unsafe paths, duplicate names, links, secrets, credentials, raw env, private media/dialogue, paths revealing user data or reversible private native token logs. Maintain host-private backups separate. Manifest schema nemovox-issue80-deploy-evidence/v1 with OLD/TARGET/TREE, reviewed head, carrier commit/tree/blob, Verify IDs, D1–D5 terminal statuses, exact payload sizes/hashes and missingness, privacy. Use Python tarfile verification of every archived payload and inventory. Archive "$RUN/issue80-deploy-private.tar.gz" mode0600, attach in Central chat. Return archive path, bytes SHA256 manifest digest and sizes, actual counts, new job IDs/status, rollback, per-criterion PASS/FAIL/PARTIAL/BLOCKED/STALE, final PASS_EVIDENCE/PARTIAL/FAIL/BLOCKED/STALE and actual source/service identity. No GitHub writes by agent, no extra PR. Central reviews original evidence and adjudicates closure; deployment is not closure.

Canonical friction ledger (preserve all events and actual effective command; no invented events):
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
For nonempty events include scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate; omitted_sensitive_values and COMMANDS_MATCH_HANDOFF. Record resolved shell/path errors without changing gate; stop material failure. Return conversational handback and archive; no second deployment or empirical campaign.
