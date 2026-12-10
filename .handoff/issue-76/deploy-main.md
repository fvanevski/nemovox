# Issue 76 — consolidated exact-main activation and fresh-process acceptance

Authority: operator authorized formal approval, squash merge, merged-main Verify and one reversible host deployment/fresh-process handoff. Central remains acceptance/closure authority. This is host integration, not substantive implementation or new research. Read target AGENTS.md and the current affected contracts. Do not edit tracked production source, dependencies, tests or validation. No PR, GitHub write, external service stop, new inference, model/weight download, or new semantic evaluation. Preserve all previous failed/inconclusive research and default-off #73 options. Reuse #73's accepted native/specialist inference at its actual producer identity; current task qualifies changed configuration/transport admission, deterministic bypass, fresh consumer and offline delivery, not new live model quality. If a material actual runtime defect or necessary change to architecture appears, stop and report, not substitute another model/endpoint.

## Immutable authorities
REPO=https://github.com/fvanevski/nemovox.git
OWNER=/workspace/nvidia-transcribe
OLD=4a0cb3e29b98a7026b0119148230a75d9397e28c
OLD_TREE=dc10658825a9e9fc68b05c517ce5d6fb13b1b2fe
TARGET=1bc9628dd40206ab68d3373ee86da080c0530d6a
TREE=a01332e8ff9d8929d0684b6a6a0ce82e9be65254
REVIEWED=1a4648895ce65d2ca8876cc97cc3ff0204008620
PR=77
APPROVAL=6283206856
PR_VERIFY=48464018388
MAIN_VERIFY=48584590467 (push main, 995 backend/Studio,16 frontend, locked build)
MAIN_BACKEND_LOG_SHA256=404abe524fad2ecaeaabd02e9eb5150880ce361c3af172ea2c8623c09e5a2301
MAIN_FRONTEND_LOG_SHA256=e6f5f5b472c7f4b8bf1e490fc4a2e1c5921dcb9197d12c8985b2d83ccc6fe095
Prior #73 acceptance https://github.com/fvanevski/nemovox/issues/73#issuecomment-7573226888. Accepted prior private archive SHA256 4513998f9acb147504f8f0ef81340dda4719cb6861e819253a43b153ae3da858 (19853 bytes), supplement SHA256 37c54eac0a48a603ddfe7d94a281879d21243092e5a8d6e8e70f8df8c6e28318. Prior invocation 0ce686fcfb334e548ed3a85a7795d54e, not a required current PID. Historical registry edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d, lifecycle 801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f, studio.env 24f6a5be1aab0d7942bd87bcb2d345440dce4f55cc7c7669f0487a58d8b30dd9, unit 118c256bc94768b52c2f286c8b3cbdc9cf28423718413bdd6e9e3ba2107342d3. Qwen4 binding 5474733b116557ae10f4928466ada052d76d9266d507d157e6a8ea8d84b73a56; execution fingerprint 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598; engine d6937ec4494504271832f45ed94e07230dcc6cfb43d1fab55da2936795913184, config 3e0fa315796ea0874836ff4d745d900af0026907b616a81cd234a11528cc4332, checkpoint 7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072; specialist manifest 491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca. Prior primary binding 1da458055c002a62cda334f79795516724d006c23ecdac1bd8de018a7de97e2c, fallback a70126513419f14c7b2647800442ffa475b8c45b999ee0ec0640191c65770b50. Compare actual observations with these anchors, do not infer current identity from prior receipt. A legitimate current installation advance is not already covered by old native proof; report exact drift for Central rather than assume equivalence.

## D1 Admission and private preimage BEFORE any activation
Run commands in /workspace/nvidia-transcribe (Bash for multiline scripts, not interactive exit-on-error; retain stderr/rc privately). Use native git, not rewritten or filtered proof. Existing owner .venv/bin/python and .venv-studio/bin/python; validate actual effective unit ExecStart/interpreter and CLI binding (no installing new env). Set:
```bash
cd /workspace/nvidia-transcribe
umask 077
OWNER=$PWD
OLD=4a0cb3e29b98a7026b0119148230a75d9397e28c
TARGET=1bc9628dd40206ab68d3373ee86da080c0530d6a
TREE=a01332e8ff9d8929d0684b6a6a0ce82e9be65254
RUN=$(mktemp -d /workspace/nemovox-76-deploy.XXXXXXXX)
mkdir -m 700 "$RUN/host-private" "$RUN/evidence"
PY="$OWNER/.venv/bin/python"
STUDIOPY="$OWNER/.venv-studio/bin/python"
UNIT=nemovox-studio.service
git remote get-url origin
git fetch origin main
git rev-parse HEAD HEAD^{tree} refs/remotes/origin/main
git status --porcelain=v1 --untracked-files=all
git diff --exit-code; git diff --cached --exit-code
git rev-parse "$TARGET^{tree}" "$TARGET^"
git diff --name-only "$OLD" "$TARGET" -- web pyproject.toml configs
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestamp -p ExecMainStartTimestampMonotonic -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecStart
ss -H -ltnp
```
Record exact RUN once, reuse. Require origin identity, authoritative main exactly TARGET, target parent OLD/tree exact; owner tracked-clean at OLD or TARGET (already advanced prove prior ff/reflog if available). Do not rewind for redundant proof; preserve untracked/ignored items, check potential checkout collisions. No active/queued jobs in API and disk, verify idle lease and absent selected journal; no residual owned model units/workers or unexpected port 8001. Verify loopback 8765 prior serving pid, effective cwd and actual command. Privately capture /proc/<pid>/environ (do not print/publish), relevant service env files and drop-ins, resolved registry/lifecycle/lock paths, effective StudioConfig.from_env using same effective environment and actual source. Use Python subprocess env dictionary from NUL-delimited proc bytes; never shell-evaluate arbitrary environment. Record hashes and private backups mode 0600, not values; do not mutate global manager environment. Quiescence is required at actual stop as well. If already different healthy target invocation, prove identity and compatibility before deciding whether restart is necessary; required fresh public consumer still must be established.

Inventory all current job IDs and state, job.json bytes, relevant retained contract/checkpoint/metadata/observations and rendered artifact file sizes/hashes, export receipts, uploads; compare exact pre/post. Never publish raw job records or dialogue. Count historical generic/refinement selectors from existing request metadata only, by backend/profile/language direction; do not open natural dialogue to assess historical use. Preserve all historical records. Capture actual export preservation preimage NOW: derive roots via StudioConfig.from_env()/studio_exports.export_roots from effective env; inspect actual job export_report.items destination paths and corresponding export directories, including all existing Nemovox-owned export directories under applicable configured export roots. Record bounded inventory of actual regular files and SHA256; absent/missing paths explicit, no symlink traversal, no scanning unrelated media trees. If configured roots are broad, enumerate only relevant application-owned directories/receipted destinations (and record exact scope, exclusions and rationale). Hash media exports streaming; no content shared. Include counts and comparison of original export receipts; no retrospective preimage. If relevant preimage can't be captured, BLOCK before mutation; report reason. Preserve prior web/dist manifest and compare all served HTTP asset bytes with installed files before stop. Capture private backups of current config/unit/env and dist, preserve original mode/owner. Compare prior accepted anchors; classify benign already-admitted source movement vs actual runtime/config drift.

## D1 candidate preparation and bounded migration (no live mutation yet)
Create isolated clean source worktrees for OLD and TARGET, using existing native Git and scratch root; if owner itself is at OLD, may still use isolated OLD to keep source readbacks independent. 
```bash
git -C "$OWNER" worktree add --detach "$RUN/old" "$OLD"
git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"
git -C "$RUN/candidate" rev-parse HEAD HEAD^{tree}
git -C "$RUN/candidate" status --porcelain=v1
cd "$RUN/candidate/web"
node --version
npm --version
npm ci
npm run build
```
Use existing admitted Node/npm; no dependency or lockfile changes. CI already ran frontend tests, no duplicate full suites. Build needed because api.ts/config-options.ts changed; cannot reuse #73 dist just because UI looks the same. Check package-lock and all tracked files untouched after build; inventory candidate dist relative filenames, size, sha256 (all assets, index.html); verify no symlinks and no missing references. Existing .venv/.venv-studio paths are used with absolute PYTHONPATH pointing at each isolated source, cwd at corresponding worktree. Verify actual module __file__ from that root. Do not build with outdated frontend source or deploy dev-server.

Using authenticated effective environment and original registry JSON (if no explicit file, do not create one without need), run OLD load_model_resources with the original env and obtain full role->adapter/name/fingerprint projection (including optional roles) and selected Qwen4 Qwen4Snapshot.observe(...).identity/receipt. For candidate construct a private staged copy; remove ONLY roles.source_refinement and roles.text_translation and entries with adapter=="openai_chat" formerly serving retired roles or now demonstrably unbound. Never remove another adapter or a still-referenced resource; fail closed if any conflicting retained reference. Keep every other resource object and role unchanged, including ASR/specialist manifest/optional acoustic/voice/vision aliases. Do not change paths, adapter, settings, checkpoint or endpoint, or globally remove credentials used outside Nemovox. If obsolete per-resource api_key_env in non-generic record, old adapter should already reject; investigate, do not auto-strip unrelated fields. Retired TEXT_BASE_URL/TEXT_MODEL (and already retired SWIFTU_BASE_URL/SWIFTU_MODEL, ASR_BASE_URL/ASR_MODEL if genuinely obsolete) may only be removed from the actual application-owned effective environment source after authenticating ownership; if inherited/shared, do not change global environment, use a bounded unit-local UnsetEnvironment override only if necessary and validated, with backup/rollback, no unrelated unit change. Preserve all other env bytes/semantics. If a private lifecycle config exists, require exactly {"version":1,"services":{}} for candidate; remove only mappings demonstrably for retired generic resources, never stop/remove their units or unrelated services. Unknown mapping/authority -> BLOCK. If already compatible leave file byte-identical. Use candidate env with temporary file path override NEMOVOX_MODEL_RESOURCES and NEMOVOX_LIFECYCLE_CONFIG only for admission. Compare retained role fingerprints exactly against OLD effective bindings (role names and visual alias preserved). Verify candidate rejects old generic role/adapter and endpoint/model substitution and invalid lifecycle mapping without inference. Authenticate Qwen4 runtime with Qwen4Snapshot.observe and check(source=True); compare old and candidate identity and prior accepted #73 anchors, specialist manifest actual SHA and required installed worker/checkpoint paths; inspect no model startup. Registry fingerprints intentionally preserve removed None credential slot. Record original/staged hashes, removed key names/adapter class counts, retained binding digests, effective env key differences only, and planned atomic writes. If no migration needed report NO_CHANGE. No broad host package updates or config rewrite. Preserve raw originals privately, never include in handback.

## D2 reversible activation
Recheck remote main, clean tracked owner, no active jobs, no active lease/journal, no competing writers, effective unit and config preimage unchanged. Stop only authenticated idle Studio:
```bash
cd "$OWNER"
systemctl --user stop "$UNIT"
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p Result
ss -H -ltnp
```
Require prior listener gone, no unexpected workers. If owner at OLD, on branch main run git merge --ff-only "$TARGET"; if detached exact OLD, git switch --detach "$TARGET"; no branch reset/force. If already exact TARGET, no movement. Verify tree/clean status. Promote only candidate dist via same-filesystem staged sibling directory and rename old web/dist to a unique retained backup, then rename staged candidate dist into web/dist; verify full candidate manifest before and after. Preserve previous #70 backup. Never overwrite unexplained files. Atomic sibling temp + fsync + os.replace for only approved private config/environment file replacements; preserve mode/owner and exact backups, verify staged bytes, readback. If actual unit/drop-in changed for app-local retired keys, systemctl --user daemon-reload; otherwise no unit change. No additional deployment controller. Start same original unit:
```bash
systemctl --user start "$UNIT"
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestamp -p ExecMainStartTimestampMonotonic -p WorkingDirectory -p ExecStart
curl --fail --silent --show-error http://127.0.0.1:8765/api/health
ss -H -ltnp
```
Bounded health poll (60s), verify actual new invocation/PID/time, actual cwd/interpreter/env and import roots, no extra listeners, loopback only. Capture actual effective env via proc again (private). Read every served asset via HTTP (index.html via /; other manifest relative paths via /relative), compare exact bytes to installed and candidate; require candidate changed index/js and no stale asset reference. Validate resource-status and translation-backends using fresh process, no model load. Rollback if activation fails: first quiesce new consumer and establish no active work/unknown ownership; restore exact old private bytes, original dist rename backup, switch tracked-clean owner to detached OLD without rewriting main if necessary, restore unit/drop-in with daemon-reload only if changed, start old service, verify old identities and healthy assets. Preserve all job data including failed new records. If unsafe rollback or unknown active state do not kill workers or overwrite journals; report BLOCKED with recovery material. Do not automatically try a second activation after material failure.

## D3 fresh public capability and zero-inference behavior
Use actual fresh API localhost 8765 with X-Nemovox-Request: 1 and Content-Type: application/json on POST. Do not copy raw responses into screened archive unless synthetic content only. Confirm /api/resource-status returns available ASR/review configured startable (ready false is expected); /api/translation-backends has exactly specialist with configured true, cuda:0. These are availability, not inference proof. Confirm actual candidate CLI help and fresh child import. Check default semantic config inactive, balanced specialist review, Qwen4 native wire default, source-copy route. Negative CLI subprocess cases using actual owner .venv Python, PYTHONPATH="$OWNER/src:$OWNER", cwd OWNER:
```bash
"$PY" -m nvidia_transcribe.cli generate-subtitles --recording-contract "$PARENT_RECORDING" --output-dir "$RUN/rejected" --translator openai_chat
"$PY" -m nvidia_transcribe.cli generate-subtitles --recording-contract "$PARENT_RECORDING" --output-dir "$RUN/rejected" --refinement off
"$PY" -m nvidia_transcribe.cli generate-subtitles --recording-contract "$PARENT_RECORDING" --output-dir "$RUN/rejected" --text-url http://127.0.0.1:9999/v1
```
Run each separately, expected rc2, no output dir created. Also --text-model, --fresh-refinement, --refinement-resource, --translation-resource, --translation-review-resource, --visual-inspection-resource (all with inert argument where required), assert actual parser rejects. For negative POST use existing parent asr/recording.contract.json within admitted media roots, source kind contract, task subtitles, options source_language fr, translator specialist and single retired option per request: translator openai_chat (with review off), refinement off, text_url, text_model, refinement_resource, translation_resource, translation_review_resource, visual_inspection_resource. Each HTTP422 with matching validation reason and no added job; fail closed if any admitted. No generic request can execute; if unexpectedly 202, stop further submissions, preserve actual job and avoid unsafe cancellation. Unknown input field alone is not a substitute for proving specific retired selector.

Use exact retained authored synthetic #73 parent cd197abb7c144cfb8cfed094e4e48fde (not natural media). JROOT derived from actual StudioConfig.from_env, PARENT_RECORDING="$JROOT/cd197abb7c144cfb8cfed094e4e48fde/asr/recording.contract.json". Authenticate recording SHA256 19c8ea827aa388deb0ed69844acb712d616c40091c42afcc2a97cc8df7511607, selected contract 36f7fb862df910132fc19f1e5a10d2a09b72456f3db102eb2d140b0e991219de, checkpoint 90db96e1b6cd93298ff8ad99696e654d644aef8adad89646cae10512a3ae5e19, parent complete and exact original prior accepted producer. If missing, do not generate new model results; return BLOCKED with available preserved evidence. Inspect historical job GET readback including old refinement=off request without revalidating it as new submission. If actual historical generic records exist, verify read-only public history and admission of any complete selected-English artifacts by current selected_snapshot/validate_physical_delivery (bounded one existing representative only, no mutation, no raw private text); legacy non-English or incompatible historical record is not current inference authority. Report actual compatibility; do not synthesize history.

D3a source-copy bypass, private scratch only: real CLI main invocation (no Studio new job), existing synthetic recording, --translator none --translation-review off --source-quality off --review-evidence off --review-evidence-per-batch 0 --source-language fr --target-language fr --formats srt,ass --ass-layout standard --output-dir "$RUN/bypass". Run via same owner interpreter/import and effective migrated env, with an isolated fail-closed Python launcher which calls cli.main with these actual args, patches only ModelLifecycle.worker, ModelLifecycle.endpoint, specialist_translation.translate_specialist, subtitle_pipeline.process_moss_media and subtitle_pipeline.managed_text_client to raise AssertionError on invocation (no responses mocked, no tracked edits). Use a fresh Python subprocess, capture original rc and guard count; no production test edits. Validate output source/timing/speaker/occurrence identity unchanged and selected text equals source; verify source-preserving projection, no review/MT/acquisition, actual output digests. If deterministic rendering requires target en for bypass, inspect actual source and correct mechanically to admitted source-copy config, do not label French output as English meaning; report correction. Keep original failed attempt if any. All files in scratch not Studio job root.

D3b exactly one public offline child using retained parent (no export):
POST /api/jobs/cd197abb7c144cfb8cfed094e4e48fde/rerender
{"contract_sha256":"36f7fb862df910132fc19f1e5a10d2a09b72456f3db102eb2d140b0e991219de","options":{"formats":["srt","ass"],"ass_layout":"standard","target_cps":18.0,"min_display":1.2}}
Require 202 then poll GET /api/jobs/{child} until complete (max 120s observation; if still active preserve, don't resubmit). Track actual child CLI argv/import/cwd via fresh process if possible and job logs/receipt, no raw dialogue archive. Verify selected_snapshot, validate_physical_delivery and verify_offline_delivery(child_root, child_record["rerender"], child_record["request"]["options"]["formats"]) with actual candidate imports. Compare exact contract/observations bytes/absence, parent unchanged, recorded asr/source_quality/translation/review skipped, render complete, zero export execution. Compare API review limit1 receipt and pagination with parent current native checkpoint readback, stale receipt 409, raw checkpoint GET denied 404, public actual artifact hashes match emitted receipt. Compare child SRT/ASS with prior #73 offline child 87742802a8d647bba8b1479a00b177be when options match, report any exact byte differences; no requirement of unjustified cross-stem identity. Use current canonical APIs not self-authored substitute. Verify read-only retention. Frontend served fresh build + minimal actual local browser if already available, check no stale refinement payload, history/read-only/offline controls render; do not install browsers or add a second job solely for screenshot. CI already validates frontend logic; absence of browser automation is a recorded supporting evidence limitation.

## D4 preservation and no acquisition
During D2-D3 capture bounded systemd user units, port 8001/8765, process observation and nvidia-smi GPU usage before/during/after, actual lock state and journal absence; observe owned worker/unit start evidence (journal timestamps/systemd logs for invocation interval) not just final state. Existing unrelated GPU processes untouched. No new model launch intended: zero observed owned acquisitions, no inference on negative/CLI bypass/rerender. Report actual observation limitations. Compare every preexisting job.json, artifact, uploads, relevant export preimages and receipts from D1, no removed/changed original data; only one new Studio child permitted, no exports from it. Check current service invocation still same as D2, target tree/remote unchanged, original untracked preserved; exact retained resource binding/engine/config/checkpoint and specialist manifest admission unchanged, config bytes changes exactly approved migration. Preserve actual prior dist/config/rollback backups privately. No expected fixed job count; bind actual pre/post. No model download, original data removal, lease/journal clearing, or unrelated service mutation. Any preservation deviation -> identify, preserve evidence, report; no restoration from fabricated prior state.

## D5 evidence matrix and delivery
Private RUN/evidence only screened JSON/ledger. Produce:
- admission.json (D1 source/tree, actual preflight and prior anchor comparison, role/selector historical metadata counts, preimage commitments, export preimage scope and counts, quiescence).
- migration.json (D1/D2 original and candidate private hashes, exact removed keys/counts, before/after role fingerprints, actual Qwen4 receipt identity/asset digests and specialist manifest, actual env key change, lifecycle validation, rollback backups commitments; no secret paths/values).
- deployment.json (D2 actual stop/start rc, new invocation/PID/time, interpreter/import identity, remote/owner/source/tree, locked candidate build rc and tool versions, dist and served full manifests, rollback disposition).
- public-capability.json (D3 real resource and backend status, each rejection request label/rc/status/error category and no job allocation, historical read path, default/disabled admission, browser observation if available, CLI bypass guard and actual source identity/delivery proof).
- offline-delivery.json (D3 parent and child IDs/contract/checkpoint/observations commitments, physical output digests and receipt, API review/retention/stale/checkpoint denial, actual stage history, parent unchanged).
- preservation.json (D4 complete comparison of pre/post historical job records and retained artifact digest classes, upload and export directory/receipt scope and comparison; include per-file relative or opaque hashed path keys, actual pre/post digests, counts, explicit missingness; preimage MUST precede changes).
- runtime-lifecycle.json (D4 actual pre/during/post lease/journal/unit/port/process/GPU evidence; distinguish observed absence from universal negative claim; no raw env or request logs).
- friction.yaml (canonical ledger below).
Manifest.json schema nemovox-issue76-deploy-evidence/v1 with TARGET/TREE, OLD, reviewed head, actual instruction carrier/tree/blob, verification run, producer identity, D1–D5 statuses, archive privacy class, list of every payload relative path, size and SHA256, omissions and status reasons. Exactly 9 regular members (8 payloads+manifest) on complete success, no unsafe paths/links/duplicates or private raw data. On failure/partial produce actual subset with explicit missingness. Hash actual manifest payloads, create tar.gz from explicit member list in evidence directory, mode0600; verify archive safely via Python tarfile (no extraction of unsafe paths), compare all bytes/digests against manifest, compute archive SHA256 and size. Output absolute RUN/nemovox-76-deploy-evidence.tar.gz for operator attachment. Keep original private backups/raw evidence outside archive, no GitHub push. Never publish private media, natural dialogue, raw checkpoint, full env, credentials, logs with reversible tokens, raw requests/responses or weights. Use actual screened metadata/digests, no self-generated PASS without evidence. Return one conversational handback with D1–D5 PASS/FAIL/BLOCKED/PARTIAL, FINAL=PASS_EVIDENCE|PARTIAL|FAIL|BLOCKED|STALE, exact identities, config disposition, public results, preservation counts including exports, rollback state, archive size/SHA256/member digests and canonical friction. Stop; no issue closure or further inference. Ordinary host path/shell/config mechanics can be corrected narrowly within defined scope; log actual errors and corrections, preserve original evidence, escalate source/semantic or authority defects. No duplicated full CI, no unbounded retries.

Canonical friction schema (every event; no hidden omissions):
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "<yes|no>"
  events:
    - scenario: "<bounded scenario>"
      requested_shape: "<sanitized requested command>"
      effective_shape: "<actual command|same-as-requested|unknown>"
      rewrite_provenance: "<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>"
      event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>"
      execution_effect: "<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>"
      correction_or_annotation: "<bounded decisive error/correction>"
      replacement_shape: "<corrected command|none>"
      recipe_reference: "<GHDEV-10 key|none>"
      resource_reference: "<used reference|none>"
      contract_conflict: "<yes|no|uncertain>"
      durable_gap_candidate: "<yes|no|uncertain>"
  omitted_sensitive_values: "<yes|no>"
COMMANDS_MATCH_HANDOFF: "<yes|no>"
```
Empty ledger:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
