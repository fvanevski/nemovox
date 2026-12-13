# Issue #86 — merged-main deployment and fresh-process acceptance

## Authority, scope and immutable identities

Operator expressly authorized approval, squash merge, merged-main Verify, one deployment with qualified automatic activation, fresh-process operational acceptance and Central closure after acceptance. This is the one host-bound **Build-equivalent deployment and observation** campaign (remote-inference Codex CLI; Antigravity or Claude Code equivalent). The affected fresh process is Studio, not the agent. Preserve distinct deployment and fresh-process evidence within one campaign. Central owns final adjudication, source remediation, GitHub writes and issue closure.

- Repo fvanevski/nemovox; OWNER=/workspace/nvidia-transcribe; unit nemovox-studio.service; loopback Studio 8765. Authenticate actual unit, interpreters, effective paths and service environment before action.
- Prior accepted live #80: 50f1f53213d5b45f50961ca4342cc761e6a9597e, tree 303beacd7a3020a699243d33912d9019ec211a7c, [acceptance](https://github.com/fvanevski/nemovox/issues/80#issuecomment-7661529285). Immediate pre-merge main 6a325c29e4efb9112a4b50425edbee9415e14ce1 differs from that commit only in AGENTS.md. Both accepted source preimages are admissible; authenticate actual live installation and current checkout, not just HEAD.
- Reviewed PR #87 head 1f7c0ab8924bb90db9f5466e9a1c53e0826af9c0; tree f16229634d425e4aa71ec9f60bc0e60a4ecc17a3; APPROVED review 6316982459; PR Verify 49055082628, late Codex completed without findings (7664213637). Squash merged to TARGET=25a87b80cc9c9c87894344088e65c0226b7b3fd9; TREE=f16229634d425e4aa71ec9f60bc0e60a4ecc17a3; sole parent 6a325c29e4efb9112a4b50425edbee9415e14ce1.
- Trusted [merged-main Verify 49055795202](https://github.com/fvanevski/nemovox/actions/runs/49055795202), push main, exact TARGET, success: 1100 backend/Studio, 16 frontend, compile/import/diff/build. Complete normalized log SHA256 8f1581c350531e3d0fc9e872cceec0217778d25d268816ec46976db8924b8ed3.
- Carrier is the separately authenticated post-merge issue/86 instruction commit/tree/blob specified in kickoff; **deploy TARGET main, never carrier**. No new PR, main write or issue closure by local agent. Verify carrier differs from reviewed head by this instruction file only.
- Read TARGET AGENTS.md, docs/ADAPTIVE_MECHANISM_SELECTION.md (final P1 disposition), docs/model-resources/CONFIGURATION.md and LIFECYCLE.md. Activate only M7 report-only guarded auto, M13 guarded dual-format dwell, M14 feasible English SRT breaks; M6 compatible reuse unchanged. M15 remains explicit false/omitted off; no measured-comparison route. P1/P2/P3 deferred, no experiment, new proposals beyond ordinary review, automatic semantic escalation or revived #80 rejected mechanisms. Native witness is operational, not a fresh quality comparison.
- No source/test edits, dependency upgrades, new model installations, host configuration beyond exact application-owned registry migration and frontend build, external GPU stops, Hindsight/LiteLLM probes or mutations, 8001 route calls, new inventory research, user-data cleanup or history rewrite. No source-recovery/ASR/visual/acoustic inference in witness. Preserve existing budgets and safety guards.
- Use previously accepted #80 mechanics for preservation/activation: exact historical instruction a836d3de8800230cf1181131718c254185e7a4de:.handoff/issue-80/deploy-main.md, blob 19ee21d544d8f07a7dae4d8a84e8c98b7d4a35ce (read via git show if available, or pinned GitHub blob). Only its D1 preservation-map method, same-filesystem dist promotion/rollback and D5 private evidence method apply; this document overrides all its old targets, ports, registry, defaults and witness. No replay of #80 campaign.

## D1 — actual preimage and preactivation

Use Bash, quoted paths, actual producer exit codes. Use effective harness command wrapper only if required; preserve full identity and receipt output. From owner, authenticate origin first, then fetch exact selectors:

    cd /workspace/nvidia-transcribe
    umask 077
    OWNER=$PWD
    TARGET=25a87b80cc9c9c87894344088e65c0226b7b3fd9
    TREE=f16229634d425e4aa71ec9f60bc0e60a4ecc17a3
    BASE=6a325c29e4efb9112a4b50425edbee9415e14ce1
    DEPLOYED80=50f1f53213d5b45f50961ca4342cc761e6a9597e
    UNIT=nemovox-studio.service
    PY="$OWNER/.venv/bin/python"
    STUDIOPY="$OWNER/.venv-studio/bin/python"
    git remote get-url origin
    git fetch origin refs/heads/main:refs/remotes/origin/main
    git rev-parse refs/remotes/origin/main "$TARGET^{tree}" "$TARGET^"
    git status --porcelain=v1 --untracked-files=all
    git diff --exit-code
    git diff --cached --exit-code
    git rev-parse HEAD
    gh run view 49055795202 --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs,url
    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecStart
    ss -H -ltnp 'sport = :8765'
    ss -H -ltnp 'sport = :18082'
    ss -H -ltnp 'sport = :8001'
    nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv

Require exact origin, target/parent/tree, CI success, clean tracked owner at BASE or DEPLOYED80, main or detached. Already-target checkout admissible only with authenticated actual preimage and existing activation state; do not rewind or replay promotion solely for evidence. Preserve four prior untracked entries and any subsequently legitimate user files, block untracked collisions. Authenticate actual service interpreter/cwd/imports/dist and current PID/invocation. No concurrent job submissions during deployment. Capture old service /proc/PID/environ privately NUL-delimited, never shell-eval; use Python subprocess env dict from actual environment for resource/config and import probes; do not print secrets. Require no active/queued jobs, no owned workers, no 18082 listener/connections, no selected ownership journal; check canonical lock_path and selected_journal from ModelLifecycle using actual env. Positive momentary nonblocking exclusive flock on existing regular owner-only lock (O_NOFOLLOW, release immediately), with journal absent while held; repeat immediately pre-stop. If lock missing record absence and other owner checks, never create fake historical observation. Do not manually delete/recover unknown journal. Port 8001 may be occupied by legitimate resident service; never inspect by HTTP, stop or adopt it. Operator intentionally unloads resident model for witness capacity; record before/after and do not operate that service. Require >=27000 MiB free before Qwen4 admission; existing embeddings and other nonowned processes can coexist. No GPU eviction.

    RUN=$(mktemp -d /workspace/nemovox-86-deploy.XXXXXXXX)
    mkdir -m 700 "$RUN/host-private" "$RUN/evidence"
    git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"
    WT="$RUN/candidate"
    git -C "$WT" rev-parse HEAD 'HEAD^{tree}'
    git -C "$WT" status --porcelain=v1

D1 required preimage BEFORE mutations: actual all old job records, retained files (incl pending/terminal markers), upload files, receipted export files/directories under effective roots including explicitly absent destinations; stable opaque path keys, size/hash/presence and complete inventory, same algorithm pre/post; no symlink traversal or unrelated root scan. Resolve StudioConfig.from_env and actual export receipt schema, dedup destinations but retain counts. Preserve job/output bytes, not just counts; capture original service unit/drop-ins/env, config and asset manifest; private backup old dist and registry with original modes. Existing old jobs may be failed/deferred; do not alter them. Capture original #86 failure archive /tmp/nemovox-issue86.JsII7bKG/issue86-pressure-evidence.tar.gz if still present, expected 82410 B SHA256 7b106bef8ee66a72de23ffbd2161a8e48bac8a3316032fef692fbf2b82fb621d, and original fr-equivalent/auto/.checkpoint.json.ninfer-inflight (250 B, sha 323d80fa4c837c837ac7c1d6790abbcf27b016f7425d1895d33782ad4b784108) relative to same original scratch (verify actual path from prior manifest; if missing report absent, no recreation). Preserve all prior research scratch/artifacts without reading unrelated private data. Earlier evidence independently authenticated by Central; unavailable original host copy is a disclosed supporting limitation, not a license to reconstruct it. Unavailable preservation preimage for deployed application-owned data blocks mutation.

### Registry and runtime — staged exact migration

Use actual effective NEMOVOX_MODEL_RESOURCES from service and CLI; prior accepted path OWNER/configs/model-resources.local.json. If CLI and Studio differ, verify both before changing; don't change another configuration or overwrite unexplained drift. Expected original SHA256 d252e78723987fb578efb3b7dc6d02747a3373c6b750684b66f3fe4cb2d56b47. Expected migrated bytes (same JSON indent=2 newline as qualified private copy) 21cb005482b2d28fd894cc971e897c239d1a0a60b92b4fa6ae47803c01e50351. Only /resources/qwen4_local/endpoint changes 8001 -> 18082. Preserve all other values, role mappings and visual inheritance, actual owner/mode. No new key in registry; TOML template unchanged. Existing lifecycle SHA256 801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f; specialist manifest 491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca. Authenticate all prior config/binding fingerprints; classify unknown drift before activation.

Set REGISTRY to actual service-effective file after verifying it is the accepted app-owned file, regular, owner-only, single link (no symlink). OLD_REGISTRY default as above; use actual effective value if proven. Create backup and candidate with existing Studio Python, read back only public identity, no raw content output. Candidate validation from WT, with actual service env and explicit candidate path, not owner imports. The following deterministic command uses admitted prior exact bytes:

    cd "$WT"
    PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 "$STUDIOPY" - "$REGISTRY" "$RUN/host-private" <<'PY'
    import copy, hashlib, json, os, stat, sys
    from pathlib import Path
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.qwen4_runtime import Qwen4Snapshot
    from nvidia_transcribe.selected_models import QWEN4_ENDPOINT
    p, scratch = map(Path, sys.argv[1:])
    st=p.lstat()
    assert stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and not st.st_mode&0o077
    sha=lambda b:hashlib.sha256(b).hexdigest()
    raw=p.read_bytes()
    assert sha(raw)=="d252e78723987fb578efb3b7dc6d02747a3373c6b750684b66f3fe4cb2d56b47"
    before=json.loads(raw); after=copy.deepcopy(before)
    q=after["resources"]["qwen4_local"]
    assert q["endpoint"]=="http://127.0.0.1:8001/v1"
    q["endpoint"]=QWEN4_ENDPOINT
    candidate=(json.dumps(after,indent=2)+"\n").encode()
    assert sha(candidate)=="21cb005482b2d28fd894cc971e897c239d1a0a60b92b4fa6ae47803c01e50351"
    for name,data in (("registry-before.json",raw),("registry-candidate.json",candidate)):
        fd=os.open(scratch/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
    reg=load_model_resources(scratch/"registry-candidate.json")
    review=reg.resolve("translation_review",require_local_paths=True)
    assert review.endpoint==QWEN4_ENDPOINT
    assert review.fingerprint()==reg.resolve("visual_inspection").fingerprint()=="1a890d710f0256989f15302e439f50b70c21ff736dbedab692301952a650a0c6"
    snap=Qwen4Snapshot.observe(review)
    snap.check(source=True)
    receipt=snap.receipt()
    assert receipt["identity"]=="48e41ab10114527dc2193915b9e005e1ac41dcf32b1efa677b0632682e456a2f"
    assert {k:v["sha256"] for k,v in receipt["files"].items()}=={
      "engine":"d6937ec4494504271832f45ed94e07230dcc6cfb43d1fab55da2936795913184",
      "config":"3e0fa315796ea0874836ff4d745d900af0026907b616a81cd234a11528cc4332",
      "checkpoint":"7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072"}
    assert p.read_bytes()==raw
    print(json.dumps({"before_sha256":sha(raw),"candidate_sha256":sha(candidate),
       "binding":review.fingerprint(),"runtime_identity":receipt["identity"],"files":receipt["files"],
       "declared_context_limit":receipt["declared_context_limit"]},sort_keys=True))
    PY

Use actual effective environment for this subprocess (only required known nonsecret env exported or subprocess env supplied, no eval). Record exit, receipt and private backup path. Expected asset identities taken from accepted six-session continuation; source-to-binary provenance remains unverified. If installed runtime or binding differs, stop before mutation and return actual observed drift for Central scope adjudication; do not downgrade/replace models. If already-migrated registry exact digest, authenticate previous backup and actual old/live pair; do not run the migration script again. Unexpected bytes/locations blocked. Compare old resource roles under OLD source and new resource roles under WT; only review and inherited visual fingerprint change. No resource acquisition in config probes.

Build locked frontend on candidate (no Python installs):

    cd "$WT/web"
    node --version
    npm --version
    npm ci
    npm run build
    git -C "$WT" diff --exit-code
    git -C "$WT" diff --cached --exit-code

Record actual producer exits, logs and exact dist inventory. Verify import identity of WT using existing CLI and Studio interpreters (PYTHONPATH="$WT/src:$WT"), validate registry/roles and effective Options, no inference. Compare old served asset manifest and all referenced GET bytes to installed old dist. Preserve old dist in same-filesystem unique backup location; stage new dist sibling, verify exact candidate manifest. No unit/daemon configuration changes. Keep all rollback material.

## D2 — activate source/config/asset pair, then observe new consumer

Recheck remote main, current actual service, tracked clean owner, preservation preimage, idle jobs and lease/journal, no owned workers/listener 18082. Stop ONLY idle Studio, verify old PID/listener gone. Fast-forward clean main to TARGET using git merge --ff-only "$TARGET" (from owner); if detached accepted old use git switch --detach "$TARGET"; already exact TARGET no move. Verify actual HEAD/tree. Do not change remote or delete branches.

Promote registry using same-directory owner-only temporary file, fsync + os.replace, expected original digest before write and candidate hash after, preserve mode. Run from OWNER with explicit actual paths:

    cd "$OWNER"
    PYTHONPATH="$OWNER/src:$OWNER" "$STUDIOPY" - "$REGISTRY" "$RUN/host-private/registry-before.json" "$RUN/host-private/registry-candidate.json" <<'PY'
    import hashlib, os, stat, sys, tempfile
    from pathlib import Path
    from nvidia_transcribe.model_resources import load_model_resources
    p, backup, candidate=map(Path,sys.argv[1:])
    digest=lambda b:hashlib.sha256(b).hexdigest()
    st=p.lstat(); raw=p.read_bytes(); new=candidate.read_bytes()
    assert stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and not st.st_mode&0o077
    assert raw==backup.read_bytes() and digest(raw)=="d252e78723987fb578efb3b7dc6d02747a3373c6b750684b66f3fe4cb2d56b47"
    assert digest(new)=="21cb005482b2d28fd894cc971e897c239d1a0a60b92b4fa6ae47803c01e50351"
    fd,name=tempfile.mkstemp(prefix=".nemovox86-",dir=p.parent)
    with os.fdopen(fd,"wb") as f:
        os.fchmod(f.fileno(),stat.S_IMODE(st.st_mode)); f.write(new); f.flush(); os.fsync(f.fileno())
    stable=lambda v:(v.st_dev,v.st_ino,v.st_mode,v.st_uid,v.st_gid,v.st_nlink,v.st_size,v.st_mtime_ns,v.st_ctime_ns)
    assert stable(p.lstat())==stable(st) and p.read_bytes()==raw
    load_model_resources(name)
    os.replace(name,p)
    dfd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(dfd)
    finally: os.close(dfd)
    assert p.read_bytes()==new
    assert load_model_resources(p).resolve("translation_review").endpoint=="http://127.0.0.1:18082/v1"
    print("REGISTRY_PROMOTION=PASS",digest(p.read_bytes()))
    PY

If actual already-migrated state authenticated, keep equal bytes; no repeat. The pre-replace comparison excludes atime only (reading may update atime); device/inode/mode/uid/gid/nlink/size/mtime_ns/ctime_ns and bytes remain binding. Do not run a second replace after ambiguous write. Read back actual registry and role fingerprints. Promote exact new dist from verified same-filesystem sibling, rename old dist to unique retained backup and staged dist to live path. Record hashes and actual promotion. No delete of old dist.

    systemctl --user start "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p WorkingDirectory -p ExecStart
    curl --fail --silent --show-error http://127.0.0.1:8765/api/health
    ss -H -ltnp 'sport = :8765'

Allow bounded 60s health readiness, no repeat start. Prove new invocation/PID/start after source/config/assets activation; loopback listener owned by actual new Studio process. Compare actual effective env stable relevant values (hashes, no raw secret values) and unit file bytes; prove actual cwd/interpreter, owner module origins via fresh processes and actual CLI child in D3. GET / and all referenced served assets, exact bytes/hashes match new dist. GET /api/resource-status and /api/translation-backends; no model start or errors, configured specialist and new owned binding, no inference just for status. Preserve existing job inventory.

If deployment itself fails before a new witness, restore authenticated old source/config/dist pair safely: stop only positively idle owned Studio, retain failed candidate dist/registry, switch clean owner to detached actual prior accepted commit without rewriting branch, atomic restore original registry bytes/mode and original dist from backup, start same unit and verify old health and bytes. No second activation after material failure. If a job or unknown attempt exists, do not stop or roll back across active ownership; return BLOCKED/PARTIAL with evidence, preserve journal. On witness failure after verified activation, retain failed job, do not automatically roll back or repeat inference; Central adjudicates. No change to resident route or services during rollback.

## D3 — one bounded ordinary public job and one offline child

Operational exposed authored French fixture, deliberately same meanings as #80 acceptance, no independent semantic benchmark. Freeze once, not outcome-selected. Two isolated occurrences, no actual audio/MOSS recognition claim. Use new fixture folder under admitted OWNER/outputs, not existing job. Source generation metadata is construction only:

    cd "$OWNER"
    FIXTURE=$(mktemp -d "$OWNER/outputs/issue86-activation.XXXXXXXX")
    export FIXTURE
    PYTHONPATH="$OWNER/src:$OWNER" "$PY" - <<'PY'
    import json,os
    from pathlib import Path
    from nvidia_transcribe.moss_recording import build_native_recording,validate_moss_contract
    c=build_native_recording({"path":"issue86-authored-activation.wav","duration_s":15.0},
      "fr",{"model":"authored-operational-fixture-not-recognition"},
      {"text":"[1][S01]Il faut absolument partir avant la fermeture du pont.[3.1][10][S01]Merci.[12.1]",
       "generated_tokens":120,"max_new_tokens":4096,"prompt_len":200,"max_input_tokens":131072},
      15.0,"authored-fixture-no-audio")
    validate_moss_contract(c); assert len(c["utterances"])==2
    (Path(os.environ["FIXTURE"])/"recording.contract.json").write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding="utf-8")
    PY

If effective roots don't admit this folder use unique directory inside actual admitted app-owned media root, no policy relaxation. Capture fixture hash, actual default Options/RenderOptions/SemanticProcessingConfig serialization and render_args, prove M7/M13/M14 None/omitted auto, M15 false, ordinary selector unchanged. Negative API tests with same fixture: explicit caption request with review off; M15 true plus practical/staged with dwell false; same M15 with only SRT; M15 without practical/staged. Require HTTP422 and no job allocation, check before/after each. Unexpected success stops; do not silently cancel/retry. Do not use old default-off assumptions.

Valid single job, prepare private JSON with actual fixture path, no semantic_processing or schedule_aware_dwell or constituent_srt_lines keys; no export. Render settings fixed for meaningful observation, not tuned after output:

    {"source":{"kind":"contract","value":"ACTUAL_FIXTURE/recording.contract.json"},"task":"subtitles","options":{"source_language":"fr","target_language":"en","translator":"specialist","translation_review":"balanced","style":"natural","source_quality":"off","review_evidence":"off","review_context":"bilingual","review_evidence_per_batch":0,"formats":["srt","ass"],"ass_layout":"standard","max_chars":42,"max_lines":2,"min_display":0.6,"max_display":2.1,"target_cps":12.0}}

Use actual path and JSON serialization. Do not turn on M15 or practical selection. POST once from fresh service:

    curl --silent --show-error -o "$RUN/host-private/witness-submit.json" -w '%{http_code}' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$RUN/host-private/witness-request.json" http://127.0.0.1:8765/api/jobs

Require 202, actual ID, observe GET /api/jobs/{id}, actual child PID/argv/cwd/interpreter, exact effective CLI settings, concurrent bounded status/history reads during metadata transitions. Existing canonical one specialist batch, objective failure-only PLaMo; ordinary Qwen4 proposal and comparison if changed. No added calls, no model settings changes or resubmission. Observe within 900s; if active beyond bound return PARTIAL with live ownership state, don't terminate or replay. Record actual GPU/lifecycle/port observations before/during/after. Native stage must acquire only 18082 with session_bearer, exact runtime identity, health200, missing/wrong credentials401 on /v1/models, /v1/messages, /v1/chat/completions and authenticated models200, actual native attempt identity/usage/terminal/no pending unknown, automatic release/GPU owned restoration, no other units/clients. Native receipt authority is translation_review.owned_selected_stages and native_attempts with exact source/model/response binding. Preserve native logs in place if failure; normal release deletes private scratch by design. Do not bypass normal cleanup, dump session key, or demand deleted raw logs. Actual fresh canonical receipt/log correlations and prior six-session retained log evidence suffice for respective scopes. If no comparison needed because proposals identical, record legitimate canonical bypass, not invented comparison. Require at least one actual settled owned native review attempt. No M15 budget, no P1 or new semantic stage. Assess actual English against two authored source meanings (must leave before bridge closes; thanks); no material semantic/authority regression, no universal efficacy/CPS-gain requirement.

Validate selected_snapshot, validate_moss_contract/source identity, actual primary MT/selected text, owner/time conservation, validate_physical_delivery, replay_comparisons/review_page as applicable. Both SRT/ASS bytes + metadata and physical inventories. Actual M7 admission auto/no_observed_visual_receipts, no new acquisition, no speech claim. M13/M14 auto summaries actual applied/bypassed reasons; no requirement these specific generated translations produce positive opportunity; deterministic installed positive controls below demonstrate applicability. Verify public /api/jobs/{id}/preview summary equals metadata, current artifacts, /review?limit=1 and receipt-bound pagination if available, stale receipt409/raw checkpoint404. Recompute actual receipt from contract/checkpoint hashes according to current source. No exports. Preserve original parent checkpoint and contract hash.

Exactly one offline child, same render settings, omitted mechanism overrides, actual selected contract SHA256. POST /api/jobs/{id}/rerender with headers as above; request {"contract_sha256":"ACTUAL_SHA","options":{"formats":["srt","ass"],"ass_layout":"standard","max_chars":42,"max_lines":2,"min_display":0.6,"max_display":2.1,"target_cps":12.0}}. Poll 120s, no replay. Validate actual child binding via verify_offline_delivery(child_root,child_record["rerender"],child_record["request"]["options"]["formats"]); exact selected parent/child bytes, inherited receipt, original checkpoint unchanged, actual physical SRT/ASS + metadata/lineage/preview, explain any byte difference (ASS Title etc.), auto mode, no inference/ASR/MT/review/acquisition, no export, no owned GPU/endpoint acquisition. No requirement all historical review checkpoints be compatible with changed resource identity; historical viewing/offline paths preserve actual supported evidence, never replay unknown intents.

Positive deterministic installed consumer checks (same deployed source, existing interpreter; no GPU or external calls, no full suite repeat). These actual CPU fixture paths demonstrate M7 positive and bypass/zero-call equivalence, M13/M14 feasible/impossible/off/auto and actual CLI/Studio offline, prior opt-in dependency and public summary:

    cd "$OWNER"
    PYTHONPATH="$OWNER/src:$OWNER" PYTHONDONTWRITEBYTECODE=1 "$STUDIOPY" -m pytest -q -ra \
      tests/test_schedule_dwell.py::test_studio_render_options_and_actual_offline_job \
      tests/test_schedule_dwell.py::test_real_physical_delivery_and_disabled_equivalence \
      tests/test_constituent_srt_lines.py::test_studio_offline_constituent_pair_with_dwell \
      tests/test_constituent_srt_lines.py::test_actual_render_language_not_output_filename \
      tests/test_recording_review.py::test_independent_caption_gap_report_and_zero_call_toggle \
      tests/test_semantic_processing.py::test_unqualified_measured_pressure_is_not_an_automatic_semantic_route \
      tests/test_studio_api.py::test_preview_and_artifacts_follow_latest_render_not_stale_files \
      tests/test_studio_api.py::test_scope80_independent_gap_and_pressure_config

Record actual producer rc, log and test count. No monkeypatch of production service, no new source/test modifications. Browser if already available, optional, do not install; verify fresh served assets and controls; no pretend DOM inspection.

## D4 — preservation, end-state and stopping rule

Repeat complete D1 maps with same keys, compare each original record/file/destination presence/hash, only new fixture and two new jobs expected (negative submissions allocate none); no uploads/exports. Revalidate owner exact source/tree and remote main, actual live invocation, candidate/installed/served dist identity, stable effective env/unit bytes, final registry and role fingerprints, prior config hashes, Qwen4 observed identity, original failure archive/marker if available. Actual idle lease and no selected journal/owned workers/listener or connections 18082. Terminal native receipt is expected durable evidence; **no unresolved pending intent** in new job, not a requirement to delete terminal marker. Preserve historical unknown intent. Nonowned GPU process identities and memory observations, resident route unchanged within actual observed boundary. Leave resident model operator-controlled. No mutation of Hindsight/LiteLLM. Keep old dist, registry backup, scratch and worktree until Central accepts. No extra experiment or repeated witness to force positive application. If any required criterion fails, return actual terminal status and evidence; no issue closure.

## D5 — private evidence handback

Required matrix (actual observation/command exit and timestamp, exact identity/comparison, missingness):
- D1 admission.json, original preimage maps, config/binding/runtime hashes, lock and owner identity, candidate build receipt/log and dist manifest; original backup bytes/env/raw paths stay host-private.
- D2 deployment.json, actual prior/new invocation and process identity, source/config/dist readbacks, served asset hash comparisons, health, actual promotion/rollback and registry edit inventory (one field) and before/after digest. Include source identity and actual consumer imports/child binding; fresh-process observation distinct from disk proof.
- D3 public-capability.json and offline-delivery.json, focused-tests.log, actual screened API requests/responses/preview/receipt pages, exact authored fixture, selected source/MT/English and physical SRT/ASS bytes, report/checkpoint commitments plus visible receipt-bound projections, actual owned lifecycle/attempt receipts incl cost and readiness/auth/release, actual no-inference child and equality checks. Only authored fixture text safe to share privately, no historical private dialogue. Use canonical actual validators and record their results, not agent summaries alone. Explicitly mark unavailable raw native logs (normal deletion) rather than fabricate. Never export raw hidden thought, generated token sequences, session credentials, TOML, registry or environment. Raw host checkpoints/logs stay local; retain exact hashes and bounded visible projections, not claimed reconstruction from projections.
- D4 preservation.json and both individual pre/post maps, actual differences/new inventory; runtime-lifecycle.json (owner/lock/journal/ports/GPU and actual release), original archive/marker comparisons, no pending new attempts. Explicit scope/limitations.
- D5 manifest.json and friction.yaml. Pack only allowlisted screened relative regular files under evidence, no symlinks/traversal/duplicate entries, original size/hash for every payload, criterion association, exact main/tree/review/Verify/carrier identities, D1-D5 statuses and explicit missingness. Verify archive members and individual hashes independently with Python tarfile. Mode0600 archive "$RUN/issue86-deploy-private.tar.gz", private attachment in Central chat, never GitHub. Return archive SHA256/bytes/manifest hash, actual job IDs/statuses, receipts, final PASS_EVIDENCE/PARTIAL/FAIL/BLOCKED/STALE, deployment/rollback/acceptance boundaries and any evidence gaps. No new PR or GitHub writes by agent. Central performs final acceptance and closure.

Canonical COMMAND_SHAPE_FRICTION ledger:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Nonempty events include scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate; actual harness and task IDs, producer rc. Ordinary mechanical errors before mutation may be corrected without handback; source defects, ambiguous mutation/unknown native outcome, material drift and authority conflicts stop. Long-running job/command once, preserve actual task ID and terminal exit, no redispatch on interface timeout. Stop after evidence delivery.
