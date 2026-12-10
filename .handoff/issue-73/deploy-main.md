# Issue #73 — merged-main activation and fresh-process acceptance

## Authority and boundaries

Operator-authorized single reversible host activation and consolidated fresh-process acceptance. Antigravity CLI build-equivalent host role (same harness as Slice 9 and #70). Not a development assignment. Central owns implementation, semantic adjudication, review, final acceptance and tracker disposition. No new PR, source edits, dependency changes, downloads of models, registry/lifecycle migration, default promotion, service eviction, unrelated cleanup, history rewrite, or issue closure. Routine command/path/import/build/permission recovery and authenticated application deployment/rollback allowed. Preserve all evidence, failures, jobs, uploads, assets and original media. Do not run historical live assessor or old S9 research commands.

TARGET=4a0cb3e29b98a7026b0119148230a75d9397e28c
TREE=dc10658825a9e9fc68b05c517ce5d6fb13b1b2fe
OLD=a82103d8b38616b556eb6049073f96ccbf55c69c
OLD_TREE=08f996eb2c4918b6f52d58c1fbf6def4fe0d0bc3
REVIEWED=f6b67e6a0f7dfd986739bd5562b1266c5eca0e4f
FORMAL_REVIEW=6272429824
MAIN_VERIFY=48451470610 SUCCESS (1003 CPU/Studio,16 frontend; backend log SHA256 d617d3f813fb479f6f26d692e6bcc5ce5518e65e0989f0d934b21ddb0c4c721d; frontend log SHA256 385ceb02a00363ffc9279157cfdca9b50449df57a607ed70513880f64a3092f5)
ACCEPTED_NATIVE_PRODUCER=0a90d7fc626f823d7953466220d18a316e09daac
ACCEPTED_NATIVE_EVIDENCE=776570f89ff4140627458588bf6f81f4ef5604eb
ACCEPTED_NATIVE_PRIVATE_ARCHIVE_SHA256=30a9c0964046fd3d22b2fb4a63448393da359de8cd9c4a9b4e4e9ed366f9bac6
PRIOR_DEPLOY_ACCEPTANCE=https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677
PRIOR_DEPLOY_PRIVATE_ARCHIVE_SHA256=80441c1a44517d27ef03cbb9f165aea8532b58c36d1c73b12c542ebfd1d19ee2
PRIOR_DEPLOY_INSTRUCTION_SOURCE=d19229e045389947747f999d10eca01ebb389ec9
PRIOR_DEPLOY_INSTRUCTION_BLOB=7f4c0e1dfba47ad858cd5e4732558e8efd71bc9a

Reviewed tree equals merged tree. Existing S9 accepted all three native modes and zero-call replay/render; subsequent corrections are deterministic, separate evidence. No repetition of that smoke, full test suites, previous five-case presentation experiment, historical reference assessment or old natural/synthetic campaigns. New host proof is ONE small authored recording-contract job on the actual freshly activated Studio-to-CLI path, followed by ONE offline rerender of that job. Prior native evidence remains valid at its actual producer, not relabeled as new production evidence. No new claims of independent quality or cost superiority. Historical natural cost failure and catalog inferential-calibration risk retained. New ordinary policy is intentionally revised; optional controls remain off by default. All acceptance states provisional until Central.

## D1 — authenticate existing deployment and stage exact main

Run native Bash in actual owner /workspace/nvidia-transcribe, umask 077. Confirm the kickoff carrier from exact branch/ref and blob; read this file with git show at carrier (not deployed). Fetch main separately. Use the following shape (kickoff supplies CARRIER and INSTRUCTION_BLOB):

    OWNER=/workspace/nvidia-transcribe
    TARGET=4a0cb3e29b98a7026b0119148230a75d9397e28c
    OLD=a82103d8b38616b556eb6049073f96ccbf55c69c
    TREE=dc10658825a9e9fc68b05c517ce5d6fb13b1b2fe
    OLD_TREE=08f996eb2c4918b6f52d58c1fbf6def4fe0d0bc3
    REVIEWED=f6b67e6a0f7dfd986739bd5562b1266c5eca0e4f
    UNIT=nemovox-studio.service
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    cd "$OWNER"
    git remote get-url origin
    git fetch origin refs/heads/issue/73:refs/remotes/origin/issue/73 refs/heads/main:refs/remotes/origin/main
    test "$(git rev-parse refs/remotes/origin/issue/73)" = "$CARRIER"
    test "$(git rev-parse "$CARRIER:.handoff/issue-73/deploy-main.md")" = "$INSTRUCTION_BLOB"
    test "$(git rev-parse refs/remotes/origin/main)" = "$TARGET"
    test "$(git rev-parse "$TARGET^{tree}")" = "$TREE"
    test "$(git rev-parse "$REVIEWED^{tree}")" = "$TREE"
    test "$(git rev-parse "$TARGET^")" = "$OLD"
    test "$(git rev-parse "$OLD^{tree}")" = "$OLD_TREE"
    git rev-parse HEAD HEAD^{tree}
    git symbolic-ref -q HEAD || true
    git status --porcelain=v1 --untracked-files=no
    git status --porcelain=v1 --untracked-files=normal
    git diff --name-status "$OLD" "$TARGET"
    git diff --name-only "$OLD" "$TARGET" -- web pyproject.toml configs
    umask 077
    RUN=$(mktemp -d /workspace/nemovox-73-deploy.XXXXXXXX)
    CANDIDATE="$RUN/candidate"
    mkdir "$RUN"/{logs,host-private,evidence-private}
    git worktree add --detach "$CANDIDATE" "$TARGET"

Set REVIEWED to literal above; CARRIER and INSTRUCTION_BLOB from kickoff. Check individual exit codes and actual observations; do not rely on pasted commands having succeeded. Exact remote origin fvanevski/nemovox, main and tree checks required. Owner must be tracked-clean exact OLD (or already TARGET with authenticated ancestry and prior loaded consumer). Preserve unrelated untracked items and ignored files; no clean/reset/stash/pull. If owner detached at exact OLD, authenticated detached switch permitted; if main at OLD use ff-only. Do not rewind already-target owner. Read target AGENTS.md, README, docs/gui/ARCHITECTURE.md, docs/model-resources/{CONFIGURATION,LIFECYCLE,SEMANTIC_CONTROLS}.md, docs/ISSUE_73_OPT_IN_INTEGRATION.md; live #73 and #64, actual previous deployment receipt. Prior #70 deployment procedure D1/D2 applies to authentication, quiescence, same-filesystem activation and rollback, with all identities replaced by this contract. Retrieve prior instruction only if necessary from its exact producer object (not a current authority to run its D3). If unavailable do not make historical scratch retrieval a new gate; this contract gives necessary procedure.

Authenticate actual Studio systemd user unit, fragment and drop-in hashes, working directory, effective ExecStart/interpreter/command, current PID/start/InvocationID, /proc cwd, cgroup and listener. Expected existing owner .venv-studio, NEMOVOX_CLI_PYTHON owner .venv, PYTHONPATH owner/src, one Uvicorn worker, loopback 8765. Derive actual effective config/job/upload/media/export roots from running service; do not dump credential-bearing environment. Use native systemctl --user show "$UNIT" -p MainPID -p InvocationID -p ActiveState -p SubState -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecMainStartTimestampMonotonic; ss -ltnp; curl --silent --show-error --fail http://127.0.0.1:8765/api/health. Confirm authenticated existing service, do not start competing service. Prior accepted invocation dfbaf946a7294805a2819047cce15c0c is historical, not forced current value. Private preimage snapshots: full terminal job IDs and job.json digests (all history, not last 50), existing upload inventory, prior retained selected contract/checkpoint/render/export hashes for relevant jobs, actual unit/config and registry/lifecycle digests, model unit identities, cooperative lease/journal state, GPU sample. Preserve old history and outputs; report known unrelated activity separately. Require idle queue and no active owned model session or unresolved native intent; natural bounded wait if necessary, never cancel other work. Operator keeps Studio idle during activation/qualification.

Verify actual model resources/config and no hidden substitution. Prior S9 model registry SHA256 edf5889ded5090015e9d7024b8a77179a707f5e204e47786d2718936dc75ef8d and review fingerprint 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598 are accepted anchors. Authenticate actual configured model/engine/checkpoint/manifest paths, interpreter identities, NInfer owned resource ninfer_qwen4 model chat, same family/asset/runtime contract. Registry/launch/config drift affecting accepted bindings blocks activation/inference; if unrelated benign drift, document actual equality of affected semantic/runtime settings, don't silently replace configuration. Preserve 18 CPS /1.2s default presentation, ordinary specialist MT fallback policy, model lifecycle and accepted cache/budget controls. Actual free GPU capacity checked by canonical manager: 24000 MiB MT, 27000 MiB Qwen4; no eviction or unrelated stop. No implicit downloads. Run CPU and Studio import provenance from candidate:

    cd "$CANDIDATE"
    PYTHONPATH=src:. "$PY" -c 'import nvidia_transcribe, nvidia_transcribe.translation_review as r, nvidia_transcribe.semantic_processing as s; from pathlib import Path; root=Path.cwd(); assert all(Path(m.__file__).resolve().is_relative_to(root/"src") for m in (nvidia_transcribe,r,s)); print(r.__file__,s.__file__)'
    PYTHONPATH=src:. "$STUDIO_PY" -c 'import nvidia_transcribe, nvidia_transcribe.studio_api as s; from pathlib import Path; root=Path.cwd(); assert all(Path(m.__file__).resolve().is_relative_to(root/"src") for m in (nvidia_transcribe,s)); print(s.__file__)'
    PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles --help
    PYTHONPATH=src:. "$PY" -m scripts.assess_frozen_reference --help
    PYTHONPATH=src:. "$PY" -m scripts.continue_frozen_reference --help

Actual retained selectors freeze/prepare/project and admit/project; no live judge/run. Verify optional defaults by SemanticProcessingConfig() and explicit off config equal as_dict, revised policy constant from translation_review source, progressive dependency validation. No broad rerun of CI. All web tracked files unchanged except web/README.md (Central complete exact tree comparison); pyproject/config unchanged. Authenticate actual current served HTML/assets against installed regular file manifest and prior accepted #70 deployment receipt if retained locally, with digest of original private archive. If known source/asset pair and prior accepted manifest match, retain byte-identical assets (no rebuild). If prior asset provenance not available, authenticate old current installed/served bytes and build clean TARGET in CANDIDATE/web using existing node/npm, npm ci then npm run build, capture lock SHA and all file digests; stage build on same filesystem, no owner dependency changes; preserve old dist backup. Unknown consequential live source/asset/config drift is BLOCKED, not silent overwrite. For actual service bindings and accepted same-tree frontend, no mandatory rebuild or browser installation.

## D2 — deploy source, fresh independent consumer

Recheck remote main exact target (git ls-remote origin refs/heads/main), tracked owner, actual old source/tree or already-target, admitted unit PID/InvocationID and queue idle immediately before activation. Record rollback material and old served dist hashes; if new build needed stage NEW_DIST=$(mktemp -d "$OWNER/web/.issue73-dist-new.XXXXXXXX"), cp -a "$CANDIDATE/web/dist/." "$NEW_DIST/", exact manifest. Reserve exclusive same-filesystem private rollback location for old dist. No changes to unit, environment or configs. Stop only authenticated Studio unit using systemctl --user stop "$UNIT", verify inactive/listener released; if race with active work stop further promotion and preserve failure. Then in OWNER, when at OLD on main:

    git merge --ff-only "$TARGET"

If authenticated detached OLD use git switch --detach "$TARGET". If already TARGET do not repeat source movement. Verify owner exact target/tree/clean tracked and original untracked inventory. For changed assets only, move old dist to reserved rollback location and staged new dist to actual path while service stopped, manifest-check both. Retain old asset bytes (if reused, retain manifest and unchanged current dist as rollback asset); old Git object and any private backups available. Start original unit via systemctl --user start "$UNIT". Verify new InvocationID, PID/start/cgroup, actual consumer working directory and interpreter, only loopback listener, /api/health, all installed and served HTML/asset digests, effective unchanged config/registry/lifecycle/unit, loaded source path, no unintended acquisitions. Verify fresh CLI and Studio import paths at OWNER with PYTHONPATH=src:. and actual effective Python executables; compare tracked source blobs to target. Do not claim inspection of running imports solely from standalone Python; fresh process actual public route in D3 provides behavior witness. No user-facing frontend logic changed; browser asset/readiness observation useful but not new playback campaign (prior #70 actual browser delivery retained).

Rollback if materially unsafe activation and idle: stop only identified new Studio; if initial owner exact OLD and clean target state, git switch --detach "$OLD" (do not rewrite main ref), restore authenticated old dist if replaced (retain failed new dist separately), start original unit, verify actual source/assets/config/health and previous data preservation. If entered already TARGET or old source/asset pair unproved, do not improvise rollback. Never overwrite newer job data, delete failed job or raw receipts, or stop an active unknown native request to recover. Report exact resulting state. If healthy activation but resource admission blocked, report incomplete acceptance, do not repeatedly restart/redeploy; no auto-resubmit.

## D3 — fresh public capability: one bounded authored job, one offline child

After D1/D2 pass, use actual fresh deployed BASE=http://127.0.0.1:8765 (adapt only authenticated actual loopback). Reuse current accepted resource identities and original prior evidence; no arbitrary source perturbation or forced correction. This is a two-occurrence authored French native-shaped recording fixture, NOT an ASR acquisition or claim of recognition accuracy. The recording contract uses the actual builder, not mock inference. Place a new private directory below existing allowed OWNER/outputs (if not admitted, use an actual already-allowed writable local root; do not modify allowed roots). Run from deployed OWNER:

    FROOT=$(mktemp -d "$OWNER/outputs/nemovox-73-deploy-fixture.XXXXXXXX")
    export PYTHONPATH=src:.
    "$PY" - "$FROOT" <<'PYFIXTURE'
    import hashlib,json,sys,wave
    from pathlib import Path
    from nvidia_transcribe.moss_recording import build_native_recording,validate_moss_contract
    from nvidia_transcribe.semantic_processing import SemanticProcessingConfig
    root=Path(sys.argv[1]); media=root/"authored-silence.wav"
    with wave.open(str(media),"wb") as w:
        w.setparams((1,2,8000,0,"NONE","not compressed"))
        w.writeframes(b"\0"*8000*2*12)
    media_sha=hashlib.sha256(media.read_bytes()).hexdigest()
    # Structural test fixture counts, not actual acquired MOSS telemetry.
    raw="[1][S01]La clé est sous le tapis.[4][6][S02]Ne l'ouvrez surtout pas avant midi.[10]"
    generation={"text":raw,"generated_tokens":100,"max_new_tokens":4096,
                "prompt_len":200,"max_input_tokens":131072}
    source={"path":str(media),"content_sha256":media_sha,"duration_s":12.0}
    recording=build_native_recording(source,"fr",{"kind":"authored_synthetic_not_asr"},
                                     generation,12.0,media_sha)
    validate_moss_contract(recording,media_path=media)
    assert len(recording["utterances"])==2
    path=root/"recording.contract.json"
    path.write_text(json.dumps(recording,ensure_ascii=False,indent=2),encoding="utf-8")
    controls={"version":1,"narrative_context":"progressive","narrative_reconcile":True,
              "staged_selection":True,"comparison_context":"source","continuity_smoothing":True,
              "batch_size":1}
    effective=SemanticProcessingConfig.from_mapping(controls)
    assert not SemanticProcessingConfig().active
    assert effective.active
    options={"source_language":"fr","target_language":"en","source_quality":"off",
             "review_evidence":"off","review_evidence_per_batch":0,"refinement":"off",
             "translator":"specialist","translation_review":"balanced",
             "formats":["srt","ass"],"ass_layout":"standard","semantic_processing":controls}
    req={"source":{"kind":"contract","value":str(path)},"task":"subtitles","options":options}
    (root/"request.json").write_text(json.dumps(req),encoding="utf-8")
    bad=json.loads(json.dumps(req)); bad["options"]["semantic_processing"]["staged_selection"]=False
    (root/"invalid-request.json").write_text(json.dumps(bad),encoding="utf-8")
    print(json.dumps({"fixture_kind":"authored_not_asr","rows":2,
          "recording_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
          "media_sha256":media_sha,"effective_controls":effective.as_dict()}))
    PYFIXTURE

Preserve fixture and full request privately. Confirm allowed root, service idle, actual fresh identity and no active resource conflict. Use header X-Nemovox-Request: 1 and Content-Type application/json. One invalid dependency POST first must return 422 containing actual new smoothing-requires-staged-selection error (no new job/no acquisition). This verifies loaded new schema, not merely unknown-field rejection. Compare job ID inventory. Then submit valid job exactly once:

    curl --silent --show-error --max-time 30 -o "$RUN/host-private/invalid-response.json" -w '%{http_code}\n' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$FROOT/invalid-request.json" "$BASE/api/jobs"
    curl --silent --show-error --max-time 30 -o "$RUN/host-private/submission.json" -w '%{http_code}\n' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$FROOT/request.json" "$BASE/api/jobs"

Valid POST expects 202 and actual id; bind job ID to request and exact imported contract bytes. If response ambiguous, inspect actual complete job history and job-root request identity before any recovery; never resubmit ambiguous POST. Poll GET /api/jobs/ID every 2–3s with bounded individual HTTP timeouts, preserve state/terminal result and stage_history. Observe actual child cwd/executable/argv (only screened projections), effective semantic-processing.json mode 0600, actual worker lifecycle, GPU 3s sampling before/during/after, actual native receipts and journal. Poll within a 30-minute observation window; if still legitimately active at limit, return PARTIAL with job identity and preserve active work, no kill/cancel/repost. The bounded experiment is ONE two-owner job, batch size 1, one progressive construction (at most two groups), one reconciliation, native proposal/comparison and bounded existing recovery, optional smoothing only over eligible choices. No additional job/live retry, no new stage/prompt/control or external inference loop. Prospective generous outer scope ceiling 24 native physical attempts for the fixed job (including internal proposal retries), report actual wall and tokens; if anomalous excess or unresolved state, fail closed and no subsequent inference, do not interrupt a native request or alter the canonical lifecycle. Same accepted engine/settings (not separate assessor); no ASR/acoustic/visual acquisition. Real specialist MT and owned native review required. One normal fallback only as canonical eligibility permits; never force fallback. Actual acquired/released identity, no owned unit/socket/GPU context/journal residue; preserve unrelated workloads. No need to repeat accepted natural quality evaluation. Require actual terminal complete, source/primary/timing/speaker/owner/atomic invariants, actual source-only catalog admission/reconciliation receipt and explicit complete/partial/unavailable, revised native policy mt_postedit_native_material_narrative_review_v3, report native request/response/log/session/control terminal binding and costs; no material delivered semantic contradiction on these two authored cues. Do not demand changed output, specific paraphrase or artificially force smoothing opportunity. No eligible fallback legitimately means NOT_EXERCISED with zero smoothing requests. Incomplete optional mechanism is recorded as such and Central adjudicates; do not resample. If job fails, preserve original outputs and exact terminal reason; no offline child for failed selected delivery, no deletion or retry without Central.

For actual job root (resolved from service, not guessed), authenticate retained recording.contract.json in asr/, output/translated.contract.json, output/translation-review.checkpoint.json, output/subtitles.metadata.json, physical files. Compare imported exact source bytes, source/ownership fields to original, actual primary and selected rows, translation/review report including owned_selected_stages; use target's selected_snapshot, validate_physical_delivery, replay_comparisons and review_page. Code shape (from OWNER, JROOT actual job root):
    "$PY" - "$JROOT" <<'PYREPLAY'
    import sys,json,hashlib
    from pathlib import Path
    from nvidia_transcribe.studio_review import selected_snapshot,read_owned,parse_document,review_page,validate_physical_delivery
    from nvidia_transcribe.review_projection import replay_comparisons
    from scripts.native_cost_receipt import cost_receipt
    root=Path(sys.argv[1])
    raw,contract=selected_snapshot(root)
    checkpoint=read_owned(root,"output/translation-review.checkpoint.json",128*1024**2)
    ck=parse_document(checkpoint)
    report=contract["translation_review"]
    replay=replay_comparisons(contract,ck)
    inventory=validate_physical_delivery(root,raw,contract)
    assert report["status"]=="completed" and not report["errors"]
    assert report["native_semantic_policy"]=="mt_postedit_native_material_narrative_review_v3"
    assert report["semantic_processing"]["narrative_context"]=="progressive"
    assert report["semantic_processing"]["narrative_reconcile"] is True
    assert report["semantic_processing"]["staged_selection"] is True
    assert report["semantic_processing"]["continuity_smoothing"] is True
    assert "narrative_catalog" in report and "continuity_smoothing" in report
    attempts=[cost_receipt(x) for x in report["native_attempts"]]
    assert 0<len(attempts)<=24
    print(json.dumps({"contract_sha256":hashlib.sha256(raw).hexdigest(),
          "checkpoint_sha256":hashlib.sha256(checkpoint).hexdigest(),
          "report":{"status":report["status"],"native_semantic_policy":report["native_semantic_policy"],
                    "semantic_processing":report["semantic_processing"],
                    "narrative_catalog":report["narrative_catalog"],"continuity_smoothing":report["continuity_smoothing"],
                    "api_calls":report["api_calls"],"changed":report["changed"]},
          "attempts":attempts,"decisions":replay["decisions"],"decision_count":replay["decision_count"],
          "physical_inventory":inventory,"expected_page":review_page(contract,ck,offset=0,limit=50)},
          ensure_ascii=False))
    PYREPLAY

Save this output privately, screen before delivery: only authored synthetic allocation/selected text, admitted catalog descriptions, bounded request/response hash and numeric receipt fields; no raw request/response, reasoning or token arrays. Inspect actual catalog from ck narrative_catalog record (source/coverage/lineage) for Central. Compare actual /api/jobs/ID/review?limit=1 pagination using first-page receipt to expected canonical items/decision_count, complete coverage and exact receipt = sha256(ascii(contract_sha+checkpoint_sha)); no raw checkpoint exposure; GET /api/jobs/ID/artifact/output/translation-review.checkpoint.json must return 404; stale receipt 409. Download actual published SRT and ASS via /api/jobs/ID/artifacts and returned artifact URLs; compare hashes and validate physical inventory. Actual output subtitle text and authored source eligible for screened private packet. Do not publish full job contract/checkpoint, model context or unrelated paths.

One offline rerender on actual fresh Studio using exact contract digest, same ordinary display controls, both formats, no export unless a fresh explicitly permitted exclusive destination is needed (not required here). POST /api/jobs/ID/rerender with {"contract_sha256":actual_hash,"options":{"formats":["srt","ass"],"ass_layout":"standard","target_cps":18.0,"min_display":1.2}} and required headers; use Python JSON or jq not placeholder literal. Poll actual new ID to terminal (bounded 120s per normal offline operation, on delay preserve current state; no duplicate). Verify actual child with selected_snapshot and verify_offline_delivery using child job.json rerender binding, formats ["srt","ass"]; exact parent/child selected contract and retained checkpoint identity, observation bytes/absence, receipt physical outputs and parent unaffected. API child review must agree with parent bound decisions; actual physical outputs downloaded match child receipt. Stage history ASR/source_quality/translation/review skipped and render complete, no new model attempts/acquisitions. Do not insist byte-identical ASS across changed stem/title; compare canonical receipt/lineage/selected semantics and explain actual byte delta. Check retention endpoint read-only and no deletion authority. Keep both new records, fixture and private scratch. No mandatory browser playback on synthetic silence or rerun of #70 browser campaign; actual current HTTP assets, public API and physical output delivery are required.

## D4 — evidence, preservation, delivery

Recheck same healthy new Studio invocation, exact main owner tree, active/queued zero, all preexisting job.json hashes and actual relevant retained parent artifacts/exports/upload inventory unchanged, source/config/registry/unit unchanged aside from authorized source activation, rollback retained. Record actual owned MT and review resource release and journal/lease state, observed GPU sample before/peak/after, unrelated workloads independently. No claim device-wide exact restoration if unrelated changed. Actual new source contract and exactly two expected new job IDs (if both completed); if any unexpected write classify. Revalidate main remote unchanged. Prior accepted quality and cost failures preserved. Do not change defaults, issue #73/#64 state or GitHub source.

Required evidence matrix (all actual, partial if missing):
D1 source/preflight: source/tree/parent/old identity, import/CLI help/defaults, frontend diff, actual prior loaded unit/config/asset/queue/ownership identity and backup admission -> admission.json, old/target manifest commitments, preimage counts/digests.
D2 activation: individual stop/ff-or-switch/start exits, old/new invocation/PID/start and effective paths hashed or screened, actual health and full installed-vs-served asset digests, new source/config and rollback proof -> deployment.json.
D3 public capability: exact fixture SHA/authoring and config, actual invalid POST status/detail and no job, actual valid request/job/child and terminal stage receipt, source/primary and selected allocations, source-only catalog/reconciliation and actual comparator receipts/fallback status, real native attempts/cost/owned session terminal bindings, actual artifact text/hashes and replay/API page equality, raw checkpoint denial/stale receipt, one offline child and receipt/stages zero-model, parent preservation -> public-capability.json, synthetic-projection.json, native-cost.json, offline-delivery.json. Scoped synthetic-only, not independent quality benchmark. Record no eligible/no changed comparison honestly.
D4 preservation and runtime: complete pre/post job inventory and hash comparison, configuration/asset identities, prior backups, owned model session/port/PID/lease journal cleanup, GPU samples, retained files and exact new jobs; actual failed/unknown attempts preserved -> preservation.json, runtime-lifecycle.json.
D5 integrity: manifest.json schema, repo/issue, exact actual producer commit/tree and instruction carrier/blob, actual criteria and privacy class, each included file relative safe name/size/SHA256; archive and full member inventory; friction.yaml. Deliver checked bounded private artifact archive under RUN/nemovox-73-deploy-evidence.tar.gz, mode0600, no symlink/hardlink/traversal/duplicate members. Include the eight named JSON reports above plus friction.yaml and manifest.json (ten members on complete success); actual omissions with reasons, no dummy success. Keep raw private evidence/logs locally, never deliver secrets, raw prompts, reasoning/reversible token arrays, media, weights, entire job dirs, private natural dialogue or reference data. Authored synthetic dialogue and actual bounded render text/selected catalog are allowed in the screened private archive. Return archive host path/bytes/SHA256/exact member list for operator attachment, plus conversational criteria, source/instruction identities, actual disposition and residuals. No extra evidence commit/PR needed; private manifest and Central acceptance comment suffice, consistent with prior #70. No source writes after activation. Archive only evidence necessary for Central adjudication. Do not return PASS if required evidence missing, an attempt unknown, release failed, or capability not actually established.

Canonical GHDEV-10 friction ledger, empty form:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
For every event include scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Sanitize private values. Record actual terminal command exits and source identity, failures and narrow recovery. Use native Git/shell/Python/systemctl/curl; no bypass guards. Return FINAL=PASS_EVIDENCE|PARTIAL|FAIL|BLOCKED|STALE, D1-D5 individually, deployment state and exact source, all actual job IDs/terminal states, rollback retained, archive integrity, and friction. Central owns final acceptance. Stop; do not close issue or expand execution.
