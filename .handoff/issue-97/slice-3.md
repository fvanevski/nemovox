# Issue #97 — Package A, Slice 3: physical-first functional contrast refinement

Authority: live #97 A2–A4, parent #96, AGENTS.md, docs/ISSUE_97_QUALIFICATION.md (Slice 3 successor), accepted Slice 1 carrier 8d3040d319d5970de086d7d15d4bb0135767f5aa and Slice 2 carrier f70cb34c0f8ef034af57242c3762257d9c9d5ac0. Central authored v5 and the qualification implementation. Slice 2 engineering execution is accepted but promotion withheld: A11 false consequential condensation veto; A18 persistent overconstraint; F01 no unique treatment effect; F02 ambiguity; no actual >25 CPS realization owner. Preserve prior failures and accepted reducer, M13/M14/M16. The current candidate is not deployed or qualified. No historical campaign rerun.

ASSURANCE=standard (strict semantic/ownership, physical, identity, privacy, native attempt and resource gates)
LOCAL_AGENT_HARNESS=Codex or Antigravity (standing interchangeability)
LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (invocation, isolated scratch, actual environment and evidence packaging only)
SOURCE_REMOTE_UPDATE=forbidden
EVIDENCE_REMOTE_UPDATE=allowed (one evidence-only commit after final receipt)
PR_CREATION/MERGE/DEPLOY/CLOSE=forbidden
NATIVE_INFERENCE=conditional on operator kickoff and green T1/T2, admitted exact plan/runtime
NATURAL_ACQUISITION=conditional on operator kickoff, T1/T2 green and independent parent admission
SUPPLEMENTARY_MODEL_ACQUISITION=forbidden

Do not infer authorization from a CLI flag. Delivery of the exact kickoff authorizes declared work and effects only. No source/test/prompt/fixture/criterion edits, new architecture, altered model/resource config, guard bypass, new model download, external GPU service changes, user-data deletion or unrelated cleanup. Do not touch /workspace/pyannote. Source/MT acquisition is at most one bounded independent local clip, not a new library scan or general acquisition campaign. Continue safe independent work when blocked; never replay unknown native attempts. Central owns independent semantic assessment and acceptance.

## T1 — exact source and deterministic verification

Start from /workspace/nvidia-transcribe. Resolve EXPECTED_HEAD from kickoff, verify remote SHA/tree/instruction blob, owner checkout before/after, candidate source and package imports. Use a fresh isolated detached worktree; no owner checkout mutation. Bash command shape:

    set -euo pipefail
    umask 077
    OWNER=/workspace/nvidia-transcribe
    PY="$OWNER/.venv/bin/python"
    git -C "$OWNER" fetch --no-tags origin refs/heads/issue/97
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
    SCRATCH=$(mktemp -d /workspace/nemovox-97-a3.XXXXXXXX)
    mkdir -m 700 "$SCRATCH/tmp"
    export TMPDIR="$SCRATCH/tmp"
    git -C "$OWNER" worktree add --detach "$SCRATCH/worktree" "$EXPECTED_HEAD"
    cd "$SCRATCH/worktree"
    test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD"
    export PYTHONPATH=src:.
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.issue97_preflight as q; root=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts")'
    "$PY" -m compileall -q src scripts tests
    git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5...HEAD
    "$PY" -m pytest -m "not gpu" -ra

Consume a fresh equivalent trusted exact-head backend receipt instead of duplicating the suite if available. Prior connected workflow dispatch was denied by target policy; do not bypass it. This local fallback is not an Actions receipt. The three historical whitespace defects were normalized by Central; full delta must pass, not an exclusion. No web source changed; ordinary frontend Verify remains due at eventual PR. Preserve exact exit/output/tool/dependency identity. Any substantive test failure blocks native and natural acquisition, even if the prior 1193 passed. Preserve decisive output and report Central defect, no test or source edit. New real-render tests are intended to catch a physically non-discriminating control before inference; never relax their assertions.

## T2 — actual physical opportunity preflight (zero inference)

Bind prior archives, original retained private-copy root and Central private counterfactual file from kickoff. Verify hashes; do not copy private material into Git. The Central private JSON is a set of exposed diagnostic hypotheses; not source truth, not a native outcome, not an assessor key for model calls. The preflight authenticates 27 Slice 1 archive members, 126 Slice 2 members and exact original seven source/MT/review/metadata/ASS/SRT/observations commitments. Read retained original files only; use known prior private copies. If they are missing, recover only exact original bytes matching commitments from original job/export; no regeneration. Scratch/private output mode 0700.

    "$PY" -m scripts.qualify_issue97 preflight --root "$PWD" --commit "$EXPECTED_HEAD" --slice1-archive "$SLICE1_ARCHIVE" --slice2-archive "$SLICE2_ARCHIVE" --retained-root "$RETAINED_ROOT" --private-cases "$PRIVATE_CASES" --output "$SCRATCH/preflight"

This must perform actual dual-format canonical render reconciliation, exact original byte replay, complete allocation fixed-text offline trials, synthetic split/connected controls and protected overlap/no-op. The fake comparison in fixed_trial is explicitly artificial, not independent semantic evidence or production authority; never relabel it as native or actual ordinary selection. No answer key in model calls. Verify preflight.json, preflight-manifest.json and actual emitted bytes, all resulting hashes. The predeclared preference selects compact-pack, then connected-boundary, then split-boundary; only actual severe (>25 CPS) baseline and protected fixed-text gain can admit a positive physical control, including split/connected/merged topology. No adjustment of fixture geometry or selection based on future native output. A physical_gate=false, missing original identity/replay or engineering error blocks new native plan and acquisition; preserve independently obtained diagnostic artifacts and return them, no rerun. Retained diagnostic trial no-gain is a valid observed result. Do not interpret an unadmitted opportunity as disproving the mechanism.

## T3 — one bounded independent natural acquisition, only if authorized and T1/T2 PASS

Do not repeat the earlier 46-job broad scan. Prefer an already acquired independently screened pre-review contract (same requirements below). Otherwise identify at most one genuinely previously unexposed parent recording from locally available user-owned media, not a recrop of a previously exposed family. Authenticate prior evaluation exposure inventory and parent content identity before acquisition. A new filename/digest alone is not independence. Freeze a private JSON at "$SCRATCH/exposure-inventory.json" with complete_for_prior_evaluation=true, parent_sha256 (unique known exposed parent SHA256s, including the Frostwork parent be7038164f4280e2fcd355f17d9ebad8195afdaffd891998c462e309d53bf766), scope/basis and provenance of actual prior inventories. Include only actual known commitments; do not assert completeness if not supported. Record exact parent path/hash, actual source language, chosen audio stream, clip offset/duration, independent exposure basis and prospective acquisition decision. Select the one parent and one contiguous clip before acquisition; no references, no candidate English, no outcome-dependent reselection. If no defensible independent parent or complete exposure record exists, record not_available and continue admissible synthetic/exposed native qualification. Do not broaden inventory or ask for new media automatically.

Acquisition authority: at most one canonical source + specialist MT run on one local clip <=180 seconds (prefer 120–175s), no supplementary model evidence, no source recovery or source/MT retries beyond existing canonical guarded failure-only behavior; no new downloads, external service eviction or alternative model. 15-minute elapsed admission budget for this acquisition phase; do not initiate another stage if exceeded; never force kill a native attempt or replay an unknown outcome. Check measured capacity and existing resource admission, actual configured registry; use the existing owned lifecycle. Preserve all original bytes and no sidecars. If a short existing source is already suitable, use it read-only; otherwise one private crop (actual offset, stream and parent commitment) with ffmpeg. Example exact shape, use actual numeric CLIP_START, CLIP_LENGTH <=175, AUDIO_STREAM index, PARENT and LANGUAGE from frozen admission:

    PARENT_SHA=$(sha256sum "$PARENT" | cut -d' ' -f1)
    CLIP="$SCRATCH/natural-clip.mkv"
    ffmpeg -nostdin -v error -n -ss "$CLIP_START" -i "$PARENT" -t "$CLIP_LENGTH" -map '0:v:0?' -map "0:a:$AUDIO_STREAM" -sn -dn -c:v libx264 -preset veryfast -crf 18 -c:a flac "$CLIP"
    ffprobe -v error -show_format -show_streams -of json "$CLIP" > "$SCRATCH/natural-clip-probe.json"
    test "$(sha256sum "$PARENT" | cut -d' ' -f1)" = "$PARENT_SHA"

For an already-short original, CLIP="$PARENT", CLIP_START=0, verify actual duration and selected audio stream. A cropped file has audio stream index 0; bind CLIP_AUDIO_STREAM to actual selected stream. Verify exact clip duration <=180 and no reference/subtitle track used. Select LAYOUT=auto for actual video with measurable presentation; standard for audio-only. REGISTRY is the actual configured absolute operator registry path (prior /workspace/nvidia-transcribe/configs/model-resources.local.json; verify current authority, do not guess or print contents). One acquisition command:

    "$PY" -m nvidia_transcribe.cli generate-subtitles "$CLIP" --output-dir "$SCRATCH/natural" --source-language "$LANGUAGE" --target-language en --translator specialist --translation-review off --source-quality off --review-evidence off --review-evidence-per-batch 0 --formats srt,ass --ass-layout "$LAYOUT" --audio-stream "$CLIP_AUDIO_STREAM" --episode-stem natural-qualification --model-resources "$REGISTRY"

This acquisition deliberately freezes source/MT before candidate review. It does not qualify acoustic truth or default source-quality recovery. Capture actual source/MT lifecycle, receipt/attempt identities, elapsed time, output hashes, release, source/registry preservation. No rerun if no severe opportunity. Unknown acquisition/lifecycle failure blocks further native work until Central adjudication; known unavailable independent input with clean resources may leave natural unavailable and continue other work.

Mechanical natural-spec construction: "$SCRATCH/natural-spec.json" must contain actual absolute paths and SHA256s for contract (translated.contract.json), mt_checkpoint (translation.checkpoint.json), metadata (subtitles.metadata.json), ass/srt (exact natural-qualification.en.ass/.srt), optional observations (presentation.observations.json) and corresponding keys <name>_sha256; media (actual clip), media_sha256, parent_media, parent_media_sha256, clip_start_s, clip_duration_s (actual source duration <=180), source_language, exposure_inventory, exposure_inventory_sha256, exposure_status=unseen_independently_screened, and actual exposure_basis. The helper computes target IDs itself from first chronological actual severe complete allocation plus adjacent group; do not supply hand-selected target IDs. Example mechanically generate from bound values (EXPOSURE_BASIS is the actual screened basis, not a canned assertion; FREEZE_SHA is prior exposure manifest digest before acquisition):

    "$PY" - "$SCRATCH" "$PARENT" "$PARENT_SHA" "$CLIP" "$CLIP_START" "$LANGUAGE" "$EXPOSURE_BASIS" "$FREEZE_SHA" <<'PY'
    import sys
    from pathlib import Path
    from scripts.reference_qc import read, sha_file, write_new
    root=Path(sys.argv[1])
    parent,expected,media,start,lang,basis,freeze=sys.argv[2:]
    assert sha_file(parent)==expected
    exposure=root/"exposure-inventory.json"
    assert sha_file(exposure)==freeze
    out=root/"natural"
    files={"contract":out/"translated.contract.json","mt_checkpoint":out/"translation.checkpoint.json",
           "metadata":out/"subtitles.metadata.json","ass":out/"natural-qualification.en.ass",
           "srt":out/"natural-qualification.en.srt"}
    c=read(files["contract"])
    assert c["source"]["content_sha256"]==sha_file(media) and c["source_language"]==lang
    obs=out/"presentation.observations.json"
    if obs.is_file(): files["observations"]=obs
    spec={"parent_media":str(Path(parent).resolve()),"parent_media_sha256":expected,
          "media":str(Path(media).resolve()),"media_sha256":sha_file(media),
          "clip_start_s":float(start),"clip_duration_s":c["source"]["duration_s"],"source_language":lang,
          "exposure_inventory":str(exposure),"exposure_inventory_sha256":freeze,
          "exposure_status":"unseen_independently_screened","exposure_basis":basis}
    for name,path in files.items():
        spec[name]=str(path.resolve())
        spec[name+"_sha256"]=sha_file(path)
    write_new(root/"natural-spec.json",spec)
    PY

Do not submit a spec if actual admission prerequisites fail. For pre-existing pre-review contract, build the same spec from its authenticated actual artifacts without new inference. Natural source files/clip remain private on host; include commitments/receipts and bounded derived evidence, not original media in handback. Natural absence/no severe must remain explicit, not a synthetic substitute.

## T4 — freeze exact plan and run one bounded native campaign

Only if kickoff authorizes and T1/T2 passed; no new inference until plan frozen. Bind actual REGISTRY as above; verify unchanged. Use the actual preflight manifest and source:

    PREFLIGHT="$SCRATCH/preflight/preflight.json"
    PRE_SHA=$(sha256sum "$PREFLIGHT" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_issue97 prepare --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --preflight "$PREFLIGHT" --preflight-sha256 "$PRE_SHA" --output "$SCRATCH/plan"

If T3 produced an authenticated spec, append --natural-spec "$SCRATCH/natural-spec.json" --natural-spec-sha256 "$(sha256sum "$SCRATCH/natural-spec.json" | cut -d' ' -f1)" to that first prepare command. The helper validates actual acquired physical bytes, primary render and first eligible adjacent allocation; no severe -> no natural cohort, preserve that status. No replacing plan after observing candidate output. Verify frozen exact preflight, artifact manifest, 9 matched pairs (18 calls), ≤4 independent decision owners per call, complete atomic allocation, exactly one authored realization cohort and at most one natural cohort. Reuse existing canonical runtime/lifecycle/attempt journals, no supplemental/native fallback or new model. Native bounds remain 24 matched and 12 realization physical calls; 600,000 known uncached+output tokens, 90-minute campaign, 180s request timeout, one physical reservation per call, one owned resource at a time; no hidden replay/replenishment. Conservative pre-dispatch ceiling may stop earlier. Preserve every failed/invalid/unknown outcome.

    PLAN="$SCRATCH/plan/plan.json"
    PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
    "$PY" -m scripts.qualify_issue97 run --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --preflight "$PREFLIGHT" --preflight-sha256 "$PRE_SHA" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH/run" --confirm-live

Do not repeat the plan. Three arms isolate proposal guidance and integrated comparator. Current runtime can differ from Slice 2, but fresh matched arms must bind same actual source/context/alternatives/schema/settings/runtime, only declared instruction; do not impute historical outcomes. Targeted synthetic 12 fixed contrasts and exposed pairs preserve positives/negatives; geometry replications are not independent semantic families. Independent Central assessment required: keep assessor-only key out of model requests, no same-model grading. Separate complete selected English, actual combined physical output, and one-owner mixed-render diagnostics. Mixed diagnostics are not actual integrated delivery. No nomination alone constitutes benefit.

Prospective acceptance: preserve actual material veto and immutable source/MT/owner/receipt, no new consequential selected harm; materially supported class-specific improvement in contrast/selected utility vs matched control, >=2 independent diagnostic supports incl independent natural where available (or deterministic proof for deterministic boundary), protect positive repairs, legitimate contextual completion, genuine count/condition/modality/agency/identity loss, both-deficient and uncertainty. Distinguish false consequential finding from actual categorical change. A3 requires actual protected selected/delivered severe peak >=15% gain or >25-><=25 with >=2 CPS reduction, both formats reconciled, no material worsening other format, no new ownership/time/placement/conflict/suppression harm. No global CPS cap, no required activation rate, no automatic shorter preference. Fixed-text offline gain demonstrates feasibility only. If actual control already relieves severity, report applicability limit; do not change threshold/geometry. No universal superiority claim. Central adjudicates supported classes, residuals and independent natural generalization, not a local PASS promotion.

## T5 — preservation and handback

Required matrix:
- T1: exact commit/tree/blob and import identity, interpreter/dependencies/ffmpeg, compile/full diff/non-GPU command logs and exit/actual tests (or equivalent exact-head trusted receipt). Public-safe summary; private raw as appropriate.
- T2: exact prior archive and seven original commitments, private case digest, complete artifact manifest and offline actual baseline/counterfactual ASS/SRT bytes and snapshots, fixed artificial selection receipts, per-owner gain/topology/protection and retained failures. Private content; public-safe counts, commitments and disposition.
- T3: prospectively frozen exposure evidence/parent+clip identity, actual selection basis/offset/stream, source/MT output receipts and lifecycle/release/elapsed/registry, spec, original input preservation; if absent record exact reason and limits. Private derived data/commitments; exclude full media/credentials/weights. Do not claim independent truth from host attestation alone.
- T4: exact plan/preflight/runtime, per-arm actual requests/schema/responses and correlated terminal journals, actual proposal isolation, canonical selections/replay/zero-call continuation, combined and isolated physical pairs and bytes, native cost/release, separate blinded assessment/map, complete failure/partial outcome evidence. Private. Public-safe metrics/hashes, no dialogue.
- T5: original source/archives/registry/owner checkout preserved, final ref/source freshness, complete manifests and privacy screen, every stage PASS/FAIL/BLOCKED/NOT_RUN, actual commands with exits, all limitations. Deliver one mode-0600 private tar.gz outside Git with normalized safe regular member names, complete SHA256/size inventory and archive+manifest digests, original required payloads or explicitly identified retained-input commitments. Preserve private host evidence; no secrets, full media, weights, unrelated data. Public-safe packet only in .handoff/issue-97/evidence/slice-3, one evidence-only commit if authorized: exact parent, non-force push, fresh remote head/tree/manifest and file readback. No code or test edits; no PR/merge/deploy/close. Evidence-only carrier does not turn source identity into new execution.

Return exact archive path, SHA256, byte count, manifest hash, member counts, source/runtime identities, stage dispositions, physical admission/semantic/selection/cost summaries and all blockers. Supply canonical friction record even if empty:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
For any event include all GHDEV-10 fields: scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Canonical enum values and sanitize sensitive values; classify substantive failure separately from command-shape friction.

Stop after admissible consolidated qualification or supported blocker. Central owns adjudication, remediation, independent PR review and release. No subsequent campaign or operator handback for ordinary authorized work.
