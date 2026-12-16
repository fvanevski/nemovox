# Issue #106 B1 — embedded editorial text observation and route admission design

Governed by #106 and #104, accepted main 40b305b51c8b5fbac7102e677ebcb83995ee3bd1 / tree 8da992cc9c40115d1989302a2b1f73a3e886d698. #105 A1 accepted scoped and A2–A4 deferred in https://github.com/fvanevski/nemovox/issues/105#issuecomment-7787504962. Preserve original commitments and earlier nonpromotions; no reopening or dependency on unimplemented A2.

## Central design
B1 is one source-observation and authority admission boundary. Candidate embedded_text.observe is a canonical read-only core, not an alternate subtitle pipeline. Packet-level FFprobe data avoids lossy ASS-to-SRT conversion and preserves original UTF-8 packet and codec-private bytes, global index, exact PTS/duration ticks/time base, media identity, selected audio ordinal/index and original stream metadata. No rendering, no OCR, no source promotion, no inference. Initial supported class deliberately limited to Matroska ASS/SubRip and explicit zh/ja/fr metadata match; unknown audio language remains unknown, wrong explicit language and unsupported subtitle codecs fail closed. Metadata equality is not edition, coverage, speech or diarization authority. ASS name/style/effect and SRT markup are untrusted data. Complex markup is retained privately, not normalized into lexical candidate. Safe simple formatting only; no paths/styles executed, no external attachment loader. All extracted text is private, including reversible packet representation. Bounds: 20k packets, 16KiB packet, 4MiB total native payload, 32MiB dump, 1MiB metadata and bounded process time. Do not widen caps for a single witness. Central authored and executed focused tests on an isolated source mirror (Python 3.13.5, FFmpeg/FFprobe 7.1.5, 3 passed); GitHub DNS unavailable in Central container, no full candidate checkout or suite. Bind exact staged code blobs and run on actual host FFprobe. No active consumer changes.

Authority and planned integration (not yet implemented):
- audio-first: MOSS native events retain lexical hypotheses and actual audio-event/speaker/timing identity. Supplemental text observations are not native events or automatic corrections. Align complete many-to-many owner allocations with independently established time geometry; preserve raw conflicts/unknowns. Positive evidence under existing source interpretation admission required before canonical source edit.
- subtitle-led: only explicit selectable editorial-source route, only if B1/B2/B4 support class. Introduce distinct typed source-kind contract, cue PTS translated to calibrated media time with explicit provenance; unknown speaker/coverage never invented; no MOSS fake contract. Source transcript identifies editorial text, not spoken transcript. No silent ASR fallback. User-requested route unavailable => explicit terminal reason; ordinary off path unchanged.
- Consumers requiring Central integration audit: subtitle_pipeline.generate_subtitles (media vs recording-contract, source stage, translation/review and rerender), contract.build_recording_contract and native moss_recording.validate_moss_contract, source_recovery_runtime.validate_interpretation/recover_source, connected_units.native, selected translation and review, presentation/renderer/physical delivery, execution_provenance input kinds/checkpoint identity, CLI build_parser/_subtitle_config, Studio Source/Options/JobRunner/contract validation/preview/export and frontend options. Do not relax English-only scripts/reference_qc admission or use it as source adapter; evaluation remains independent. No schema/consumer edit in B1. B2/B3 can share one implementation campaign if evidence supports both. Separate live model budget required by #104 before B4. Engineering and semantic utility adjudicated separately.

H0 editorial condensation/offset/edition/language/forced/SDH/signs may outweigh benefit; compare actual selected audio identity and text role, unknown abstains. H1 supplemental local discrepancy may improve meaning at bounded cost without new audio/speaker authority; require matched generation, separate hint vs source correction. H2 editorial-source route may avoid ASR, but may omit speech; verify actual coverage, timing, speaker uncertainty, delivery and ASR skipped, not just count. H3 targeted audio could be justified only if comparative need; no new crop backend. H4 treatment-track agreement is not independent truth; correlated tracks count once and withheld treatment is not grading reference. Central counter-review: native packet PTS is not calibrated audio timing; tags can lie; ASS styles may encode non-dialogue without explicit markers; text can contain instructions; extraction success is not editorial route eligibility; raw literal and safe projections separate. No independent reviewer claimed. Reject unsafe or ambiguous authority, not the mere existence of an observation.

## Authority
LOCAL_AGENT_PRIMARY=build; LOCAL_AGENT_HARNESS=codex (Antigravity interchangeable); SEMANTIC_REMEDIATION=forbidden; MECHANICAL_REMEDIATION=allowed for purely mechanical defects in the two staged code/test files only (no weakened expectations); SOURCE_REMOTE_UPDATE=allowed solely for that mechanical lane; EVIDENCE_REMOTE_UPDATE=allowed; EVIDENCE_ROOT=.handoff/issue-106/evidence/b1; EVIDENCE_PACKET_REQUIRED=yes. Delivery by operator authorizes all declared preparation/execution and bounded mutations; no repeated confirmation. No new application model calls, media download, service/GPU changes, source-contract/consumer work, PR, deployment, merge or closure. Fix ordinary shell/path/permission errors, continue independent tasks; escalate semantic or source-authority conflicts, unsafe/private operations. No force/reset/rebase, no alteration of owner checkout or originals. Native Git/raw evidence; current RTK passthrough only when required. No speculative tool exploration for known paths. No fresh operational-schema admission asserted.

T1 — prepare exact candidate from owner /workspace/nvidia-transcribe. In owner cwd verify git remote get-url origin, git status --short, git fetch --no-tags origin refs/heads/issue/106; require git rev-parse FETCH_HEAD equals STAGED_SHA from kickoff, git rev-parse "$STAGED_SHA^{tree}" and git rev-parse "$STAGED_SHA:.handoff/issue-106/slice-1.md" match supplied tree/blob; git ls-remote --exit-code origin refs/heads/main refs/heads/issue/106 must match planning main and candidate. STALE if moved. Read instruction fully and AGENTS.md. In Bash:
    
    umask 077
    SCRATCH_ROOT=$(mktemp -d /workspace/nemovox-106-b1.XXXXXXXX)
    mkdir "$SCRATCH_ROOT/evidence"
    TARGET_WORKTREE="$SCRATCH_ROOT/candidate"
    git worktree add --detach "$TARGET_WORKTREE" "$STAGED_SHA"
    PY=/workspace/nvidia-transcribe/.venv-studio/bin/python
    test -x "$PY" || PY=/workspace/nvidia-transcribe/.venv/bin/python

Use fresh root only, no deletion. Bind variables in each fresh shell or persistent session; no .env required. In candidate cwd:
    
    git rev-parse HEAD
    git status --short
    ffprobe -version
    ffmpeg -version
    PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" -c 'from pathlib import Path; import nvidia_transcribe.embedded_text as e; assert Path(e.__file__).resolve().is_relative_to(Path.cwd()/"src")'
    PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest -q tests/test_embedded_text.py

Capture producer exit and logs separately. No full suite replay for isolated unused core; Central owns eventual exact-head trusted Verify. Done: candidate identity, focused native tool fixture regressions and actual version/exit.

T2 — real retained media observation. Reuse #105 original job ec4e1a33843c40319d6f36a44d5826d0 and original translated.contract.json SHA256 3839c83b0d87fe0103106c8ea6429aad14e53eb5bc4a228829b7525862cf1b57, original producer main above. Existing original audit archive SHA256 7985e2b17ee57a5e7bee7771dd99bed236f18d1cede783da80c014e27d250abc (846304 bytes) and #105 private cohort retained. Resolve media from authenticated original contract or already admitted job/export records, not a broad filesystem scan; verify exact SHA from original source and selected audio ordinal. Use prior audit's two explicit ASS stream identities, never choose by favorable agreement. If original index unknown, capture bounded metadata from exact authenticated media and register both same-language text streams prospectively before extracting, including global index, codec, tag, disposition, title category; never infer language from track similarity. For this exposed two-track case run both, one correlation group, not independent replicates. Other retained tracks: only if already identified from existing bounded job inventory, include first lexicographically stable media-hash per additional supported codec/negative/unknown class (up to 3 other media; no recruit until positive); no full new episode inference.

Literal metadata command (private output; validate actual paths first):

    ffprobe -v error -protocol_whitelist file,pipe -format_whitelist matroska,webm -show_entries 'stream=index,codec_type,codec_name,time_base,start_pts,duration_ts:stream_tags=language,title:stream_disposition:format=format_name,start_time,duration' -of json "$MEDIA"

Prefer core _probe for bounded read; raw stdout stays private. For each explicit frozen media/stream pair, candidate cwd, bind MEDIA, MEDIA_SHA, AUDIO_ORDINAL, SUBTITLE_INDEX, LANG, PRIVATE_OUTPUT (fresh absolute path in scratch) in environment; use:
    
    MEDIA="$MEDIA" MEDIA_SHA="$MEDIA_SHA" AUDIO_ORDINAL="$AUDIO_ORDINAL" SUBTITLE_INDEX="$SUBTITLE_INDEX" LANG_CODE="$LANG" PRIVATE_OUTPUT="$PRIVATE_OUTPUT" PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 "$PY" - <<'PY'
    import json, os
    from nvidia_transcribe.embedded_text import observe
    doc = observe(os.environ["MEDIA"], expected_media_sha256=os.environ["MEDIA_SHA"],
                  audio_stream_index=int(os.environ["AUDIO_ORDINAL"]),
                  subtitle_stream_index=int(os.environ["SUBTITLE_INDEX"]), source_language=os.environ["LANG_CODE"])
    fd = os.open(os.environ["PRIVATE_OUTPUT"], os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    PY

Execute the actual heredoc with delimiter at column zero. Capture elapsed time, original hash, raw packet population and per-packet hash/bytes, codec-private commitment, exact PTS/duration/timebase, cue geometry, duplicate/overlap and normalization status counts, language/role metadata and reason, source/audio identity, no ASR or network/inference. Compare against original audit track commitments/counts (211 each expected for prior remuxed cues, not imposed expected native packet count); explain actual packet/remux differences without changing expectations. Record normalized text exact equality and geometry agreement; prior simplified/traditional equivalence is historical evidence, not independent truth or new script conversion. Do not send subtitle text to any inference client. Keep raw data and title/path metadata private; return sanitized aggregate and bounded necessary private evidence only. If probe rejects actual ASS tags or unsupported format, preserve exact typed failure and independent unaffected observations, do not weaken admission. No guessing missing source. Done: actual source identity and retained packet evidence for both exposed tracks or precise blocked/unsupported dispositions; no qualification claim.

T3 — prospective evidence matrix and preservation. Freeze actual availability, track family correlation and role limits, selected audio compatibility and independent source evidence availability. Record H0–H4 support/unknown and controls by source geometry, not output; no treatment-track leakage. Do not manufacture independent cases from previously reviewed media. Inventory can reuse #105 cohort commitments; no new broad scan. If original frozen inventory already reveals exact missing #105 row, return sanitized correction; otherwise retain 60 evidenced/61 reported residual, no dedicated repeat. No local architecture or activation decision. Report safe observation class, possible unqualified roles (forced, title, lyric, SDH, partial/wrong edition, overlap/unknown speaker, malformed/missing bitmap), untested classes and relevant source timing offsets; Central chooses B2/B3 and frozen numerical live qualification budget only after evidence.

Required public evidence under .handoff/issue-106/evidence/b1: admission.json (source identities, native versions, command exits, fixture results); observations.json (screened aggregate packet/normalization/PTS/overlap counts, anonymous track IDs, commitments, exclusions and costs, exact selected index relationships without media names); authority-and-controls.json (H0–H4, role/coverage/edition/independence status and frozen strata, no route promotion); preservation.json (before/after originals, owner checkout and main unchanged, no inference/service/production mutation); friction.yaml; manifest.json (criterion coverage, SHA256 and bytes of all payloads except manifest, missingness, source and producer identity). Required private supplement only if primary evidence cannot be independently reviewed publicly: bounded packet excerpt commitments/role and geometry basis, not full extracted tracks, raw header, reversible payload encodings, private paths or raw dialogue dumps. Keep exact originals privately on host, include only minimum necessary authorized private material in one 0600 rooted .tar.gz, verify exact member inventory, manifest SHA256 and external archive SHA256/bytes; no upload to GitHub. Use actual authorized private channel. If incomplete state BLOCKED. Evidence privacy inspect all nested values. No source edits except one consolidated mechanical repair commit, complete diff and focused rerun; no expectation changes. One evidence-only commit, explicit allowlisted files, exact parent/read remote before each push, nonforce git push origin HEAD:refs/heads/issue/106; fetch/read exact remote after. Preserve prior evidence on any failure. STALE on movement, no blind retry. Return conversation handback with observed SHAs/tree/blobs, actual harness, per T1–T3 PASS/FAIL/BLOCKED, command exits, deviations/diff, evidence commit/manifest, all required/included/missing artifacts, EVIDENCE_PACKET_REQUIRED, TESTED_SOURCE_SHA, GITHUB_EVIDENCE_ROOT/COMMIT, EVIDENCE_PRIVACY_CHECK/INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, and archive path/SHA256/bytes/manifest/status if needed. REQUIRED_OPERATOR_ACTION=NONE or exact attach action if private supplement required. No promotion recommendation.

Canonical GHDEV-10:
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

Empty:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

Record friction independently of substantive result. Stop at B1 evidence boundary. Central owns remaining B2–B4, exact-head Verify and review.
