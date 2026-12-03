# Issue #54 A3 — reference-supervised modality and delivery qualification

## Authority and scope

Accepted production main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc. Evaluated A2 head 95565964a449a534dd4a30ea0920e1f87eeb9333. Read AGENTS.md, #54, [A adjudication](https://github.com/fvanevski/nemovox/issues/54#issuecomment-7361422714) and [A2 adjudication](https://github.com/fvanevski/nemovox/issues/54#issuecomment-7362429558). Operator authorized reference-supervised A3 instead of deferral, specifically read-only discovery under /media/filip/Media Library/Library/Anime. This is one coherent campaign, same experimental branch, no new PR or production edits. All previous A/A2 results and evaluated heads remain preserved. A2 handoff whitespace-only defect corrected centrally in A3; do not retrospectively mark A2 diff gate green.

Purpose: independent annotated subtitle witnesses for modality, lexical linkage, and actual ordinary dialogue delivery; test existing retain/local/region/context policies, not invent/tune a classifier. References are evaluation-only. Explicit songs are not necessarily ineligible; reference omission is not absence of speech or narrative irrelevance. Use paired ordinary English track as an editorial witness, and optional predeclared region-level editorial assessment where actual evidence supports it. Treat all labels as conditional reference-derived evidence pending Central qualification. No assisted arm oracle: reference annotations cannot become candidate confirmation inputs, even temporarily. Compare nomination recall against positively linked song evidence post hoc instead. No generic new model, ASR repeat campaign, H7/H8 redesign, early inference gating, service upgrade, broad repository work or deploy.

## Exact source / host preparation

Use Codex Build (as prior) or appropriately authorized OpenCode Build/Hermes. Read the controlling handoff and exact branch AGENTS.md. Owner checkout normally /workspace/nvidia-transcribe. Verify origin, owner HEAD/status and remote main/issue refs. Use current admitted raw Git route; Codex live RTK-prefix overlay uses rtk proxy git ... for complete ordinary Git readback. Do not bypass permission denial. Fetch --no-tags exact issue branch (no prune), verify FETCH_HEAD against kickoff exact SHA and tree, isolated detached worktree. Preserve owner checkout, Studio PID, unrelated services and jobs. Use owner interpreter $PY and env PYTHONPATH=src:. from exact worktree. Verify imports and host/worker identity, resource configuration and readiness. No new models or installs. Use existing admitted MOSS, CPU FireRed AED, existing qualified LID route (e.g. prior #53 route where available), and accepted Riva/review resource settings for conditional downstream. Verify actual worker readiness, not free VRAM threshold alone; use normal lifecycle, no eviction of unrelated services. Record exact native commands, outputs, actual resource/checkpoint/worker hashes, elapsed/tokens, pre/post lifecycle. Local agent may recover routine path, worktree, interpreter, metadata inspection, resource binding and deterministic host friction; no semantic source/test changes. Substantive defect: return exact repro, continue unaffected cases if feasible; no bypass or silent repair. Private workspace 0700, umask 077, new paths for each attempt. Use shell builtin time; seal logs outside archive.

    env PYTHONPATH=src:. "$PY" -m pytest -q tests/test_reference_modality.py tests/test_delivery_disposition_experiment.py -m "not gpu"
    env PYTHONPATH=src:. "$PY" -m compileall -q scripts
    git diff --check 95565964a449a534dd4a30ea0920e1f87eeb9333 "$SHA"
    git diff --check 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc "$SHA"
    git diff --exit-code 95565964a449a534dd4a30ea0920e1f87eeb9333 "$SHA" -- src scripts/delivery_disposition.py scripts/evaluate_delivery_disposition.py scripts/qualify_source_modality.py scripts/modality_listening.html tests/test_source_modality_listening.py tests/test_delivery_disposition_experiment.py

Synthetic regression includes real FFmpeg, reference isolation, native-contract reconstruction and tamper rejection, not real speech/song truth. No repeated full non-GPU or Studio suite on unchanged production tree. Reuse A exact physical and CPU evidence by criterion. Fix no tests merely to obtain green.

## 1. Discover and predeclare an informative cohort

Set LIBRARY='/media/filip/Media Library/Library/Anime'. Do not modify media, sidecars, mount, permissions, library manager or user data. No external upload, no cloud/Antigravity audio submission, no downloading reference media. All inventory and track data private.

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality inventory --root "$LIBRARY" --limit 120 --output "$ROOT/inventory.json"

The staged inventory enumerates supported media extensions and probes a deterministic round-robin by immediate title group (not output-based sampling). If needed a single expanded inventory up to 500 is allowed; record coverage, inaccessible files, time and failures. Prefer Japanese original audio, actual same-language SDH/CC or full dialogue ASS with explicit marked lyrics plus ordinary English full-dialogue track; non-Japanese original language acceptable if distinct. Ordinary track must match same original audio/cut, not dub-only, signs/forced-only or commentary. Language metadata is discovery, not proof. Rank by admitted annotation/track completeness, source/target language alignment, distinct title/recording and plausible diversity (OP/ED, insert song, dialogue over music, ordinary speech). Inspect up to roughly 6-10 promising independent media files, proportionate to actual track availability; no broad exhaustive extraction. Select 2 primary independent full episodes (normally 20-30 min, different shows/song groups) and one optional predeclared reserve, not the exposed DotSR episode or same-cut derivatives. Prefer one actual insert-song/mixed or spoken preview opportunity when discoverable from references alone. If same-language annotated tracks rare, accept a clearly marked English ASS/SDH translated track as a temporal diagnostic, optionally paired ordinary English; distinguish it from stronger same-language evidence. A lyrics/signs-only track is limited, never proof of absence of dialogue. Text ASS and SubRip supported, no new OCR/dependencies for bitmap PGS/VobSub or conversion of unidentified styles. Report unavailable classes. Do not choose cases by existing detector outputs, MOSS recognition or exclusion success; selection and reserve rule sealed before candidate inference.

Use ffprobe inventory stream indices: --audio is ordinal among audio streams, --track is absolute stream index, repeat for each selected text track (modality, optional ordinary English). Neutral private case IDs c01/c02/c03. For each:

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality inspect --media "$MEDIA" --audio "$AUDIO_ORDINAL" --track "$MODALITY_INDEX" --track "$ENGLISH_INDEX" --output "$INSPECT"

Omit second --track if no valid paired ordinary track. Inspect copies native ASS/SubRip with FFmpeg, retains original packet timing inventory and parsed cue inventory, verifies every event against original packet PTS/duration. Reject nonzero/ambiguous input clock (>50ms), packet/timing mismatch, missing required timestamp or source identity mismatch, preserve failure, select another eligible predeclared discovery candidate before inference. Do not manually fit time offsets to observed native words. No media mutation. Audio track identity requires actual language independently of embedded subtitle text or metadata before language-specific MOSS where feasible: use existing admitted local LID / competent direct observation; save bounded representative multi-window receipt with hashes/method/results and uncertainty. Check native text actual language after recognition before downstream, stop mismatch rather than relabel. No new LID or audio-inference service. Existing direct language knowledge/verified prior receipt may suffice for matching original audio; metadata alone insufficient, uncertain language case not primary qualified evidence. Original audio/reference correspondence: inspect track language, edition, intended audio, actual coverage/sample text, track provenance and cue conventions, source clock. If correspondence uncertain, reject for strong witness or report diagnostic only with explicit limitations; never claim independent authorship merely from different stream index. All selected tracks, audition/role evidence, selection and prior exposure recorded before candidate results.

## 2. Reference-only admission and editorial survey

Prepare an admission JSON for each case using actual observed data, not source code edits. Example schema (illustrative values and IDs only; replace with evidence):

    {
      "case_id": "c01",
      "exposure": "independent",
      "selection_basis": "Pre-candidate title, track and control selection rationale",
      "source_language": "ja",
      "language_evidence": "Actual independent audio language receipt path/hash and observed results",
      "recording_independence": "Distinct title/episode/song group, prior exposure and cut evidence",
      "modality_track": {
        "index": 2,
        "language": "ja",
        "provenance": "Actual observed author/release/track identity and limitations",
        "role_basis": "Evidence of same audio/cut and full dialogue plus explicit lyrics",
        "coverage_scope": "full_dialogue",
        "rules": {
          "styles": {"Lyrics": "song", "Dialogue": "dialogue", "Signs": "non_dialogue"},
          "unmarked_dialogue": false,
          "lyric_marker_mode": "paired_each_line",
          "basis": "Actual inspected convention and samples; not inference from style name alone"
        }
      },
      "ordinary_track": {
        "index": 3,
        "language": "en",
        "provenance": "Actual observed ordinary track provenance and limitations",
        "role_basis": "Full ordinary-dialogue track for same original audio/cut, not signs/forced-only",
        "coverage_scope": "full_dialogue",
        "rules": {"styles": {}, "unmarked_dialogue": true, "basis": "Reviewed unmarked dialogue convention"}
      },
      "editorial_regions": []
    }

For SRT use styles {}, explicit reviewed unmarked_dialogue convention when appropriate; default unknown. ASS maps actual style names to song/dialogue/non_dialogue/unknown; unknown styles stay unknown. Treat italic text alone as formatting, not singing. Marker default paired_each_line; leading_each_line or paired_block allowed only when actual inspected convention supports it. Mixed lines, incomplete markers, uncertain styles/description tags unresolved; explicit non-dialogue layers can include verified sign/drawing/duplicate decorative or translated lyric overlays, not meaningful dialogue. If track is limited lyrics/signs, coverage_scope lyrics_only; do not admit editorial exclusion positives from it. ordinary_track null if absent; full dialogue only, forced track rejected. A translated modality track is useful temporal evidence but not native lexical linkage. No auto promotion from metadata or style name.

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality survey --inspection "$INSPECT" --admission "$ADMISSION" --output "$REGIONS"

Survey groups adjacent annotated lyric cues and returns their IDs, text, neighboring source/ordinary cues, explicit ordinary overlap and scene-region timing. This is reference-only, before candidate outputs. Review region-level, not every recognized owner. If actual independent reference/editorial/scene context supports non-narrative lyric omission, add an editorial_regions entry:

    {"source_cue_ids":["c00001","c00002"],"observer":"actual private identifier",
     "qualification":"actual source/scene/editorial competence and limits",
     "context_basis":"specific source/ordinary cues and contextual evidence, including scene observation when used",
     "rationale":"why these particular sung words are unnecessary for ordinary narrative delivery, beyond singing or omission alone"}

Only explicit lyric IDs from a full dialogue modality track paired with full ordinary track; do not infer lack of narrative meaning just from OP/ED location, silence in ordinary track, or continuous singing. Existing authored annotation can provide strong modality evidence even without a qualified language assessor; unresolved narrative role remains unassessed. If no genuine region assessment available, leave list empty; still collect modality/linkage/omission contrast. Do not fabricate human review, infer audio perception from text-only agent, invoke unqualified remote multimodal model, or call parallel assessor campaigns. Record source-specific caveats (shared translation provenance, licensing, omissions, time-display mismatch). No reference words are prompts, glossary, context, timing correction, detector inputs or confirmation inputs.

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality prepare --inspection "$INSPECT" --admission "$ADMISSION" --output "$CASE" --expected-commit "$SHA"

Prepare reauthenticates source content, preserves native tracks and packet receipts privately, extracts only selected audio to neutral candidate/input.wav, explicitly strips metadata/chapters/video/subtitles, verifies sole PCM stream and records decoded duration/hash and isolation receipt. All reference files are separate under reference/. Candidate side receives only neutral WAV and candidate.json (language, source identity, no reference text). Verify original media unchanged, reference/clock identities and actual language. Full candidate WAV and original media never archived. Keep private review evidence local. No burned-in visual reference pathway: candidate is audio-only. Reference-bearing source never passed to MOSS, AED, source refinement, MT, review or renderer. For candidate model calls use fresh private output dirs, clean resource configs without episode reference/glossary/overlays, no reference imports. No external endpoints for private data; confirm actual local resources.

Seal all prepared primary and reserve cases before any MOSS/AED candidate runs:

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality seal --case "$CASE1" --case "$CASE2" --case "$CASE3" --output "$COHORT" --expected-commit "$SHA"

Use actual number prepared (1-3), repeat --case; order primary1, primary2, reserve. If fewer qualified references, complete available diagnostic cases, explicit coverage limitation. Record COHORT_SHA from stdout, verify sha256sum. Save frozen admission/inspection/survey, full cohort order, selection basis, reason for reserve, model resource snapshot and actual isolation commands. Never overwrite cohort or change role maps/regions after seeing outputs. Additional post-hoc expert observations may be returned separately with provenance but do not retroactively change the frozen score.

## 3. Matched native-only acquisition, all primary cases

Use the selected source language actual code and the neutral PCM path, not original media. One ordinary MOSS acquisition per primary independent full recording, normal native resource/lifecycle; one CPU AED acquisition per admitted native recording. Preserve raw generation and original errors. Do not shorten/tune inputs after an unfavorable result. Routine environmental recovery same input, no changing model, policy or labels. If admission/worker/grammar/language failure or both primary cases lack meaningful linked or temporal positive opportunities, run the already sealed reserve if available; record why and all primary outcomes. No opportunistic replacement search after inference. Native and detector inference are needed on new independent source; avoid repeating A/A2.

    env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli process-media "$CASE/candidate/input.wav" --output-dir "$NATIVE" --source-language "$LANG" --audio-stream 0 --model-resources "$RESOURCES"
    env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli assess-source "$CASE/candidate/input.wav" --recording-contract "$NATIVE/recording.contract.json" --activity --model-resources "$RESOURCES" --output-dir "$AED"

LANG is selected actual source code, avoid changing shell locale globally (use e.g. SOURCE_LANG variable in actual commands). Native readiness and actual source-language consistency before MT/review, record raw MOSS generation, manifest, contract and detector raw receipt, stdout/stderr, tokens and costs. If detector unavailable after permitted mechanical recovery, capture missing-detector control (omit --activity), not a positive result. No new ASR to repair rejected generation or misclassified modality; preserve unsuccessful cases and use predeclared reserve. Native capture reads only candidate and output files, re-decodes deleted temporary native WAV with existing extraction path and verifies exact native audio SHA and PCM equality; reconstructs native contract from raw generation and manifest, validates actual detector key and raw/normalized tracks, produces all original A decisions. No reference input to capture. It seals candidate result before scoring.

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality capture --candidate "$CASE/candidate" --native-dir "$NATIVE" --activity "$AED/speech-activity.raw.json" --output "$CAPTURE" --expected-commit "$SHA"
    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality score --cohort "$COHORT" --cohort-sha256 "$COHORT_SHA" --case "$CASE_ID" --capture "$CAPTURE" --capture-sha256 "$CAPTURE_SHA" --output "$SCORE" --expected-commit "$SHA"

CAPTURE_SHA from capture stdout, verify independently. Native score reconstructs decisions, verifies frozen reference and capture digests, then aligns complete normalized recognized text to temporally supported same-role source cue(s) (minimum 4 alphanumeric chars, exact substring in minimal group, 70% union reference-display overlap, 250ms neighborhood, >50ms competing-cue guard). These are fixed evaluation admission contrasts, not altered detector thresholds. ±250ms sensitivity, non-promotional fuzzy similarity and temporal-only witnesses retained. No language transliteration correction or fuzzy-only eligibility; short/unlinked/repeated/ambiguous cues remain unassessed. Dialogue-linked, song-linked, temporal-only, conflict, untimed, ordinary-track overlap, paired omission, independent reviewed editorial projections separately. Count reference song/dialogue cues without exact owner match; not ASR miss rate or absence-of-speech proof. Read all actual owners and all nominations; measure local/region disagreement and actual positive coverage, false exclusion risk, abstention, contextual veto utility, cost. Report per title and evidence tier, not pooled general accuracy. Candidate confirmation arms remain unexercised; exact source-linked song below nomination gives nomination recall diagnostic only.

## 4. Conditional real selected delivery, without repeating recognition

Predeclare this downstream selection rule: after native scoring all executed cases, select the first in sealed order with material exact-linked lyric exclusion opportunity for at least one arm and no observed linked-dialogue loss for that arm, even if editorial qualification remains partial. If two distinct such cases and actual first selected physical comparison is informative, also qualify the second (max two downstream jobs). If only translated/temporal annotated positives and meaningful dialogue controls, one first qualifying temporal case may be used to assess actual translated lyric linkage and physical delivery, explicitly diagnostic. If no useful positive opportunity, no downstream campaign. No choosing solely favorable suppressor, all native case results remain in report; do not omit failed policies. Use normal accepted #52 production workflow with Riva and balanced review, same original native contract, isolated PCM (audio-only), no references/sidecars/glossary/validation overlay, default renderer config. Do not run ASR again. Existing normal source-quality behavior permitted, preserve actual source interpretation and native ownership. No forcing source interpretation off merely for favorable candidate outcome. If service unavailable/failed required review, preserve evidence, no downgrade or pretend ordinary success. Normal lifecycle and no external model endpoint. Use default flags unless actual accepted baseline requires documented equivalent resource selection. Exact command example:

    env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$CASE/candidate/input.wav" --recording-contract "$NATIVE/recording.contract.json" --source-language "$SOURCE_LANG" --target-language en --output-dir "$PUBLIC" --model-resources "$RESOURCES" --translator riva --translation-review balanced --episode-stem a3 --formats srt,ass

For default CLI renderer settings, write exact config JSON using the actual dataclass from the exact checkout (no bespoke code):

    env PYTHONPATH=src:. "$PY" -c 'import json,sys; from dataclasses import asdict; from nvidia_transcribe.subtitles import SubtitleConfig; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps(asdict(SubtitleConfig()),indent=2)+"\n")' "$CONFIG"

If using different explicitly justified actual CLI options, exact config must match; no guessing. Optional --observations "$PUBLIC/presentation.observations.json" only if actual same-job file exists. Capture again to fresh directory, same native and detector receipt, actual selected contract/config/metadata/SRT/ASS; A harness generates matched first/repeat actual physical SRT/ASS and lineage for existing six arms (assisted retain only). It compares public retain bytes and lineage; failure remains failure. Then score against same sealed cohort. Example:

    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality capture --candidate "$CASE/candidate" --native-dir "$NATIVE" --activity "$AED/speech-activity.raw.json" --selected "$PUBLIC/translated.contract.json" --config "$CONFIG" --public-dir "$PUBLIC" --output "$SELECTED_CAPTURE" --expected-commit "$SHA"
    env PYTHONPATH=src:. "$PY" -m scripts.qualify_reference_modality score --cohort "$COHORT" --cohort-sha256 "$COHORT_SHA" --case "$CASE_ID" --capture "$SELECTED_CAPTURE" --capture-sha256 "$SELECTED_CAPTURE_SHA" --output "$SELECTED_SCORE" --expected-commit "$SHA"

Add optional --observations above when present. Preserve actual public normal receipts, model response IDs/usage, source/selected immutable identity, actual renderer outputs, baseline and candidate ledger/lineage, output bytes and exact source, timing/reading pressure on independently supported dialogue, neighboring dwell, actual measured geometry (audio-only no graphic clearance assertion). Assess whether excluded selected owner actually was displayed, retained text/meaning and ownership, no new unexplained loss; separate native and selected coverage. Translated reference text alignment is diagnostic and not promoted to native modality authority. No production activation, Studio integration or early savings claim; those are conditional B. A3 is not successful B even if all experiment gates pass.

## 5. Adjudication / handback

Distinguish actual annotated lyric opportunity from MOSS recognition of it, exact linkage, temporal-only witness, detector nominations, independently supported editorial relevance, baseline physical display, candidate actual exclusion, protected speech/mixed/uncertain, missed opportunity. Per-case table counts with IDs and provenance; identify all unknown/false exclusions, region vs local disagreement and context incremental applicability. Separate coverage of independent active positive, speech-over-music, transition/preview/mixed and ordinary dialogue; no aggregate accuracy claim on selected exposed cohort. A3's strong reference evidence can materially strengthen H6 but does not magically establish absence of speech or narrative irrelevance. Any potential promotion requires all candidate exclusions supported, actual independent positive opportunities, preserve genuine dialogue and mixed/uncertain, actual selected physical benefit, no material new loss; Central reviews all evidence and decides B. If incomplete, retain accepted baseline and report supported mechanism findings, not forced campaign. No new PR, branch updates, commits, deployment, no edits to library or owner. No general H7/H8 work, no tuning thresholds or prompt.

One private self-contained mode 0600 tar.gz, safe unique regular members, manifest and SHA256SUMS independently verified. Include bounded inventory and selection records, exact track raw files and packet/cue inventories, role/admission/survey and editorial/context evidence, original-media identity and audio-only isolation receipts, language evidence (bounded neutral WAV excerpts only if necessary), cohort/source and candidate seals, original native contracts/raw generations/manifests and activity receipts, actual score/contrast lists, actual public and matched physical outputs if exercised, all failures and costs, exact source/import/static/test/host receipts and canonical friction ledger. No full media, full candidate PCM, weights, secrets, raw private material in GitHub or external apps. Preserve exact original A/A2 identities and reference prior accepted receipts, no need duplicate prior archives. Ensure all referenced private new data needed to reproduce scores included; paths alone insufficient. Archive sealing logs outside payload. Return path/hash/size/verified member/checksum counts, actual criterion outcomes, failures and recommendation.

COMMAND_SHAPE_FRICTION per event:
    scenario=<task scenario>
    requested_shape=<sanitized requested command>
    effective_shape=<actual executed/rejected command|same-as-requested|unknown>
    rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
    event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
    execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
    correction_or_annotation=<decisive diagnostic>
    replacement_shape=<successful corrected shape|none>
    recipe_reference=<GHDEV-10 recipe key|none>
    resource_reference=<resource|none>
    contract_conflict=<yes|no|uncertain>
    durable_gap_candidate=<yes|no|uncertain>

If none:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

No invented friction, no silent failure recovery. Complete independent work despite isolated blockers within authorized scope. Central adjudication required.
