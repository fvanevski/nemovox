# NemoVox

Local recording-level multilingual dialogue recognition and English subtitle generation. NemoVox preserves native timed speaker-attributed events, translates with dedicated local models, optionally reviews English in recording context with targeted audiovisual evidence, and renders SRT/ASS without another condensation model pass.

**Accepted operational route:** MOSS → configured selective source recovery → Hy-MT3 FP8 → objective failure-only PLaMo NVFP4 → owned NInfer native Messages review → deterministic SRT/ASS. [#67 NInfer transition accepted](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263); [#70 Studio/delivery accepted](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677). The strategic transition does not establish independent semantic superiority. Basalt #62 is historical. No dual execution path.

**Development and design reference:** [Application architecture, stage contracts and comprehensive control inventory](docs/ARCHITECTURE.md). It distinguishes supported job/host knobs, opt-in mechanisms, Python-level settings and fixed implementation policies.

## Capabilities

| Function | Current design |
|---|---|
| Recognition | MOSS native recording events, observed segment intervals, anonymous recording-local speakers; no routine chunk stitching or forced word alignment |
| Source quality | Geometry assessment; conditional CPU/acoustic source recovery with complete configured roles and original media; immutable native ledger and separately admitted interpreted source |
| Translation | fr/ja/zh to English via Hy-MT3, one bounded PLaMo recovery batch for objectively failed required generation; English-to-English bypass |
| Review | Balanced contextual English review by default for specialist MT; source-first proposals, exact shared-fidelity comparator, deterministic selection and ownership guards |
| Evidence | Bounded visual scenes/captions and targeted same-MOSS acoustic observations, source-cited advisory context |
| Connected units | Bounded adjacent-event translation alternatives, whole ordered allocation and preserved source ownership |
| Delivery | Phrase-aware SRT/ASS, measured auto ASS positioning, separate source/display timing and per-format lineage |
| Studio | Local media browsing/upload/public URL, contract import, transcription/translation/subtitle tasks, preview, history, logs and selective host exports |
| Continuation | Exact compatible checkpoints, inference-free offline rerender, fail-closed unknown-native-attempt protection |

The application is local and single-user, targeting the best defensible, comprehensible, coherent and cogent English rendering of the story supported by imperfect dialogue. Natural contextual reconstruction, condensation and adaptation are legitimate; exhaustive source fidelity, exact word timing and named speaker identification are not objectives. Preserve native source evidence, recoverable material meaning, useful speaker distinctions and readable display. The #76 consolidation retires generic text translation and imported-contract source rewriting; the canonical reasoning path is owned Qwen4 native review/vision. Specialist FR/JA/ZH-to-English translation and English passthrough remain supported. CLI source-only bypass remains explicit and requires review off. Optional semantic mechanisms are off by default; source separation remains research-only.

## Requirements and configuration

Use actual installed local assets and compatible interpreters. Example paths are provisioning targets, not evidence of installation.

- Python >=3.12 for the application; base dependencies OpenAI client, HTTPX, PyYAML. Isolated model-compatible workers, separate Studio FastAPI/Uvicorn environment and Node/npm frontend.
- FFmpeg/ffprobe, native libass and fonts for measured ASS placement. Passes that decode the whole video use the GPU decoder (`-hwaccel cuda`) when FFmpeg offers it, otherwise the CPU; for H.264, HEVC, VP9 and AV1 the frames are the same.
- Local MOSS checkpoint/worker, selected Hy-MT3/PLaMo runtime and authenticated private specialist manifest, local NInfer executable, configuration and model pack.
- Linux user systemd session, common cooperative lifecycle lease and measured GPU capacity. Selected MT requires 24000 MiB free, NInfer 27000 MiB. Single RTX 5090 32 GiB is the qualified host, not a hardware guarantee.
- Optional CPU source-evidence roles/checkpoints only when configured. No implicit model downloads, CPU downgrade or unrelated workload eviction.

Configure [model resources](docs/model-resources/CONFIGURATION.md) and [lifecycle](docs/model-resources/LIFECYCLE.md) using [registry example](configs/model-resources.example.json), [NInfer TOML example](configs/qwen4-d7-vl.example.toml), and [lifecycle example](configs/model-lifecycle.example.json). Select actual absolute paths in ignored private local configs (0600); use credential indirection, not committed credentials. The selected specialist manifest has an exact admitted digest; do not synthesize an admission record.

From repository root in the already provisioned project interpreter:

```bash
export NEMOVOX_MODEL_RESOURCES="$PWD/configs/model-resources.local.json"
export NEMOVOX_LIFECYCLE_CONFIG="$PWD/configs/model-lifecycle.local.json"
export PYTHONPATH=src:.
python -m nvidia_transcribe.cli --help
python -m nvidia_transcribe.cli generate-subtitles --help
```

Explicit `--model-resources PATH` wins over registry environment selection. These commands do not start models or qualify their availability.

### NInfer selected profile

By default Qwen4 on Basalt (`qwen4_basalt`) serves translation_review, visual_inspection and most other reasoning calls, and Qwen4 on NInfer (`qwen4_local`) serves picture cards and the visual addressee check. They run one at a time at owned loopback `http://127.0.0.1:18082/v1`, alias chat; the `reasoning` configuration section can change the resource of any use. Operator-managed NInfer D7-VL: Neroued Qwen4-35B-A3B pack, DFlash2 full/adaptive draft 7, INT8 KV, FP32 linear state, disk PLE, context 262144, vision enabled, one active request, 3 GiB memory headroom, prefix reuse with checkpoint interval 16384 and no host cache. Use the actual installed TOML as a template; see `configs/qwen4-d7-vl.example.toml`. Each owned session derives a private configuration with its own authentication key and dedicated port, never the resident host LLM route on 8001. Explicit bounded greedy Messages controls override server generation defaults. The application preserves its conservative answer reserve and never silently falls back.

## CLI workflows

Use actual spoken language and audio-only ordinal for fresh media. Commands below assume the configured environment above.

```bash
# Full ordinary subtitle job
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --source-language ja --audio-stream 0 --output-dir outputs/episode

# Recognition only
python -m nvidia_transcribe.cli process-media episode.mkv \
  --source-language ja --audio-stream 0 --output-dir outputs/recording

# Retained native recording, with original media for adaptive evidence
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --recording-contract outputs/recording/recording.contract.json \
  --output-dir outputs/subtitles

# Non-destructive native geometry assessment
python -m nvidia_transcribe.cli assess-source \
  --recording-contract outputs/recording/recording.contract.json \
  --output-dir outputs/assessment

# Explicit CPU acoustic activity assessment (requires configured role)
python -m nvidia_transcribe.cli assess-source episode.mkv \
  --recording-contract outputs/recording/recording.contract.json \
  --activity --output-dir outputs/activity

# Primary-only translation
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --source-language ja --translation-review off --output-dir outputs/primary-only

# Text-only English review, without new supplementary media observations
python -m nvidia_transcribe.cli generate-subtitles episode.mkv \
  --source-language ja --review-evidence off --output-dir outputs/text-review

# Offline render from admitted translated output
python -m nvidia_transcribe.cli generate-subtitles \
  --re-render --output-dir outputs/episode --ass-layout raised_main
```

Original media must be explicitly supplied for adaptive evidence; contract-only imports do not follow arbitrary embedded source paths. Native source recovery continuation may bind the original working output location; preserve a separate backup instead of relocating path-bound crop state. Use a separate output root for independent experiments.

Compatible completed work is reused by default. `--fresh` and `--fresh-translation` request respective recomputation; they do not bypass a surviving native-attempt intent (including retired Basalt uncertainty). Unknown HTTP/transport/native outcomes fail closed and preserve private unresolved metadata. Only known native length allows bounded completion-cap retry; defined completed-response structural recovery is separate. Offline rerender uses admitted translated contract/observations, not newly supplied semantic controls. Incomplete current specialist translation blocks stale offline delivery.

## Browser Studio

React/Vite frontend, local FastAPI API, one-job CLI-owned queue. No GPU workers loaded into the web process. Use the same configured resource registry and separate Studio interpreter. Build from web/ with npm ci, npm test, npm run build when provisioning or changing frontend inputs.

From repository root, after provisioning the actual interpreters and frontend:

```bash
export NEMOVOX_CLI_PYTHON="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD/src"
.venv-studio/bin/python -m uvicorn nvidia_transcribe.studio_api:app \
  --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765. Use the existing deployed user service instead of starting a competing copy. Configure NEMOVOX_MEDIA_ROOTS, NEMOVOX_EXPORT_ROOTS, NEMOVOX_STUDIO_JOBS and NEMOVOX_STUDIO_UPLOADS as needed. Local root-restricted media and export paths; internal job artifacts remain separate from selected host exports. Keep one Uvicorn worker and loopback-only operation. This is not a hardened authenticated LAN/public service. Status/startability is not completed inference proof. See [Studio](web/README.md), [architecture](docs/gui/ARCHITECTURE.md), [workflow](docs/gui/SUBTITLE_WORKFLOW.md) and [outputs](docs/gui/STUDIO_OUTPUTS.md).

## Controls and optional mechanisms

| Setting | Ordinary default | Alternatives |
|---|---|---|
| Source quality | auto | on/off; full recovery requires configured roles and original media |
| Translator | specialist | none explicitly (CLI source-preserving bypass, review off) |
| Source preservation | deterministic | no independent source-rewrite model |
| Style | natural | literal, expressive |
| English review | balanced | conservative, expressive, off |
| Context | bilingual, 160000 UTF-8 bytes | english, context budget, advanced before/after and batch controls |
| Evidence | auto, 3 requests per batch | off or 0–12; visual frames 3–8 (6); visual thinking is set per use in the resource configuration (8192) |
| Glossary | auto: matching operator glossary plus accumulated series terms | explicit YAML/JSON or comma-separated terms; `--series-glossary off` diagnostic override |
| Recognition hints | auto (Mandarin, Japanese): source-language track, then series names, then a reasoning proposal | `--recognition-hints off` diagnostic override |
| ASS | auto, 3 lanes | standard/raised_main, 2 or 3 lanes, opaque box |
| Display | 42 chars, 2 lines, 1.2–6.5 s | CLI limits and Python-level rendering settings |
| Output | srt,ass | requested formats, stem, sidecar directory and explicit overwrite |

Every reasoning call has a named entry with its effort, thinking limit, answer limit and optional model in the `reasoning` section of the resource configuration; see [reasoning uses](docs/model-resources/CONFIGURATION.md#reasoning-uses). By default, ordinary managed proposal and comparison use high effort and evidence proposal low effort, all with 16384 thinking and 24576 total output; proposal stages allow a bounded length retry at 32768. Request-level budgets must leave the application answer reserve plus closure allowance. Native attempts, full usage and terminal state reconcile before acceptance. Exact complete thinking count may be unreported.

[Semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md): `--semantic-config PATH` or Studio advanced semantic JSON. Version 1 supports optional source interpretation, one/two hypotheses, source-supported adjudication, separate proposal/comparison conditioning, primary preservation on unresolved adjudication, provisional English masking, meaning contrast, global/progressive narrative catalog and reconciliation, staged preferred selection, source/local/practical comparison exposure, bounded continuity smoothing, context/batch overrides, per-stage envelopes, and the #114 candidate `corrective_realization_limit` override. Default/empty config introduces no optional advanced stage. See [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md) for exact fields and [full control inventory](docs/ARCHITECTURE.md#9-complete-public-control-inventory) for dependencies, public versus internal options, engine settings and research-only mechanisms.

The reviewer assesses explicit occurrence-owned evidence need and source-cited discourse terms. Visual literal captions and scene observations are distinct; same-MOSS acoustic crops are alternative observations. None rewrites canonical source. Exact shared-fidelity findings compare the primary and proposed English; application-derived selection is guarded. A changed complete group with all nominations skipped solely by batch budget can complete limited comparison with explicit missing-evidence receipt. Mixed/failed evidence follows existing deferred policy. No repeated budget resets on continuation.

With a `speech_activity` resource, recognition also checks whether a long opening song or music made the event times drift; if so, the recording is recognized once more with the parts of the opening that hold no speech muted, and the better pass is used. See [opening check](docs/source-reconstruction/NATIVE_DIALOGUE.md#opening-check).

Recognition hints are application-managed for Mandarin and Japanese source audio, for CLI and Studio jobs alike (a retained native recording plus its media, as Studio runs it, serves as the first pass). MOSS can mis-hear a recurring name as a same-sound phrase, which later stages then translate literally. After the first recognition pass, hotwords are chosen from the first available tier: (a) an embedded subtitle track in the source language (a text track whose language tag matches; Simplified preferred for Mandarin; SDH, forced and sign tracks ranked last), admitted only when it agrees with the recording, from which names the first pass wrote with same-reading characters in at least two events are taken; (b) names adopted in other episodes of the same series and matched by reading (`<series>.<lang>.recognition.json` beside the series glossaries); (c) one bounded Qwen4 request that may propose characters for recurring addressed names, admitted only with an identical reading. If a tier yields hotwords, MOSS hears again, with its documented hotword hint, only the places where the first pass wrote characters that read like a hotword (8 s of audio either side, overlapping clips joined, all clips in one model load); the recognizer still decides every event from audio. The clips are spliced into the first pass (`recognition-hint-splice/v2`): an event takes the hinted reading only where a clip writes a hotword over same-reading first-pass characters, inside one first-pass event that overlaps the hinted event in time. Event identity, timing, speaker and the remaining text stay first-pass, and other hinted changes (other words, punctuation, segmentation, removed events) are not taken. Title marks the recognizer added around a hotword are kept only where the track writes them. Spliced rows carry `recognition_splice` with the first-pass text, and the contract's `native_dialogue.recognition_splice` ledger lists every clip and splice. If the recognizer stops partway, the clips it finished are used and the rest stay unresolved; if it never starts, the first pass is used. In both cases the job continues, and a failed or unresolved proposal request leaves the job without a hint rather than failing it (never replayed). Traditional and Simplified spellings of the same word are not treated as substitutions. Acoustic evidence crops of a hinted recording carry the same hotwords. When an adopted word is one the first pass already used as a name (a whole-line address, or before an address suffix) and one of its characters has more than one reading, a romanization built from the reading the first pass heard is given to translation and review as an example, kept separate from operator glossary examples and without operator authority (`name_readings` in the receipt). Coined terms and names with only one possible reading get none. The first pass and the clips are kept, and the decision, the tier and the hotwords are recorded in `recognition-hints.json` and under `recognition_hints` in `subtitles.metadata.json`. Whole-bracketed cues (notices, credits, end-card quotations) are treated as cards and excluded from hotword mining and agreement. When a track is admitted, `source-track.alignment.json` also records, for every event of the adopted recording, the track text it corresponds to (time-local character alignment, so cues spanning several events or events spanning several cues are projected per event) and a difference class: `identical`, `format_variant` (interjections, particles, numerals, variant forms, disfluent repetition), `same_reading_difference`, `lexical_difference` or `no_track_text`, plus unmatched and excluded cues. The record is evidence only; it changes no source text. When source quality runs, events whose track text differs materially (a same-reading or lexical difference beyond one added or omitted function word, and not a lyric: when the track marks lyrics with music-note cues, events aligned to marked cues are excluded and its unmarked cues are dialogue, including dialogue over music; a track without such marks falls back to excluding events mostly inside a sung passage: detected singing that, joined over pauses of up to 3 s, lasts at least 30 s. Shorter singing fragments, which the detector also hears in shouting or processed voices, exclude nothing; speech over a long insert song stays excluded) are listed as unresolved nominations under `source_track` in `source-quality.json`, with the events that have no track text. Whatever admission leaves open is also listed there as `unresolved_alternatives` and written after its line in `refined_source_transcript.txt` as `⟦track: …⟧`, the line as the track would write it (text the track takes from a neighbouring line is left out). The marker is for the reader only: the canonical source, the translation input and `raw_source_transcript.txt` do not contain it. A nominated event takes track readings only under a declared rule (`source-track-admission/v2`), decided per material difference unit so a line can take some units and keep the native reading for the rest: a same-reading unit takes the track's written form (the recognizer's own reading supports it); a unit the track omits is never taken; text a unit adds that a neighbouring native event already holds is a cue-boundary artifact and is not taken; a unit that would rewrite a name the recognition hints adopted keeps the adopted spelling; any other unit needs configured source recovery to crop that event (every track nomination gets a recovery window from its own budget, placed before the shared budget and bounded only by a ceiling of 6 windows per minute of recording; the shared budget then goes where the track shows a missed line or an event that lasts well outside its own cues) and an independent recognizer observation (the segments that mostly overlap the event) that the line explains better with that unit replaced: by at least half of the unit's tokens and at least one, measured as longest common subsequence over toneless pinyin or kana, so a short difference in a long line is not diluted. Admitted readings replace only the materially different characters (native punctuation, interjections and numeral style are kept), keep the event's timing, speaker and identity, and are recorded as `source_track_reading` decisions in the source interpretation with the native text, cue IDs and evidence; everything else stays unresolved with its reason under `source_track.dispositions`. In translation review, a caption read whose reference event has aligned track text is answered from the track instead of video frames: the literal is bound to that event and its cue IDs, marked as editorial writing rather than speech, makes no physical request and uses no evidence-budget slot; other reads, and events without track text, keep the ordinary path. An unresolved track difference is also shown to the review beside the unchanged native source as `source_track_literal`. Without an admitted track the review is unchanged. English or other target-language subtitle tracks are never read. Without hotwords, or without a place that reads like one, nothing is heard again. Reading comparison uses `pypinyin` and `pykakasi`.

When a source-language track is admitted, its on-screen cards (cues, or whole lines beside a spoken line, written in brackets) are recorded in `source-track.signs.json` (`nemovox-source-track-signs/v1`), bound to the digest of `source-track.alignment.json`. Each entry keeps the track cue ID and time, the text without brackets, its lines, and the structural signals that chose its class: `title`, `credit_disclaimer`, `name_caption` or `profile`. Marked lyrics are left out, as are short bracketed cues of a track that annotates sounds and speakers (three notes within spoken lines, or notes on their own line in at least 5% of dialogue cues; fewer are cards shown while someone speaks), and a bracketed cue whose words the recording speaks with no dialogue cue of its own (an inner voice or narration, already delivered as dialogue). Signs are editorial text, not speech: they never become dialogue events or enter source quality. A track without cards, or no admitted track, leaves no record and adds no request.

Signs are translated with the dialogue (`source-track.signs.translated.json`, `nemovox-sign-translation/v1`). Each distinct card text joins the specialist MT batch after every dialogue request, so no extra model start is needed; long cards are split at sentence ends. A failed sign neither fails the job nor starts the fallback model. After the dialogue review, at most two Qwen4 requests in the same session (24 cards each, separate from every dialogue budget) correct the drafts, given the operator glossary, the term renderings the dialogue delivered, renderings from earlier episodes, and delivered lines that share the card's words. Short titles alone cost no request. Each returned item is admitted separately; an unusable one keeps its machine translation with the reason, and a card the specialist could not translate is `unavailable`. `sign-review.checkpoint.json` is reused on resume, regenerated when its inputs change, and never replayed after an unresolved attempt. Entries keep the cue ID and time, both English versions, receipt digests and whether each known term agrees with the dialogue. The same review judges each card's `purpose` from its source text, separately from its English: a card that only asks the viewer to scan, follow, join or buy something is `promotion` and is withheld; every other translated card is delivered, including when the review is off, fails or gives no judgement. Counts are reported under `signs` in `subtitles.metadata.json`.

Signs are rendered after the dialogue is final and never change it: removing them restores the dialogue-only file byte for byte, which is how delivery checks verify both. In ASS they use their own smaller, tinted `Sign` style. A sign takes the track cue's own position tag (`\an`, or `\pos` in an ASS track) when there is one, otherwise the top of the frame, and moves to the nearest free space clear of displayed dialogue, burned-in caption reservations, other signs and the card's own text in the picture. For that, three frames are read per card and stored with the translated record, so offline renders need no media. Where picture text leaves no room, the sign goes where it covers least and is marked `over_picture_text`. If there is none, or text cannot be measured, it is left out of the ASS and reported. A card the track draws in several layers, or carries on in the next cue, is one sign. Long cards are split into evenly filled pages of at most three lines (60 characters in ASS, `--max-chars` in SRT), at sentence ends where possible, sharing the card's own time in proportion to their text; a card shown briefly in the source can therefore read faster than dialogue (`cps` per page). In SRT, which has no placement, every sign page is its own cue in square brackets: `[Text]`. `--signs ass` keeps signs out of the SRT, and `--signs off` neither translates nor renders them. `subtitles.metadata.json` lists delivered pages per format and withheld cards with the reason under `sign_cues`, apart from the dialogue counts and lineage. Offline re-rendering, in the CLI and Studio, keeps the job's signs. Bright and dark printed text is recognised in the picture; large brush lettering and writing on props can be missed, so a sign may cover it.

Series glossaries are application-managed. A media path with Plex-style naming (`Series - S01E06 …`) or a `Season N` folder identifies the series. Without an explicit `--glossary`, a `configs/glossaries` file that declares the matching `series` and `source_language` is selected and keeps operator authority. After each completed review, terms the review admitted (cross-referenced, `supported` names, titles and in-world terms) and actually delivered are accumulated in `outputs/series-glossaries` (override with `NEMOVOX_SERIES_GLOSSARY_DIR`), replacing that episode's earlier contribution on rerun. Terms the within-episode consistency pass harmonized are accumulated the same way. Stored senses have episode-local speaker labels (`S06`) replaced with "a speaker". Each stored term records how often its source recurs in the episode (lines and time spread). Names and titles are offered to later episodes; a common or scenario term is offered only when it recurs, either delivered in at least two episodes or with its source on at least 2 lines spanning at least 120 s of one episode, so scene-local nouns stay stored but are not offered until another episode uses them (`#137 G7`). Later episodes receive the majority rendering among offered renderings from other episodes as advisory discourse terms with status `advisory_prior_series_rendering`: prior interpretations, not source evidence, never passed to specialist MT and never a veto override. Each job freezes the advisory set it used in `series-glossary.snapshot.json`, binds its digest into review identity and records selection and accumulation under `series_glossary` in `subtitles.metadata.json`. Media without a recognisable series, or no stored terms, leaves requests and checkpoints unchanged.

## Outputs and provenance

After review, a within-episode term consistency pass harmonizes a recurring source term that the track renders differently in the same sense, only toward a rendering the episode already uses and only by a local edit; it also writes source-stated digit fractions in words when the episode already does. Related terms that share a proper name (a place and a sword named after it, a full title and its short form) are checked too: when the track spells a Han name as pinyin in one line and translates it in another, a second request shows every line with that name and the dialogue around it and asks whether the lines hold related terms, and only edits to the spelling the episode already uses are admitted. A name that a line already spells correctly as pinyin is kept; only its title or form of address may be translated, when at least two other lines already write it that way. A place, thing or rank that most lines translate takes that translation in the lines that spell it; names of people, families and clans keep their spelling. The pass costs one Qwen4 request per episode, two when such names are found and three when most lines translate one, and is reported under `term_consistency`; see [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md).

Caption reads not answered from a source track are admitted under `caption-read-admission/v1`: once the run's own caption reads have found no dialogue captions (at least 3 caption reads, at least 12 distinct frames the visual model reported free of captions, no frame of any visual read showing a dialogue caption) and presentation sampling found caption candidates in at most 10% of its samples, further caption-focus reads are not acquired. They are recorded as `caption_read_suppressed` with the admission facts, use no evidence-budget slot and are counted in review telemetry (`caption_reads_suppressed`). Other visual reads are unaffected, and a dialogue caption seen later lifts the suppression.
When speech activity was observed (source recovery, or source quality `on`), a native event with no detected speech inside it that lies mostly in detected music (not singing; lyrics are out of scope) is listed under `unsupported_event_nominations` in `source-quality.json` (`unsupported-native-event/v1`). The detector misses short speech under music, so such an event stays delivered and unresolved unless two further corroborations hold: its speaker label occurs nowhere else in the recording, and it lies before the first or after the last detected speech. Only then is it withheld from the selected source by a `withheld` decision in the source interpretation; the native observation stays in the ledger and the raw source transcript.
Native recording contract, raw generation and source transcript remain separate from interpreted source and English. Full jobs may retain source-quality.json, canonical-source.contract.json, refined.contract.json, translation.checkpoint.json, translation-review.checkpoint.json, translated.contract.json, presentation.observations.json, requested SRT/ASS and subtitles.metadata.json. Artifact existence is not job success.

Primary MT and selected English are distinct from source text. Native/effective source geometry, connected allocation and display intervals retain separate lineage. Auto ASS measures actual blocks through libass, seats every line on one fixed baseline per line count (moving it only for a caption reservation, a raised lane or a tight region), and uses bounded picture/caption candidates from uniform samples plus frames at subtitle occurrence midpoints (a candidate reserves space only where a sample near the cue observes it, when the same band recurs across the uniform samples, or for the whole span in which the same box recurs in three or more nearby occurrence windows, so an isolated title, credit or lyric no longer displaces unrelated dialogue); unknown geometry/captions, overflow and timing uncertainty are diagnosed. SRT is independently scheduled. Explicit operator viewing overlay is separate display authority, cannot rewrite evidence-bound interpreted source. Current render manifest governs requested emitted basenames; old files cannot silently substitute for missing current formats.

Studio retains internal artifacts and optional exports with separate copy receipts. Preserve raw private evidence and never commit natural dialogue, reasoning, private media, weights or secrets.

## Development and quality

Follow [AGENTS.md](AGENTS.md) and [application architecture](docs/ARCHITECTURE.md). Run `PYTHONPATH=src:. python -m pytest -m "not gpu" -ra` in actual project interpreter, separate Studio tests in Studio interpreter, compilation/diff checks and locked frontend tests/build when affected. Bind actual code/import/model identities; live worker qualification is separate.

The accepted #67 NInfer deployment and #70 Studio/delivery update are documented in [#67 final acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) and [#70 final acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677); earlier #62 results remain historical. #68 cache research and #69 budget research closed with tested treatments nonpromoted and specific hypotheses deferred; no automatic cache/budget changes. Semantic review remains fallible even with valid transport/selection. [Functional requirements and proportionate admission](AGENTS.md#development-contract-functional-requirements-and-proportionate-admission) governs future constraint design: protect meaningful invariants, avoid unnecessary model bookkeeping and narrow rejection of independently valid output. This is prospective development policy, not a claim that existing runtime validators changed. No quality or current-process guarantee about an uninspected host.

## Documentation map

- [Application architecture and all control surfaces](docs/ARCHITECTURE.md)
- [Model resources](docs/model-resources/CONFIGURATION.md), [lifecycle](docs/model-resources/LIFECYCLE.md), [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md)
- [Native dialogue](docs/source-reconstruction/NATIVE_DIALOGUE.md), [source recovery](docs/source-reconstruction/SOURCE_RECOVERY.md)
- [Studio](web/README.md), [Studio architecture](docs/gui/ARCHITECTURE.md), [workflow](docs/gui/SUBTITLE_WORKFLOW.md), [outputs](docs/gui/STUDIO_OUTPUTS.md)
- [Development contract](AGENTS.md)

Historical issue handoffs and qualification/evaluation/continuation records preserve the evidence and authority of their original campaigns. Their earlier model choices, source heads, commands and test counts are not current operating instructions or authorization to execute. Use current architecture and exact source for new plans.

Studio retained jobs now support read-only native comparison inspection (current compatible checkpoint), explicit missing/incompatible states, and separate inference-free offline delivery jobs. Use the existing CLI --re-render route for offline generation; --target-cps exposes the existing scheduler target without changing its default. See docs/gui/STUDIO_OUTPUTS.md for preservation and retention boundaries.

[Issue #73](https://github.com/fvanevski/nemovox/issues/73#issuecomment-7573226888) deployed default-off narrative situation descriptions, global/progressive construction, optional retrospective reconciliation, staged selection and continuity smoothing; [Issue #76](https://github.com/fvanevski/nemovox/issues/76#issuecomment-7593056821) completed canonical resource consolidation and retired legacy generic routes; [Issue #78](https://github.com/fvanevski/nemovox/issues/78#issuecomment-7599785244) deployed the practical source-grounded opt-in (`{"version":1,"staged_selection":true,"comparison_context":"practical"}`). See [architecture](docs/ARCHITECTURE.md#63-narrative-situation-model-research-direction-not-production) and [semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md#78-practical-source-grounded-comparison-opt-in-candidate). Historical quality/cost failures remain failures, and private reference QC is evaluation-only with no live historical Qwen3.8 entrypoints.

### Automatic guarded subtitle dwell

`generate-subtitles` (including offline rerender) evaluates schedule-aware
dwell automatically (deployed in #86). Both SRT and ASS must be requested.
Advanced overrides `--no-schedule-aware-dwell` (off) and
`--schedule-aware-dwell` (request when admissible) never bypass the guards.
Studio and its API use the same policy: omitted/null is automatic, false is
off, true is request when admissible. The compositor may redistribute
centiseconds within an isolated coarse-text partition only when both ordinary
physical schedules agree and peak reading pressure improves by at least 1 CPS
without creating a new warning crossing. It preserves selected words, original
owner/source timing, first onset, final horizon, lanes and region policy. Initial
estimated allocation bounds remain provenance, not revised acoustic timing.
Joint, overlapping, ambiguous, infeasible, capped or unmeasured automatic
placement cases keep the ordinary schedule. No extra model calls are made.
The schedule_aware_dwell metadata records examined owners, work bounds and decisions; adaptive_admission summarizes actual applications and bypasses.

Afterwards, each format independently gives a cue still above 22 CPS
(target + 4) a bounded lead-in. The cue starts up to 0.3 s earlier, and only
as much as it needs, into display time that no other cue in that format
occupies. It never crosses a known scene boundary. Positioned ASS keeps its
solved caption region and position. Source and raw timing are unchanged; each
moved cue carries `display_lead_in:<s>` and `stats.lead_in_cues` counts them.
A lead-in needs the measured onset window from automatic presentation
acquisition. For each sampled occurrence that one seek also decodes the 0.35 s
before the onset and reads ffmpeg's scene-change score. The cue never starts
before a shot change observed up to one frame after its onset, nor before the
window. A cue with no covering window, including every cue under an explicit
ASS layout or without media, gets no lead-in.

Lines are also held for reading, at lane assignment before dwell and lead-in.
A serial reader at 22 CPS (target + 4) reads
lines in the order they appear. Every line keeps its dialogue onset, but stays
displayed until that reader would have finished it, at most 6.5 s from its own
onset. The next line takes the free lane: automatic ASS places it just above
the held line, which keeps its position, and lines in a chain alternate between
two fixed slots. At most two lines share the screen; a third arrival ends the
held one. Holds chain until a pause absorbs them and may continue through a
scene change, since reading time outranks shot alignment. SRT carries the same
overlapping timing; the player stacks it. Explicit ASS layouts make no holds.
Held lines carry `display_reading_hold:<s>`, and `stats.reading_hold_cues`
counts them. A new line never takes a raised lane for a display overlap of 0.25 s or less: the earlier line's discretionary tail (padding or hold) is trimmed to the new onset instead, never its speech, and labelled `lane_stability_trim:<s>` (counted in `stats.lane_stability_trims`); a trimmed held line may read slightly above the reader rate. In automatic ASS, a hold that would raise the next line ends at that line's onset instead when the held line still reads at 25 CPS or less and its speech has ended, labelled `display_reading_hold_capped:<s>` (counted in `stats.reading_hold_caps`); a line that needs the hold to stay readable keeps it. Holds and lead-in are delivery relief: text selection (#97
contrast and primary display budgets) measures relief-free geometry, so relief
never hides the need it measures and one owner's trial cannot move a
neighbour. A recurring caption band needs at least three uniform samples.

### Automatic protected English SRT line constituents

The English SRT formatter automatically avoids selected title/name,
auxiliary/negation and numeric/unit line breaks when a guarded alternative
exists. Advanced overrides `--no-constituent-srt-lines` and
`--constituent-srt-lines` (API false/true; omitted/null automatic) remain
available for deliberate comparison or troubleshooting. The renderer changes only an already feasible
two-line SRT cue when a feasible alternative exists, preserving words,
cue times, line count, ownership and ASS delivery. If no eligible
alternative exists, retain ordinary wrapping. This option is independent
of schedule-aware dwell and supports offline re-rendering without model
acquisition. New rerenders default to the current automatic policy rather
than copying historical mechanism switches. The retained English is unchanged. This is a constrained line-break
preference, not a player-specific pixel measurement or general parser.

### Optional caption-gap diagnostics and primary display budgets (#80 / #86)

Both use the existing CLI `--semantic-config` JSON or Studio advanced
semantic-processing controls. Caption advisory is automatic (omitted/null,
deployed in #86), while pressure conditioning remains explicit default-off.

- Caption advisory reports at most 16 qualifying uncovered
  caption frame seeks from already acquired, row-bound visual observations.
  It does not request additional vision/acoustic inference, scan the recording,
  claim missing speech, or change source, timing, ownership or English. Speech
  is explicitly unverified; a caption may persist after speech. Inspect the
  report's `advisory_gap_candidates` or the first page of Studio's review
  inspector. Empty results mean no eligible point in existing observations,
  not complete speech coverage. Compatible review checkpoints can be reused
  when toggling this report-only option. Native positive coverage frequency
  is unknown; deterministic fixture qualification is distinct from actual
  acquisition. Automatic mode abstains without observed visual receipts;
  false opts out; true requests evaluation on an admissible native review
  route. No additional request or checkpoint identity change. Empty findings
  do not occupy the ordinary inspector; the report records admission status.
- `"primary_pressure_conditioning": true` requires active bilingual native
  specialist review with `"staged_selection": true`,
  `"comparison_context": "practical"`, source interpretation and continuity
  smoothing off, schedule-aware dwell enabled, and both SRT and ASS.
  A bounded temporary primary render supplies an optional character budget
  for at most eight isolated single-event owners in at most 2,000 rows when
  both formats have the same physical interval and residual pressure is
  material. Connected or otherwise ineligible owners bypass. This conditions
  the existing proposal; it is not a new rewrite stage or hard semantic cap.
  Preserve material meaning and existing selection/veto/receipt authority.
  Actual delivery may improve, stay unchanged, or occasionally worsen:
  the frozen test had two clear meaning-preserving gains, one qualified
  physical gain, two eligible no-change cases and one protected-case
  increase from 28.89 to 30.56 CPS, with no established material meaning
  loss in that adverse case. The original protected-case gate failed.
  This reversible opt-in offers situational utility, not guaranteed reading
  speed or general semantic superiority. Disable it to return to ordinary
  review. No default activation, new automatic acquisition, or material
  semantic risk waiver is implied.


### Adaptive semantic assistance (#93 / #97, deployed) & corrective realization (#114 candidate)

Ordinary native bilingual review uses application-managed semantic
opportunities without an advanced JSON file. Use
`--adaptive-semantics off` for the ordinary baseline, or select **Ordinary
baseline** in Studio. Explicit advanced semantic controls take precedence.
See [canonical semantic controls](docs/model-resources/SEMANTIC_CONTROLS.md)
for the measured pressure, source-context, bounded interpretation, literal
carryover, and corrective realization rules, protected authority and remaining
limitations. Deployed Issue #97 adds automatic measured allocation relief
within balanced/expressive nonliteral English review, with both formats and
schedule-aware dwell admitted; final reconciliation preserves independent
semantic repairs and withdraws unprotected physical-only preferences, while
offline changed-context rendering keeps selected English without renewing
physical qualification. See [the integration ledger](docs/ISSUE_97_INTEGRATION.md).
Accepted Issue #114 (PR #115) extends the same automatic route with
receipt-bound visible literal context carryover (`native-visible-literal-context/v3`)
and automatic bounded corrective realization (`bounded-corrective-realization/v8`,
up to 32 nominated owners, with `corrective_realization_limit` as a
resource/diagnostic override rather than an activation switch). Issue #116 adds only bounded review-validation
hygiene: a separate diagnostic-reason bound and a guard against newly generated
non-diegetic uncertainty tags. Since #137 G4, a changed proposal containing one is
withdrawn for that row alone (the row keeps primary MT and the batch's other
proposals stay admissible); a corrective repair containing one is rejected. It does not enable independent acoustic review
or change the existing visual/acoustic nomination instructions. See [the #116
qualification record](docs/ISSUE_116_QUALIFICATION.md).

### Execution attribution

Ordinary CLI and Studio output records compact execution provenance alongside existing semantic receipts. See [job-bound execution provenance](docs/gui/EXECUTION_PROVENANCE.md) for attribution scope, continuation, privacy and historical limitations.
