# NemoVox Studio

Browser workflow: choose original media or an existing recording contract, select actual spoken language for new media and an audio track, select transcription/translation/subtitles, and choose output/export settings. MOSS recognizes recording-level timed dialogue and anonymous speakers. Ordinary operation does not configure chunk windows, forced alignment or speaker embedding reconciliation.

The backend is the repository's FastAPI Studio service (nvidia_transcribe.studio_api), using the same host resource registry as CLI. Configure actual media/export roots and isolated model workers; see [repository README](../README.md), [application architecture](../docs/ARCHITECTURE.md) and [model resources](../docs/model-resources/CONFIGURATION.md). From web/, install the locked dependencies with npm ci, run npm test and npm run build. Use npm run dev for local frontend development; do not expose private media to untrusted networks. Existing job history is retained. When the explicit source-recovery resource bindings and original media are available, the ordinary subtitle job may acquire bounded acoustic evidence before translation; otherwise the auto path uses native geometry. See [source recovery](../docs/source-reconstruction/SOURCE_RECOVERY.md).

The ordinary translation choice is Hy-MT3 with conditional PLaMo recovery and owned Qwen4 native Messages review (Basalt by default, with NInfer for picture cards and the visual addressee check). Other specialist directions are rejected; English-to-English bypasses translation and review. Availability discovery does not acquire a model. Glossary, preview, export and ASS controls remain available.

Studio's managed native reviewer receives recording-wide context and may acquire targeted visual/acoustic observations from the admitted job media. Selected specialist visual inspection uses the review binding. Studio jobs read the same `reasoning` section as the CLI (effort, limits and model per use), so there is no separate Studio control; a configured model whose files are missing is refused when the job is submitted. Contract-only imports remain text-based unless original media is explicitly admitted by the workflow. See the model-resource configuration documentation.

The shared native workflow records explicit evidence-need decisions and contextual, source-cited advisory entity/terminology interpretations. Caption-only queries can reuse exact observations, and managed review shares the renderer's bounded picture inspection. Source-language captions may support competing wording without changing the original dialogue record.

Automatic ASS layout is the default. Standard and raised layouts are manual overrides. No extra condensation inference is offered. Studio exposes presentation diagnostics, an optional observations export, and emitted ASS intervals when JASSUB is active; the SRT fallback has its own timing. Unknown captions and missing native measurement are explicitly distinguished from measured placement.

Advanced semantic configuration accepts the same versioned JSON object as CLI. Empty/default configuration introduces no additional semantic stage. See [semantic controls](../docs/model-resources/SEMANTIC_CONTROLS.md).

## Local launch

From repository root, after provisioning the existing Studio interpreter and building web/dist, set the private host registry/lifecycle paths, actual CLI interpreter and source import binding. For example:

```sh
export NEMOVOX_CLI_PYTHON="$PWD/.venv/bin/python"
export NEMOVOX_MODEL_RESOURCES="$PWD/configs/model-resources.local.json"
export NEMOVOX_LIFECYCLE_CONFIG="$PWD/configs/model-lifecycle.local.json"
PYTHONPATH="$PWD/src" .venv-studio/bin/python -m uvicorn nvidia_transcribe.studio_api:app --host 127.0.0.1 --port 8765
```

Use an existing deployed service rather than a competing server. One Uvicorn worker, local only. Use 127.0.0.1 or localhost in the browser URL. Native API clients must send X-Nemovox-Request: 1 on POSTs; browser requests use the shared API client. Uploads require Content-Length, with a 4 GiB file cap and at most 1 MiB additional multipart envelope. Foreign origins and arbitrary Host headers are rejected. This is not authentication and does not authorize LAN/public exposure. Studio rejects retired generic translation and source refinement request selectors (#76). Retained jobs and admitted offline rerender remain available. Host controls and all CLI flags are not per-job UI options. See [Studio architecture](../docs/gui/ARCHITECTURE.md), [outputs](../docs/gui/STUDIO_OUTPUTS.md) and [#70 deployed Studio acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677).

### Inspect retained review and render another copy

Open a completed job and select **Inspect review and offline delivery**. Current compatible native checkpoints provide receipt-bound pages of complete comparison allocations. Missing or incompatible evidence is explicit. Choose presentation settings and queue an offline rerender to create a separate job without model inference or modifying the parent. Generated subtitle inventory is read-only; automatic deletion is disabled.

The deployed #78 practical context opt-in is available through the existing semantic-processing JSON input: `{"version":1,"staged_selection":true,"comparison_context":"practical"}`. The API validates active specialist native review and dependencies; ordinary defaults are unchanged. See [semantic controls](../docs/model-resources/SEMANTIC_CONTROLS.md#78-practical-source-grounded-comparison-opt-in-candidate).

### Automatic guarded subtitle dwell

`generate-subtitles` (including offline rerender) evaluates schedule-aware
dwell automatically (#86). Both SRT and ASS must be requested. Advanced
overrides `--no-schedule-aware-dwell` (off) and `--schedule-aware-dwell`
(request when admissible) never bypass the guards.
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

On-screen signs translated from a source-language subtitle track are delivered
automatically: placed in the ASS, and as `[Text]` cues in the SRT. A rerender
job copies its parent's translated signs, bound by digest like the retained
English and picture observations.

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


Adaptive semantic assistance defaults to application-managed opportunities
for ordinary native bilingual review. **Ordinary baseline** disables these
additional automatic decisions without disabling existing review/evidence or
presentation controls. Explicit advanced semantic settings retain their
validated dependencies. Offline rerender uses the retained selected contract.

Issue #97 extends this automatic route with bounded measured reading-pressure
relief for eligible dual-format English allocations. Review inspection displays
explicit materiality, typed adequacy, comparison authority and final selected
text. Same-context measured exports verify the retained geometry receipt;
changed-context offline rerender preserves selected English but is not a
new physical qualification. See [the integration ledger](../docs/ISSUE_97_INTEGRATION.md).

Terminal jobs expose a read-only, privacy-screened execution attribution projection at `GET /api/jobs/{job_id}/provenance`. See [job-bound execution provenance](../docs/gui/EXECUTION_PROVENANCE.md).

Automatic corrective realization & literal carryover (#114; #116 hygiene): ordinary native bilingual English review uses the shared application-managed route with receipt-bound visible literal context (`native-visible-literal-context/v3`) and invokes `bounded-corrective-realization/v8` only at worthwhile observed opportunities, with a bounded allowance of 32 complete owners per job. No operator activation is required. The advanced `corrective_realization_limit` setting is a resource/diagnostic cap (0 disables that intervention for comparison), not a normal feature switch. No additional source acquisition is enabled. Review inspection exposes `assessment_pair`, `meaning_dispositions`, and `corrective_realization` receipts alongside ordinary findings. See [semantic controls](../docs/model-resources/SEMANTIC_CONTROLS.md) for applicability, budgets, provenance and qualification limitations.
