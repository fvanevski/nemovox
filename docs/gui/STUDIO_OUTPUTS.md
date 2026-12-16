# Studio output destinations, exports, progress, logs and history

This is a **local, single-user** Studio. The directory selected in the browser
is a **host filesystem directory**, not a browser download destination. The
server validates the destination independently of the frontend.

## Host configuration and default

Set NEMOVOX_EXPORT_ROOTS to an os.pathsep-separated list of trusted host output
directories before starting Studio (e.g. a Videos or Downloads subdirectory).
For Linux, the separator is a colon. Do not include the entire filesystem, a
secret directory, a mounted private service tree or an untrusted shared location.

If unset, Studio uses /workspace/nvidia-transcribe/outputs/exports when
started from the normal checkout. The exact default is the repository
outputs/exports directory. It may be created on the first export; browsing it
does not write to it.

The Source tab provides a folder field and an authorized directory picker.
Subfolders within an export root can be entered and are created when needed.
A symlink escaping an approved root is rejected.

## Full internal archive versus selected deliverables

Every job always retains its output under
NEMOVOX_STUDIO_JOBS/<job-id>/{asr,output,remote}, plus job.json, execution.log
and exports.json where applicable. Only selected final types are copied to
the chosen host output folder. Each job gets a collision-safe child directory:
<output-folder>/nemovox-<full-job-id>/. The export report records source,
destination, status, SHA-256 digest and individual error if any. Retrying an
identical copy is idempotent; a different preexisting file is never replaced.

Users can select source transcript, final English dialogue, SRT, ASS and
individual provenance/metadata JSON or text files appropriate to the task.
Internal work products continue to be generated even when not selected for
export. The translation task preserves its current legacy internal SRT
generation contract, but SRT export is optional.

With a URL input, "Also save downloaded original media" copies the downloaded
source into the chosen job output folder once the download completes, even if
subsequent ASR or translation fails. The internal original is always retained.
It is not automatically exported when the checkbox is off.

An export failure is reported separately from ASR, specialist translation, review
and rendering; success is never silently claimed for files that were not
written. Failed exports leave all internally generated files accessible.

## Stages and logs

For translation/subtitle jobs Studio delegates to one generate-subtitles CLI subprocess; fresh media can first require native recognition. Transcription-only jobs use the recognition/import route. Model execution remains CLI-owned. It consumes
versioned NEMOVOX_EVENT JSON progress records emitted at the actual translation,
English review and rendering boundaries, and stores a
stage history in job.json. Skipped same-language, disabled-review and offline
rerender paths are not recorded as successful inference.

The processing log is retained after all terminal job states. Studio shows
the live tail, supports copying visible content and bounded pagination for
copying the full log, and exposes the complete downloadable log. Job history
is paginated beyond the legacy recent-50 response; older job artifacts and
logs remain available while their job-specific directories are retained.

## Operational behavior

An omitted export plan retains internal artifacts only. Direct CLI commands
keep their output-directory and inference behavior. See the current
[Studio workflow](SUBTITLE_WORKFLOW.md) and [lifecycle guide](../model-resources/LIFECYCLE.md).

The optional presentation observations export preserves source-bound picture/caption-region evidence. The ASS preview timeline uses emitted ASS display intervals when native browser rendering is active; SRT fallback uses its own emitted intervals. Placement diagnostics distinguish logical lanes from measured screen positions and explicitly report overflow or unavailable measurement.

For rerendered jobs, preview, artifact listing and export resolve the current render manifest's declared subtitle basenames within the job directory. Older files are left intact but are not substituted for absent or missing current formats. Pre-manifest jobs retain unambiguous single-file fallback without claiming current-format ASS lineage.

### Offline delivery and retention

A completed job can be rerendered into a separate job with explicit render settings and an exact selected-contract digest. The parent is unchanged; original model stages are not repeated. The render metadata records input/output contract digests, observations and emitted file digests. Studio defaults to internal output only. The API supports explicit admitted subtitle export destinations. The retention view lists generated SRT/ASS sizes for terminal jobs only; it does not delete anything or authorize cleanup. Raw review checkpoints are not public artifacts.

Offline rendering admission reconciles the selected contract with existing physical subtitle bytes through the canonical shared delivery validator; successful child jobs verify the new receipt and physical lineage before terminal completion. Compatible retained native comparator evidence is also validated when present. The panel supports explicit SRT/ASS selection and optional admitted export destinations; absence of an export choice means internal output only. No historical output or external file is overwritten.

For occurrences without a final comparator reference, Studio shows the retained proposal and veto reason when explicitly present, labeled as not comparator-validated; missing values remain unavailable. Offline delivery verification re-reads the actual retained presentation observation file (including its absence), checks its digest against the snapshot binding and validates recording identity before accepting the child as a new parent.

### Exact review alternatives

For an ordinary native review owner with a successfully admitted,
materially distinct initial and supplementary allocation, Studio's retained
review page includes the complete compared set, its producing request
origins, per-alternative assessments and the comparator's choice. The
selected English shown separately reflects the final delivery guards.
Literal English anchor membership is validated; the recorded linguistic
assessment is not independent truth. Caption citations are candidate-bound,
not retroactive source corrections. Existing binary/no-need owners retain
their ordinary review presentation. Failed or incomplete supplementary
responses do not become candidates; their explicit deferred status and
primary fallback remain. Explicit advanced preferred-selection retains
its own selection policy.

### Execution attribution

Ordinary jobs record producer and artifact attribution without changing selected-English or native semantic receipt authority. The terminal-job provenance endpoint resolves actual recorded source/child/render/export bindings and reports unavailable historical evidence. See [job-bound execution provenance](EXECUTION_PROVENANCE.md).
