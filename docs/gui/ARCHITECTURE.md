# Nemovox Studio architecture

## Git authority

For development and review, use the live repository source and exact Git branch/commit identities as authority. Historical GUI staging branches and integration handoffs do not establish the current source head.

## Processing boundary

React/Vite Studio → FastAPI local HTTP → one-job subprocess worker → existing Nemovox Python CLI:
process-media (MOSS native recording dialogue events and geometry assessment) → generate-subtitles
(configured selective source recovery when applicable → Hy-MT3 primary translation with bounded PLaMo recovery → balanced contextual English review through owned NInfer Qwen4 native Messages → SRT/ASS). Original native speech observations remain intact; interpreted source has separate authority. Generic translation and source refinement request selectors are retired (#76). Specialist English translation and source-preserving transcription remain; historical jobs are read-only and retained translations can be rerendered without inference. Rendering does not invoke another text model. Ordinary auto source-quality can perform bounded configured recovery with original media and complete roles; otherwise geometry-only. See [application architecture](../ARCHITECTURE.md).

There must be only ONE owner of ASR, diarization, translation, text refinement and subtitle rendering: the existing Python source modules. The web layer only validates and configures requests, submits CLI jobs, retrieves output contracts, and visualizes results.

Use a separate HTTP Studio environment and NEMOVOX_CLI_PYTHON to invoke the model-compatible interpreter. Do not import model worker runtimes into the web process. The CLI worker automatically starts/releases only exactly identified Nemovox-owned model units; never restart unrelated external services. See [lifecycle contract](../model-resources/LIFECYCLE.md).

## HTTP endpoints

| Method/route | Purpose |
|---|---|
| GET /api/health | Backend and local tool availability |
| GET /api/media | Browse allowed server-local media roots |
| POST /api/media/upload | Browser upload into local Studio uploads |
| POST /api/media/inspect | Inspect allowed local/uploaded file with FFprobe; return real audio-only tracks |
| GET /api/translation-backends | Read-only Specialist checkpoint/worker configuration availability; no live GPU probe |
| GET /api/resource-status | Read-only ASR/text model readiness and managed-unit startability; never starts a model |
| GET /api/glossaries | Optional glossary names, terms, characters and context notes |
| POST /api/jobs | Create validated queued task |
| GET /api/jobs | Recent job history |
| GET /api/job-history | Paginated historical jobs |
| GET /api/export-directories | Browse authorized export roots |
| GET /api/jobs/{id} | Job stage and state |
| POST /api/jobs/{id}/cancel | Cancel process group |
| GET /api/jobs/{id}/logs | Bounded log tail |
| GET /api/jobs/{id}/log/chunk | Bounded paginated log content |
| GET /api/jobs/{id}/log/download | Complete retained log download |
| GET /api/jobs/{id}/exports | Export result receipts |
| GET /api/jobs/{id}/preview | SRT cues or transcript utterances |
| GET /api/jobs/{id}/artifacts | Download links for output files |
| GET /api/jobs/{id}/artifact/{path} | Allowed output file download |
| GET /api/jobs/{id}/media | Source video/audio stream for preview |
| GET /api/jobs/{id}/review | Bounded receipt-bound pages of complete native comparison allocations |
| POST /api/jobs/{id}/rerender | Queue inference-free offline rerender from completed selected English |
| GET /api/jobs/{id}/retention | Read-only inventory of terminal generated SRT/ASS outputs |
| GET /api/jobs/{id}/provenance | Read-only privacy-screened producing-source and artifact provenance (#99) |

Task models are Pydantic in `src/nvidia_transcribe/studio_api.py` and mirrored as TypeScript interfaces in `web/src/api.ts`. Keep both in sync. Model-resource resolution runs in the child CLI using `model_resources.py` and its inherited `NEMOVOX_MODEL_RESOURCES` environment; Studio must not silently promote host environment values into higher-precedence CLI overrides. See [model-resource configuration](../model-resources/CONFIGURATION.md).

Background work uses ThreadPoolExecutor(max_workers=1), file-backed atomic job.json, subprocess CLI calls and bounded status/reporting. This is a pragmatic single-user local queue, not a durable distributed job service. Run one Uvicorn worker only. Browser uploads and remote media are stored under ignored outputs/studio.

Media browsing is limited to explicit roots, without arbitrary host-path execution. Studio admits only localhost and 127.0.0.1 Host values. All unsafe HTTP methods require X-Nemovox-Request: 1 before body parsing; if Origin is present it must match the request origin or an explicitly trusted local Vite development origin (port 5173). CORS preflights are limited to the two local development origins. Native loopback clients must also supply the header. This is browser CSRF/DNS-rebinding protection, not authentication; do not expose Studio to untrusted networks or untrusted local processes. URL checks reject private or local hosts at initial resolution, but downloader re-resolution and redirects remain a separate unresolved destination-admission limitation. Declared upload envelopes exceeding 4 GiB plus 1 MiB are rejected before multipart parsing, and actual copied files remain capped at 4 GiB. Uploads must declare Content-Length; received body bytes must match the bounded envelope. Unknown-length/chunked clients are not admitted. Concurrent trusted local uploads and aggregate retained storage are not bounded by this check; no automatic deletion is performed.

## UX

- Media & task: browse host paths, upload from browser, remote URL, source language, task.
- Configure: choose actual spoken language for new media and an actual audio-only track for local media; imported contracts may supply their own language. The MOSS worker handles a recording-level request, without chunk/alignment/embedding controls. Specialist MT and optional owned NInfer Qwen4 English review are separate stages. Advanced semantic JSON exposes versioned optional controls, not all CLI or host settings. Glossaries are optional, automatic ASS placement defaults on, and model resources remain host-configured.
- Process & preview: progress/history, output file access, synchronized dialogue search/click-to-seek, browser JASSUB where available, HTML overlay fallback.

Design aims for a contemporary media workstation, not a generic enterprise dashboard: clear typography, progressive disclosure, dark subdued palette, responsive controls, easily accessible task state.

## Deferred / outside current scope

- Audio waveform/spectrogram and per-cue editing.
- Broader library indexing of historic outputs.
- Remote sharing or authenticated multiuser deployment.
- Elaborate background/cluster scheduler.
- Public-service URL hardening.
- Re-encoding entire episodes for browser preview.

Keep GUI/API code focused on local media workflows: the *shared CLI-owned* job lifecycle manager acquires and releases verified Nemovox-owned services and serializes model stages. UI only displays resource status, never mutates systemd services directly.

## Retained review and offline delivery

GET /api/jobs/{id}/review exposes bounded receipt-bound pages of complete current native comparison allocations and explicit unavailable/incompatible states, not raw checkpoints or model diagnostics. The shared canonical replay lives in review_projection.py. POST /api/jobs/{id}/rerender snapshots completed selected English and retained observations into a new owned queue job, invokes the same CLI --re-render path without model resolution or acquisition, and never overwrites the parent. GET /api/jobs/{id}/retention inventories terminal generated SRT/ASS only; no deletion route or automatic policy. Artifact downloads are restricted to listed job outputs. Upload envelopes are serialized per Studio process and admitted against NEMOVOX_STUDIO_UPLOAD_BUDGET (default 32 GiB) and available filesystem capacity; job output aggregate storage remains unbounded. Downloader revalidates initial destination at execution and ignores local yt-dlp config; DNS re-resolution and redirects still require trusted local use, not public-network exposure.

The new review page is limited to 32 MiB contract / 128 MiB checkpoint input and at most 1 MiB response; later pages require the initial receipt. Incompatible historical records remain available through ordinary retained subtitle preview, not guessed comparator decisions. A separate offline options model rejects arbitrary semantic/model controls; missing or oversized review evidence does not itself authorize or prevent rendering a separately validated selected contract. The queue verifies the emitted receipt and actual format hashes before completion. Existing local-trusted filesystem assumption remains; this is not a sandbox against arbitrary concurrent host processes.
