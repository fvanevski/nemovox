# Issue #116 — Phase C Live Situational Net-Benefit Qualification Contract

## Purpose
Qualify the Phase B production integration (`src/nvidia_transcribe/review_evidence.py`, `subtitle_pipeline.py`, `translation_review.py`, `corrective_realization.py`, `review_execution.py`) on real retained recordings using matched **Control** (`challenger_resource=None`) vs **Candidate** (`challenger_resource=source_challenger` CPU Whisper) arms under ordinary `adaptive_semantics=True` (`bounded-corrective-realization/v7`).

## What Is Measured
1. **Track 1 (`ordinary_video`):** Real video windows with existing presentation observations — verifies ordinary video routing, zero unexpected regression, and whether acoustic nominations occur alongside visual caption options.
2. **Track 2 (`audio_only_caption_absent`):** Real retained windows containing spoken homophone-error and protected adequate cues evaluated in the target situational niche (`no_video` / captions absent) — verifies:
   - Live automatic nomination (`evidence_request.kind == "acoustic"`) without oracle selection;
   - Real CPU `whisper_challenger` + MOSS crop acquisition through `ReviewEvidenceProvider._acoustic`;
   - Incumbent-blind Stage 1 authority partitioning + deterministic H2 abstention gate + Stage 2/3 evidence-conditioned adjudication;
   - Exact `replay_comparisons`, `validate_deferred_review`, and zero-call resume integrity;
   - Actual wall-time and GPU-swap overhead per acoustic crop.

## Hard Resource & Safety Caps
- `<= 4` matched windows (`<= 48` target utterances per arm), `<= 120` Qwen4 text calls, `<= 6` acoustic crops, `<= 1800s` total wall time.
- Single-attempt fail-closed execution (`execution-intent.json` prevents blind replay).
- Zero edits to `/workspace/nvidia-transcribe` working tree, `configs/`, Studio jobs, or `nemovox-studio.service`.
- Public GitHub evidence under `.handoff/issue-116/evidence/phase-c/` contains strictly aggregates, counts, statuses, timings, and digests (zero private dialogue, translations, reasoning, media paths/titles, or job IDs). Full private `central-readable` packet (`<= 140,000` bytes/part, mode `0600`) returned to Central for independent net-benefit grading.

## Promotion Decision Rule (Net Benefit On-Balance)
Promote Phase B to `main` if and only if:
1. All deterministic CI checks (`Deterministic verification`: full non-GPU backend + Studio + frontend) pass on the candidate PR head.
2. Engineering integrity passes cleanly: `0` replay/validation/resume failures, `0` non-diegetic tag leaks, `0` `MAX_REASON_TEXT` overflows, full host/VRAM preservation.
3. Central's independent grading of the private Phase C packet shows **positive net material benefit on-balance** against any introduced regressions and acceptable live wall-time overhead per situational acoustic trigger (with clean H2 abstention on non-corroborated triggers).
