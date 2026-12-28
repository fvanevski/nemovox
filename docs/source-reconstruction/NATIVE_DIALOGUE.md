# Native dialogue and non-destructive source assessment

MOSS is the primary recording recognizer, selected after the comparative campaign and episode-scale Mandarin and French qualification at da39c293711b624118bed704c9c0bd4ac80c7886. Those runs are host-specific evidence, not an accuracy guarantee or a test-count target. Retain native event text, model-observed segment intervals and anonymous recording-local speaker labels. The input hash, selected audio ordinal, decoded audio hash, model/runtime and raw generation bind the observation. No CTC lexical-reconstruction path remains supported.

The geometry-only assessment is inexpensive: union valid intervals (including simultaneous observations), complement against complete decoded duration, retain untimed/clamped IDs and report speaker label counts. It neither verifies speech recall nor validates character identity.

Optional explicit CPU FireRed AED assessment uses the exact same decoded audio. It records speech, singing and music independently, intersects speech activity with the uncovered intervals, and preserves raw observations. Overlap with singing/music is reported, not used to silently discard potential speech. Nominations are unresolved investigation candidates, never established omissions or speaker labels. This assessment command does not schedule challenges or apply corrections. Actual model/worker identity and raw observations bind resume. Unsupported device, mismatched audio or invalid intervals fail visibly.

```bash
PYTHONPATH=src:. python -m nvidia_transcribe.cli assess-source --recording-contract PATH --output-dir DIR
PYTHONPATH=src:. python -m nvidia_transcribe.cli assess-source ORIGINAL_MEDIA --recording-contract PATH --output-dir DIR --activity --model-resources PRIVATE_CONFIG
```

The second command requires a configured speech_activity resource; it performs no translation. Recognition itself uses the detector only for the opening check below. For subtitle generation, `auto` and `on` additionally enable bounded source recovery when the complete acoustic role set and original media are available. Otherwise `on` requests activity assessment and `auto` computes geometry. `off` skips additional assessment. See [source recovery](SOURCE_RECOVERY.md) for immutable native observations, interpreted occurrences and qualification.

## Opening check

A long opening of music or song before the first dialogue can make the recording pass place later events seconds, sometimes minutes, too early (#200). When a `speech_activity` resource is bound, `process-media` and `generate-subtitles` (so Studio too) check for this after the first pass. The check applies only when the first sustained detected speech that is not song starts at 60 s or later. The signs are:

- at least half of the steps between event starts, or between event ends, are whole seconds (recordings with 20 or more timed events)
- in the minute from the first dialogue, less than 75% of spoken event time lies on detected speech, or there are no spoken events at all

With any sign the whole recording is recognized once more. The recognizer gets a copy in which the opening is muted, except detected speech and spoken first-pass events with one second either side. Its length and times do not change, `audio_sha256` stays the recording's own, and `native_dialogue.muted_spans` lists what was muted. The second pass becomes the recording only if its times no longer advance in whole seconds, its events fit the detected speech in that minute better (or at least 95%), and none of these falls by more than one point: the fit from the first dialogue on, the share of detected speech covered from there on, and the share covered by spoken events in the opening. Otherwise the first pass stays. A drifted later line that happens to lie on detected speech in the opening can therefore keep a correct repair from being used; the receipt holds both passes' measurements.

The decision and its measurements are in `opening-drift.json`; `first-pass/` and `opening-muted/` keep both passes. An interrupted second pass resumes from its own checkpoint. A recording without a sign costs only the CPU detection, which source recovery then reuses. A drifted one costs one more recording pass. A failed or missing detector leaves the recording as it is and is reported as `speech_detector_failed`; a later resume checks again, and if that replaces the recording, hints already planned for it need `--fresh`. Changed media stops the job, and a failed second recognition stops it like any other failed recognition. There is no setting for this check.

Evaluate actual material failures rather than every gap or background sound. Investigate coherent scenes only when a candidate warrants it. Independent recognition, alignment and diarization are not permanent dependencies without demonstrated benefit. Contextual interpretation and subtitle translation quality belong to the subsequent translation work; do not repair source misrecognition by inventing supported speech or timestamps.

For the current downstream specialist/NInfer workflow and source-quality controls see [application architecture](../ARCHITECTURE.md). Native recognition, interpreted source and optional contextual English interpretation are separate authorities.
