import { describe, expect, it } from "vitest";
import { INITIAL_OPTIONS, TRANSLATION_REVIEW, LOCALIZATION_STYLES,
  hasAudioIndex, normalizeAudioIndex, streamLabel, isEnglishSourceToEnglish } from "./config-options";
import type { AudioStream } from "./api";

const tracks: AudioStream[] = [
  {index: 0, container_index: 1, codec: "aac", language: "fra", title: "French",
   channels: 2, sample_rate_hz: 48000},
  {index: 1, container_index: 3, codec: "eac3", language: "eng", title: "English",
   channels: 6, sample_rate_hz: 48000},
];

describe("Studio configuration guidance", () => {
  it("describes ASR and the single target-language review rather than source correction", () => {
    for (const options of [TRANSLATION_REVIEW, LOCALIZATION_STYLES]) {
      expect(options.every(x => x.label && x.description.length > 35)).toBe(true);
      expect(new Set(options.map(x => x.value)).size).toBe(options.length);
    }
    expect(TRANSLATION_REVIEW.some(x => x.value === "balanced")).toBe(true);
    expect(TRANSLATION_REVIEW[1].description).toContain("translation");
    expect(INITIAL_OPTIONS).not.toHaveProperty("refinement");
    expect(INITIAL_OPTIONS.translator).toBe("specialist");
    expect(INITIAL_OPTIONS.translation_review).toBe("balanced");
    expect(INITIAL_OPTIONS.ass_layout).toBe("auto");
    // Ordinary submission delegates admission to the shared backend policy.
    expect(INITIAL_OPTIONS).not.toHaveProperty("schedule_aware_dwell");
    expect(INITIAL_OPTIONS).not.toHaveProperty("constituent_srt_lines");
    expect(INITIAL_OPTIONS).not.toHaveProperty("condense_high_cps");
    expect(INITIAL_OPTIONS.source_language).toBe("auto");
    for (const key of ["chunk_policy", "chunk_seconds", "context_seconds", "alignment_fallback", "speaker_embeddings", "asr_mode"]) expect(INITIAL_OPTIONS).not.toHaveProperty(key);
    expect(isEnglishSourceToEnglish("en", "en")).toBe(true);
    expect(isEnglishSourceToEnglish("en-US", "English")).toBe(true);
    expect(isEnglishSourceToEnglish("eng", "en")).toBe(true);
    expect(isEnglishSourceToEnglish("auto", "en")).toBe(false);
    expect(isEnglishSourceToEnglish("fr", "en")).toBe(false);
  });
  it("never invents audio tracks or preserves indices from a different file", () => {
    expect(tracks.map(x => x.index)).toEqual([0, 1]);
    expect(hasAudioIndex(tracks, 0)).toBe(true);
    expect(hasAudioIndex(tracks, 2)).toBe(false);
    expect(normalizeAudioIndex(tracks.slice(0, 1), 1)).toBe(0);
    expect(normalizeAudioIndex(tracks, 1)).toBe(1);
    expect(hasAudioIndex(undefined, 0)).toBe(false);
    expect(streamLabel(tracks[0])).toContain("French");
    expect(streamLabel(tracks[1])).toContain("eng");
  });
});
