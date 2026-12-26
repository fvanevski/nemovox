export type MediaKind = "path" | "upload" | "url" | "contract" | "plex";
export type TaskKind = "transcription" | "translation" | "subtitles";
export type Step = "media" | "configure" | "preview";
import type { ExportArtifactType } from "./export-options";
export type { ExportArtifactType } from "./export-options";

export interface ExportPlan {
  destination: string | null;
  artifacts: ExportArtifactType[];
  save_remote_media: boolean;
  publish_to_plex?: boolean;
}
export interface PlexLibrary {
  name: string;
  path: string;
}
export interface PlexPublishItem {
  type?: string;
  format?: string;
  filename?: string;
  source?: string;
  destination?: string;
  sha256?: string;
  bytes?: number;
  overwritten?: boolean;
  status: string;
  error?: string;
}
export interface PlexPublishReport {
  status: "disabled" | "published" | "partial" | "failed";
  directory: string | null;
  items: PlexPublishItem[];
  updated_at?: number;
}
export interface ExportReport {
  status: "disabled" | "pending" | "complete" | "partial" | "failed";
  directory: string | null;
  items: {type: string; status: string; source?: string; destination?: string; error?: string; sha256?: string}[];
  updated_at?: number;
}
export interface StageEvent {
  id: string;
  status: "running" | "complete" | "skipped" | "failed" | "cancelled";
  at: number;
  detail: string;
}
export interface ExportDirectoryListing {
  roots: string[];
  default: string;
  directory: string;
  parent: string | null;
  directories: {name: string; path: string}[];
}

export interface MediaEntry {
  name: string;
  path: string;
  kind: "directory" | "file";
  library?: string;
}
export interface MediaListing {
  directory: string | null;
  parent?: string | null;
  library?: string | null;
  items: MediaEntry[];
}
export interface Glossary {
  name: string;
  path: string;
  characters: string[];
  terms: string[];
  notes: string;
}
export interface AudioStream {
  index: number;
  container_index: number | null;
  codec: string | null;
  language: string | null;
  title: string | null;
  channels: number | null;
  sample_rate_hz: number | null;
}
export interface ModelReadiness {
  state: string;
  ready: boolean;
  managed?: boolean;
  startable: boolean;
}
export interface ManagedModelStatus {
  asr: ModelReadiness;
  translation_review: ModelReadiness;
  error?: string;
}
export interface TranslationBackendStatus {
  specialist: {configured: boolean; device: string | null; detail: string};
}
export interface JobOptions {
  source_language: string;
  target_language: string;
  audio_stream: number;
  translator: "specialist" | "none";
  translation_review: "off" | "conservative" | "balanced" | "expressive";
  semantic_processing?: Record<string, unknown> | null;
  style: "natural" | "literal" | "expressive";
  glossary: string | null;
  ass_layout: "auto" | "standard" | "raised_main";
  ass_max_lanes: 2 | 3;
  formats: ("srt" | "ass")[];
  source_quality?: "auto" | "on" | "off";
  review_evidence?: "auto" | "off";
  adaptive_semantics?: "auto" | "off";
  review_context?: "english" | "bilingual";
  review_evidence_per_batch?: number;
  max_chars?: number;
  max_lines?: number;
  min_display?: number;
  max_display?: number;
  target_cps?: number;
  ass_margin_v?: number;
  ass_opaque_box?: boolean;
  schedule_aware_dwell?: boolean | null;
  constituent_srt_lines?: boolean | null;
}
export type RenderOptions = Pick<JobOptions, "ass_layout" | "ass_max_lanes" | "formats" |
  "max_chars" | "max_lines" | "min_display" | "max_display" | "target_cps" | "ass_margin_v" | "ass_opaque_box" | "schedule_aware_dwell" | "constituent_srt_lines">;
export interface JobRequest {
  source: { kind: MediaKind; value: string };
  task: TaskKind;
  options: JobOptions;
  export?: ExportPlan;
}
export interface Job {
  id: string;
  state: "queued" | "running" | "complete" | "failed" | "interrupted" | "cancelled";
  stage: string;
  progress: number;
  request: JobRequest;
  source_path: string | null;
  created_at: number;
  updated_at: number;
  error: string | null;
  export_report?: ExportReport;
  plex_publish_report?: PlexPublishReport | null;
  stage_history?: StageEvent[];
  rerender?: {parent_job_id: string; contract_sha256: string};
}
export interface Cue {
  start: number | null;
  end: number | null;
  text: string;
  speaker?: string | null;
  utterance_id?: string | null;
  lane?: number | null;
  ass_bounds?: [number, number, number, number];
}
export interface AdmissionSummary {
  policy_version: number; mode: "auto" | "request" | "off"; state: string;
  examined: number; applied: number; budget_skipped?: number;
}
export interface Preview { kind: "pending" | "subtitles" | "transcript"; cues: Cue[]; ass_cues?: Cue[] | null; presentation?: {layout: string; status: string; caption_status?: string; observation_status?: string} | null; display_stats?: Record<string, number> | null; adaptive_admission?: {schedule_aware_dwell: AdmissionSummary; constituent_srt_lines: AdmissionSummary} | null; }
export interface ReviewAllocation {
  id: string; source_text: string; speaker_id: string | null;
  source_start: number | null; source_end: number | null;
  primary: string | null; proposal: string | null; selected: string;
  selection_status: string | null; rejection_reason: string | null;
}
export interface ReviewItem {
  owner: string; atomic: boolean; comparison_state: string;
  request_sha256?: string; response_sha256?: string; replayed_choice?: string; reason?: string;
  findings: {dimension: string; criterion: string; source_basis: string; original: string; proposal: string; materiality?: string}[];
  allocation_adequacy?: Record<"original" | "proposal", {status: string; basis: string}>;
  selection_authority?: string;
  meaning_dispositions?: Record<"original" | "proposal", string>;
  assessment_pair?: Record<"original" | "proposal", {kind: string; sha256: string; request_sha256: string | null;
    allocation: {id: string; english: string}[]}>;
  physical_assessment?: {protected_gain: boolean; positive_adequacy: boolean; consequential_veto: boolean; typed_regression: boolean} | null;
  corrective_realization?: {status: string; selected_kind: string; selected_disposition?: string; continuity_fallback: boolean;
    base_comparison_sha256: string; incumbent_sha256: string; selected_candidate_sha256: string;
    attempt_refs: Record<string,string>};
  allocation: ReviewAllocation[];
}
export interface CaptionGapAdvisory {
  caption_id: string; literal_text: string; requested_seek_s: number;
  frame_sha256: string; observation_sha256: string;
  status: "advisory_uncovered_caption_frame"; speech_status: "unverified";
  canonical_source_changed: false;
}
export interface ReviewPage {
  state: string; items: ReviewItem[]; total: number | null; next_offset: number | null;
  contract_sha256: string | null; receipt: string | null; decision_count?: number;
  advisory_gap_candidates?: CaptionGapAdvisory[];
}
export interface Artifact { name: string; path: string; url: string; }

async function json<T>(route: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? "GET").toUpperCase();
  const headers = new Headers(init?.headers);
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) headers.set("X-Nemovox-Request", "1");
  const res = await fetch("/api" + route, {...init, headers});
  if (!res.ok) {
    let message = "Request failed (" + res.status + ")";
    try {
      const body = await res.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (typeof body.error === "string") message = body.error;
    } catch { /* non-JSON response */ }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}
export const studio = {
  health: () => json<{status: string; ffmpeg: boolean; ytdlp: boolean; media_roots: string[]; plex_libraries?: PlexLibrary[]}>("/health"),
  browse: (path?: string | null) => json<MediaListing>("/media" + (path ? "?path=" + encodeURIComponent(path) : "")),
  browsePlex: (path?: string | null) => json<MediaListing>("/plex/media" + (path ? "?path=" + encodeURIComponent(path) : "")),
  exportDirectories: (path?: string | null) => json<ExportDirectoryListing>(
    "/export-directories" + (path ? "?path=" + encodeURIComponent(path) : "")),
  history: (offset = 0, limit = 20) => json<{items: Job[]; total: number; next_offset: number | null}>(
    "/job-history?offset=" + offset + "&limit=" + limit),
  glossaries: () => json<Glossary[]>("/glossaries"),
  inspect: (source: JobRequest["source"]) => json<{audio_streams: AudioStream[]}>("/media/inspect", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(source),
  }),
  translationBackends: () => json<TranslationBackendStatus>("/translation-backends"),
  modelStatus: () => json<ManagedModelStatus>("/resource-status"),
  jobs: () => json<Job[]>("/jobs"),
  job: (id: string) => json<Job>("/jobs/" + id),
  review: (id: string, offset = 0, receipt?: string) => json<ReviewPage>(
    "/jobs/" + id + "/review?offset=" + offset + (receipt ? "&receipt=" + encodeURIComponent(receipt) : "")),
  rerender: (id: string, contract_sha256: string, options: Partial<RenderOptions>, exportPlan?: ExportPlan) =>
    json<Job>("/jobs/" + id + "/rerender", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({contract_sha256, options, export: exportPlan})}),
  retention: (id: string) => json<{state: string; automatic_deletion: boolean; deletion_authorized: boolean;
    eligible_for_review: boolean; items: {path: string; bytes: number}[]}>("/jobs/" + id + "/retention"),
  preview: (id: string) => json<Preview>("/jobs/" + id + "/preview"),
  artifacts: (id: string) => json<Artifact[]>("/jobs/" + id + "/artifacts"),
  logs: (id: string) => json<{lines: string[]}>("/jobs/" + id + "/logs"),
  logChunk: (id: string, offset: number, limit = 65536) => json<{
    text: string; next_offset: number; total: number; complete: boolean;
  }>("/jobs/" + id + "/log/chunk?offset=" + offset + "&limit=" + limit),
  logDownload: (id: string) => "/api/jobs/" + id + "/log/download",
  exports: (id: string) => json<ExportReport>("/jobs/" + id + "/exports"),
  submit: (body: JobRequest) => json<Job>("/jobs", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  }),
  cancel: (id: string) => json<Job>("/jobs/" + id + "/cancel", {method: "POST"}),
  upload: async (file: File) => {
    const body = new FormData();
    body.append("media_file", file);
    return json<{path: string; size_bytes: number}>("/media/upload", {method: "POST", body});
  },
};
export function secondsLabel(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  const h = Math.floor(value / 3600);
  const m = Math.floor((value % 3600) / 60);
  const s = Math.floor(value % 60);
  const decimals = Math.round((value - Math.floor(value)) * 100);
  return (h ? String(h).padStart(2, "0") + ":" : "") +
    String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0") +
    "." + String(decimals).padStart(2, "0");
}
