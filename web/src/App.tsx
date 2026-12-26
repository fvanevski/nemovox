import { useEffect, useMemo, useRef, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { motion } from "motion/react";
import {
  Activity, AudioLines, Captions, Check, CheckCircle2, ChevronLeft, ChevronRight,
  CircleAlert, Clapperboard, Clock3, CloudDownload, Download, FileAudio2,
  FileText, Film, Folder, FolderOpen, Globe2, HardDrive, Languages, LoaderCircle,
  MonitorPlay, Pause, Play, RotateCcw, Settings2, SlidersHorizontal, Sparkles,
  Square, UploadCloud, Waves, X
} from "lucide-react";
import { studio, secondsLabel, type Cue, type Glossary, type Job, type JobOptions, type JobRequest, type MediaKind, type Step, type TaskKind } from "./api";
import { TRANSLATION_REVIEW, LOCALIZATION_STYLES, hasAudioIndex, normalizeAudioIndex, streamLabel, isEnglishSourceToEnglish, INITIAL_OPTIONS } from "./config-options";
import { ExplainedSelect } from "./ExplainedSelect";
import { RenderControls, ReviewPanel, SemanticControls } from "./ReviewPanel";
import { emptySource, sourceForSubmission, uploadResponseIsCurrent, type SourceMethod } from "./source-selection";
import { mediaPreviewState, resultQueryKey } from "./job-display";
import { availableArtifacts, selectedArtifacts, type ExportArtifactType } from "./export-options";

const TASKS: {id: TaskKind; title: string; description: string; icon: typeof FileAudio2}[] = [
  {id: "transcription", title: "Transcribe", description: "Source-language transcript with speakers and timing.", icon: AudioLines},
  {id: "translation", title: "Translate", description: "Contextual English dialogue from media or a transcript.", icon: Languages},
  {id: "subtitles", title: "Subtitles", description: "Natural English SRT and styled ASS, ready to watch.", icon: Captions},
];
const LANGUAGES = [
  ["auto", "Select spoken language / use imported contract"], ["zh", "Mandarin Chinese"], ["fr", "French"], ["ja", "Japanese"],
  ["ko", "Korean"], ["es", "Spanish"], ["de", "German"], ["en", "English"],
];
const stages: {id: Step; name: string; icon: typeof Film; detail: string}[] = [
  {id: "media", name: "Media & task", icon: Clapperboard, detail: "Input, language, and objective"},
  {id: "configure", name: "Configure", icon: SlidersHorizontal, detail: "Processing and presentation"},
  {id: "preview", name: "Process & preview", icon: MonitorPlay, detail: "Live results and subtitle review"},
];

function Pill({children, tone = "neutral"}: {children: React.ReactNode; tone?: "neutral" | "good" | "warning"}) {
  const colors = {neutral: "text-slate-300 border-slate-600/60", good: "text-teal-200 border-teal-600/50 bg-teal-900/20", warning: "text-amber-200 border-amber-700/60 bg-amber-900/20"};
  return <span className={"pill " + colors[tone]}>{children}</span>;
}
function SectionTitle({eyebrow, title, sub}: {eyebrow: string; title: string; sub?: string}) {
  return <div className="mb-6"><div className="eyebrow mb-2">{eyebrow}</div>
    <h2 className="text-2xl font-semibold tracking-tight text-white">{title}</h2>
    {sub && <p className="mt-2 max-w-2xl text-sm leading-6 muted">{sub}</p>}
  </div>;
}
function Field({title, hint, children}: {title: string; hint?: string; children: React.ReactNode}) {
  return <label className="block min-w-0"><span className="label">{title}</span>{children}
    {hint && <span className="mt-2 block text-xs leading-5 text-slate-500">{hint}</span>}
  </label>;
}
function Select({value, onChange, children}: {value: string | number; onChange: (v: string) => void; children: React.ReactNode}) {
  return <select className="control" value={value} onChange={e => onChange(e.target.value)}>{children}</select>;
}
function TaskCard({task, active, onClick}: {task: typeof TASKS[number]; active: boolean; onClick: () => void}) {
  const Icon = task.icon;
  return <button type="button" onClick={onClick} aria-pressed={active}
    className={"flex min-h-32 flex-col items-start rounded-xl border p-4 text-left transition " + (active
      ? "border-teal-400/70 bg-[#17363d] ring-1 ring-teal-400/20"
      : "border-[#304051] bg-[#101925] hover:border-[#49657b] hover:bg-[#192635]")}>
    <div className="mb-3 flex w-full items-center justify-between">
      <Icon className={active ? "text-teal-300" : "text-slate-400"} size={22}/>
      {active && <CheckCircle2 className="text-teal-300" size={18}/>}
    </div>
    <span className="text-sm font-bold">{task.title}</span>
    <span className="mt-1 text-xs leading-5 muted">{task.description}</span>
  </button>;
}
function StatusIcon({state}: {state: Job["state"]}) {
  if (state === "complete") return <CheckCircle2 size={17} className="text-teal-300"/>;
  if (state === "running" || state === "queued") return <LoaderCircle size={17} className="animate-spin text-sky-300"/>;
  return <CircleAlert size={17} className="text-amber-300"/>;
}

function readInitialLocation(): { step: Step; jobId: string | null } {
  if (typeof window === "undefined") return { step: "media", jobId: null };
  const params = new URLSearchParams(window.location.search);
  const job = params.get("job");
  const rawStep = params.get("step");
  const validStep: Step = rawStep === "media" || rawStep === "configure" || rawStep === "preview"
    ? rawStep
    : (job ? "preview" : "media");
  return { step: validStep, jobId: job || null };
}

export default function App() {
  const queryClient = useQueryClient();
  const initialLocation = useMemo(readInitialLocation, []);
  const [step, setStep] = useState<Step>(initialLocation.step);
  const [sourceMethod, setSourceMethod] = useState<SourceMethod>("browse");
  const sourceMethodRef = useRef<SourceMethod>("browse");
  const uploadEpoch = useRef(0);
  const [source, setSource] = useState<{kind: MediaKind; value: string}>(emptySource("browse"));
  const [browserDir, setBrowserDir] = useState<string | null>(null);
  const [plexDir, setPlexDir] = useState<string | null>(null);
  const [publishToPlex, setPublishToPlex] = useState(true);
  const [task, setTask] = useState<TaskKind>("subtitles");
  const [options, setOptions] = useState<JobOptions>(INITIAL_OPTIONS);
  const [semanticDraft, setSemanticDraft] = useState("");
  const [jobId, setJobId] = useState<string | null>(initialLocation.jobId);
  const [error, setError] = useState<string>("");
  const [advanced, setAdvanced] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [cueSearch, setCueSearch] = useState("");
  const [assPreviewReady, setAssPreviewReady] = useState(false);
  const [videoError, setVideoError] = useState(false);
  const [outputFolder, setOutputFolder] = useState("");
  const [exportSelection, setExportSelection] = useState<ExportArtifactType[]>([
    "source_transcript", "final_english", "srt", "ass",
  ]);
  const [saveRemoteMedia, setSaveRemoteMedia] = useState(false);
  const [exportBrowseDir, setExportBrowseDir] = useState<string | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [historyOffset, setHistoryOffset] = useState(0);
  const [logCopyMessage, setLogCopyMessage] = useState("");
  const [logSearch, setLogSearch] = useState("");
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (jobId) params.set("job", jobId); else params.delete("job");
    if (step !== "media" || jobId) params.set("step", step); else params.delete("step");
    const qs = params.toString();
    const nextUrl = window.location.pathname + (qs ? "?" + qs : "");
    window.history.replaceState(null, "", nextUrl);
  }, [step, jobId]);
  const selectedJob = useQuery({queryKey: ["job", jobId], queryFn: () => studio.job(jobId!), enabled: !!jobId,
    refetchInterval: (query) => ["running", "queued"].includes(query.state.data?.state || "") ? 1500 : false});
  const currentJob = selectedJob.data;
  const mediaState = mediaPreviewState(currentJob);
  const canShowVideo = mediaState === "ready" && !videoError;
  const jobs = useQuery({queryKey: ["jobs"], queryFn: studio.jobs, refetchInterval: 4000});
  const health = useQuery({queryKey: ["health"], queryFn: studio.health, refetchInterval: 30000});
  const listing = useQuery({queryKey: ["media", browserDir], queryFn: () => studio.browse(browserDir), enabled: sourceMethod === "browse"});
  const plexListing = useQuery({queryKey: ["plex-media", plexDir], queryFn: () => studio.browsePlex(plexDir), enabled: sourceMethod === "plex"});
  const plexLibraries = health.data?.plex_libraries ?? [];
  const exportFolders = useQuery({queryKey: ["export-directories", exportBrowseDir],
    queryFn: () => studio.exportDirectories(exportBrowseDir), retry: false});
  useEffect(() => {
    if (!outputFolder && exportFolders.data?.default) setOutputFolder(exportFolders.data.default);
  }, [outputFolder, exportFolders.data?.default]);
  const history = useQuery({queryKey: ["job-history", historyOffset],
    queryFn: () => studio.history(historyOffset), enabled: showHistory});
  const selectedSource = sourceForSubmission(sourceMethod, source);
  const isLocalMedia = selectedSource?.kind === "path" || selectedSource?.kind === "upload" || selectedSource?.kind === "plex";
  const audioInfo = useQuery({
    queryKey: ["audio-tracks", selectedSource?.kind, selectedSource?.value],
    queryFn: () => studio.inspect(selectedSource!),
    enabled: !!selectedSource && isLocalMedia, retry: false,
  });
  const translationBackends = useQuery({queryKey: ["translation-backends"], queryFn: studio.translationBackends});
  const managedResources = useQuery({queryKey: ["resource-status"], queryFn: studio.modelStatus, refetchInterval: 10000});
  const glossaries = useQuery({queryKey: ["glossaries"], queryFn: studio.glossaries});
  const selectedGlossary = glossaries.data?.find(g => g.path === options.glossary);
  const audioTracks = isLocalMedia ? audioInfo.data?.audio_streams : undefined;
  const englishOnly = isEnglishSourceToEnglish(options.source_language, options.target_language);
  const dedicatedBackend = options.translator === "specialist";
  const mtAvailability = dedicatedBackend ? translationBackends.data?.specialist : undefined;
  const specialistLanguageInvalid = options.translator === "specialist" && !englishOnly && !["auto", "fr", "ja", "zh"].includes(options.source_language);
  const audioValid = !isLocalMedia || hasAudioIndex(audioTracks, options.audio_stream);
  useEffect(() => {
    if (isLocalMedia && audioTracks?.length) {
      const next = normalizeAudioIndex(audioTracks, options.audio_stream);
      if (next !== options.audio_stream) setOptions(prev => ({...prev, audio_stream: next}));
    }
  }, [isLocalMedia, audioTracks, options.audio_stream]);
  // A distinct final cache key guarantees one post-completion fetch, even if
  // the job poll finishes before the preview/artifact poll runs.
  const preview = useQuery({queryKey: resultQueryKey("preview", jobId, currentJob?.state),
    queryFn: () => studio.preview(jobId!), enabled: !!jobId,
    refetchInterval: currentJob?.state === "complete" ? false : 4000});
  const artifacts = useQuery({queryKey: resultQueryKey("artifacts", jobId, currentJob?.state),
    queryFn: () => studio.artifacts(jobId!), enabled: !!jobId,
    refetchInterval: currentJob?.state === "complete" ? false : 5000});
  const assUrl = artifacts.data?.find(item => item.name.endsWith(".ass"))?.url;
  // Terminal-state cache keys guarantee fresh logs and exports after finalization.
  const terminal = !!currentJob && !["running", "queued"].includes(currentJob.state);
  const logs = useQuery({queryKey: ["logs", jobId, terminal ? "terminal" : "active"],
    queryFn: () => studio.logs(jobId!), enabled: !!jobId,
    refetchInterval: !terminal ? 3000 : false});
  const exportsReport = useQuery({queryKey: ["exports", jobId, terminal ? "terminal" : "active"],
    queryFn: () => studio.exports(jobId!), enabled: !!jobId,
    refetchInterval: !terminal ? 4000 : false});

  const submit = useMutation({
    mutationFn: studio.submit,
    onSuccess: (job) => {setJobId(job.id); setStep("preview"); setError(""); queryClient.invalidateQueries({queryKey: ["jobs"]});},
    onError: (e: Error) => setError(e.message),
  });
  const upload = useMutation({
    mutationFn: ({file}: {file: File; epoch: number}) => studio.upload(file),
    onSuccess: (result, submitted) => {
      if (uploadResponseIsCurrent(sourceMethodRef.current, submitted.epoch, uploadEpoch.current)) {
        setSource({kind: "upload", value: result.path}); setOptions(prev => ({...prev, audio_stream: 0})); setError("");
      }
    },
    onError: (e: Error, submitted) => {
      if (uploadResponseIsCurrent(sourceMethodRef.current, submitted.epoch, uploadEpoch.current)) setError(e.message);
    },
  });
  const cancel = useMutation({mutationFn: studio.cancel, onSuccess: () => {
    queryClient.invalidateQueries({queryKey: ["job", jobId]});
  }});

  function option<K extends keyof JobOptions>(key: K, value: JobOptions[K]) {
    setOptions(prev => ({...prev, [key]: value}));
  }
  function chooseSourceMethod(next: SourceMethod) {
    sourceMethodRef.current = next;
    uploadEpoch.current += 1; // Invalidate an upload started in another mode.
    setSourceMethod(next);
    setSource(emptySource(next));
    setOptions(prev => ({...prev, audio_stream: 0}));
    setError("");
  }
  function start() {
    if (!selectedSource) {setError("Select a media file, upload a file, or enter a URL."); setStep("media"); return;}
    if (selectedSource.kind !== "contract" && options.source_language === "auto") {setError("Select the actual spoken language."); return;}
    if (!audioValid) {setError("Wait for audio inspection or select an available audio track."); return;}
    if (task !== "transcription" && specialistLanguageInvalid) {
      setError("Specialist translation supports French, Japanese and Chinese to English. Other language directions are not admitted to this backend.");
      return;
    }
    if (task !== "transcription" && dedicatedBackend && !englishOnly &&
        mtAvailability?.configured !== true) {
      setError(mtAvailability?.detail || "Dedicated translation availability is not confirmed.");
      return;
    }
    if (!outputFolder.trim()) {
      setError("Select an output folder on the processing host."); setStep("media"); return;
    }
    let semanticProcessing: Record<string, unknown> | null = null;
    if (task !== "transcription" && semanticDraft.trim()) {
      try {
        const parsed: unknown = JSON.parse(semanticDraft);
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
          throw new Error("Expected a JSON object.");
        }
        semanticProcessing = parsed as Record<string, unknown>;
      } catch (exc) {
        setError("Invalid semantic processing JSON: " + (exc as Error).message);
        return;
      }
    }
    if (Object.values(options).some(value => typeof value === "number" && !Number.isFinite(value))) {
      setError("Complete all numeric configuration fields."); return;
    }
    const req: JobRequest = {
      source: selectedSource, task,
      options: {...options, semantic_processing: semanticProcessing, formats: task === "subtitles" ? ["srt", "ass"] : ["srt"]},
      export: {destination: outputFolder.trim(), artifacts: selectedArtifacts(task, exportSelection),
        save_remote_media: selectedSource.kind === "url" && saveRemoteMedia,
        publish_to_plex: selectedSource.kind === "plex" && task === "subtitles" && publishToPlex},
    };
    setError("");
    submit.mutate(req);
  }
  async function copyFullLog() {
    if (!jobId) return;
    try {
      let offset = 0;
      let value = "";
      for (let pages = 0; pages < 33; pages++) {
        const part = await studio.logChunk(jobId, offset, 65536);
        value += part.text;
        if (value.length > 2_000_000) throw new Error("Large log: use Download full log.");
        if (part.complete) {
          await navigator.clipboard.writeText(value);
          setLogCopyMessage("Full log copied.");
          return;
        }
        if (part.next_offset <= offset) throw new Error("Log reader made no progress.");
        offset = part.next_offset;
      }
      throw new Error("Log exceeds copy limit: download full log.");
    } catch (exc) {setLogCopyMessage((exc as Error).message);}
  }
  const ready = selectedSource !== null;
  const cues = (assPreviewReady ? preview.data?.ass_cues : undefined) || preview.data?.cues || [];
  const active = cues.filter(c => c.start !== null && c.end !== null && currentTime >= c.start && currentTime < c.end).slice(0, 3);
  const filteredCues = useMemo(() => cues.filter(c => c.text.toLowerCase().includes(cueSearch.toLowerCase())), [cues, cueSearch]);
  useEffect(() => {setCurrentTime(0); setVideoError(false);}, [jobId]);
  useEffect(() => {
    setAssPreviewReady(false);
    if (!assUrl || !canShowVideo || !videoRef.current || step !== "preview") return;
    let disposed = false;
    let renderer: { destroy?: () => void } | undefined;
    void import("jassub").then(async ({default: JASSUB}) => {
      if (disposed || !videoRef.current) return;
      const instance = new JASSUB({video: videoRef.current, subUrl: assUrl});
      renderer = instance;
      await instance.ready;
      if (!disposed) setAssPreviewReady(true);
    }).catch(() => {if (!disposed) setAssPreviewReady(false);});
    return () => {disposed = true; renderer?.destroy?.();};
  }, [jobId, assUrl, step, canShowVideo]);

  return <div className="min-h-screen">
    <header className="border-b border-[#273648] bg-[#0b121b]/90">
      <div className="shell flex h-[80px] items-center justify-between !pb-0">
        <div className="flex items-center gap-4">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-teal-400/40 bg-[#15383c] shadow-[0_0_35px_rgba(69,184,180,.10)]">
            <Waves className="text-teal-300" size={23}/>
          </div>
          <div><div className="text-[19px] font-bold tracking-[-.03em]">nemovox<span className="font-medium text-teal-300"> studio</span></div>
            <div className="text-[10px] font-bold uppercase tracking-[.22em] text-slate-500">Local audio intelligence</div>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <Pill tone={health.isSuccess ? "good" : "warning"}>
            <span className={"h-2 w-2 rounded-full " + (health.isSuccess ? "bg-teal-300" : "bg-amber-300")}/>
            {health.isSuccess ? "Backend connected" : "Backend unavailable"}
          </Pill>
          <span className="hidden items-center gap-2 text-xs muted sm:flex"><HardDrive size={14}/> Local processing</span>
        </div>
      </div>
    </header>

    <Tabs.Root value={step} onValueChange={v => setStep(v as Step)} orientation="vertical" className="shell grid gap-7 pt-8 lg:grid-cols-[265px_minmax(0,1fr)]">
      <aside className="space-y-6">
        <div className="panel p-3">
          <div className="eyebrow px-3 pb-3 pt-2">Workflow</div>
          <Tabs.List className="grid gap-1" aria-label="Workflow stages">
            {stages.map((item, i) => {
              const Icon = item.icon;
              return <Tabs.Trigger key={item.id} value={item.id} className="step w-full text-left" data-state={step === item.id ? "active" : i < stages.findIndex(s => s.id === step) ? "done" : "inactive"}>
                <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#223141]"><Icon size={17}/></span>
                <span className="min-w-0"><span className="block">{item.name}</span>
                  <span className="mt-0.5 block text-[11px] font-normal text-slate-500">{item.detail}</span></span>
              </Tabs.Trigger>;
            })}
          </Tabs.List>
        </div>
        <div className="panel p-4">
          <div className="mb-4 flex items-center justify-between"><span className="eyebrow">Recent runs</span><RotateCcw size={14} className="text-slate-500"/></div>
          <div className="space-y-1">
            {!jobs.data?.length && <p className="text-xs leading-6 muted">Completed tasks will appear here for quick review.</p>}
            {jobs.data?.slice(0, 8).map(j =>
              <button key={j.id} onClick={() => {setJobId(j.id); setStep("preview");}}
                className={"flex w-full items-center gap-3 rounded-lg px-2 py-3 text-left hover:bg-[#223343] " + (jobId === j.id ? "bg-[#1e3440]" : "")}>
                <StatusIcon state={j.state}/>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-xs font-semibold">{j.request.source.value.split("/").pop() || "Remote media"}</span>
                  <span className="mt-1 block text-[11px] capitalize text-slate-500">{j.request.task} · {j.state}</span>
                </span>
              </button>)}
          </div>
        </div>
        <div className="panel p-4">
          <button className="btn btn-secondary w-full" onClick={() => setShowHistory(v => !v)}>
            {showHistory ? "Hide all runs" : "Browse all runs"}
          </button>
          {showHistory && <div className="mt-3 space-y-2 border-t border-[#314154] pt-3">
            {history.isError && <p role="alert" className="text-xs text-rose-300">Could not load job history.</p>}
            {history.data?.items.map(j => <button key={j.id}
              onClick={() => {setJobId(j.id); setStep("preview");}}
              className="block w-full rounded-lg border border-[#304052] p-2 text-left text-xs hover:bg-[#223343]">
              <span className="block truncate">{j.request.source.value.split("/").pop() || j.id}</span>
              <span className="muted">{j.request.task} · {j.state} · {new Date(j.created_at * 1000).toLocaleDateString()}</span>
            </button>)}
            {history.data?.total === 0 && <p className="text-xs muted">No saved runs.</p>}
            <div className="flex items-center justify-between gap-2">
              <button className="btn btn-ghost !min-h-8" disabled={historyOffset === 0}
                onClick={() => setHistoryOffset(v => Math.max(0, v - 20))}>Previous</button>
              <span className="text-xs muted">{history.data?.total ? historyOffset + 1 : 0}–{history.data ? historyOffset + history.data.items.length : 0} of {history.data?.total ?? "…"}</span>
              <button className="btn btn-ghost !min-h-8" disabled={history.data?.next_offset == null}
                onClick={() => setHistoryOffset(history.data?.next_offset ?? historyOffset)}>Next</button>
            </div>
          </div>}
        </div>
        <div className="px-2 text-xs leading-6 text-slate-500">
          Default resources use local ASR and configurable text models. Model endpoints are defined on the processing host.
        </div>
      </aside>

      <main className="min-w-0">
        <div className="mb-7 flex flex-wrap items-end justify-between gap-4">
          <div><span className="eyebrow text-teal-300/80">Multilingual workflow</span>
            <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">Make every story <span className="text-[#78d3c9]">understandable.</span></h1>
            <p className="mt-2 text-sm muted">From original audio to natural dialogue and watchable subtitles.</p>
          </div>
          <Pill><Sparkles size={12}/> RTX-accelerated where available</Pill>
        </div>
        {error && <div role="alert" className="mb-5 flex items-start gap-3 rounded-xl border border-rose-700/50 bg-rose-950/30 p-4 text-sm text-rose-200">
          <CircleAlert size={18}/><span className="flex-1">{error}</span><button aria-label="Dismiss error" onClick={() => setError("")}><X size={16}/></button>
        </div>}

        <Tabs.Content value="media" className="outline-none"><motion.div initial={{opacity: 0, y: 8}} animate={{opacity: 1, y: 0}} className="space-y-6">
          <section className="panel p-6">
            <SectionTitle eyebrow="01 / Source" title="Choose your media" sub="Browse host files, pick from your Plex library, upload from this browser, or import a remote URL."/>
            <div className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-4">
              {([
                ["browse", FolderOpen, "Host files"],
                ["plex", Clapperboard, "Plex library"],
                ["upload", UploadCloud, "Upload"],
                ["url", Globe2, "Remote URL"],
              ] as const).map(([key, Icon, label]) =>
                <button key={key} onClick={() => chooseSourceMethod(key)}
                  className={"flex items-center justify-center gap-2 rounded-lg border px-3 py-3 text-xs font-semibold " +
                    (sourceMethod === key ? "border-teal-500/70 bg-[#15383c] text-teal-200" : "border-[#304052] bg-[#111a26] text-slate-400 hover:bg-[#1d2c3a]")}>
                  <Icon size={16}/>{label}
                </button>)}
            </div>

            {sourceMethod === "browse" && <div>
              <div className="mb-3 flex items-center gap-3 text-xs muted">
                <Folder size={15}/>
                <span className="min-w-0 flex-1 truncate">{listing.data?.directory || "Available media folders"}</span>
                {listing.data?.parent && <button className="btn btn-ghost !min-h-8 !px-2" onClick={() => setBrowserDir(listing.data?.parent || null)}><ChevronLeft size={16}/> Up</button>}
                {browserDir && <button className="btn btn-ghost !min-h-8 !px-2" onClick={() => setBrowserDir(null)}>Roots</button>}
              </div>
              <div className="scrollbar max-h-[275px] overflow-y-auto rounded-xl border border-[#2d3e50] bg-[#0c1420] p-2">
                {listing.isLoading && <div className="p-4 text-xs muted">Loading folders…</div>}
                {listing.isError && <div className="p-4 text-xs text-rose-300">Unable to browse the selected directory.</div>}
                {!listing.isLoading && !listing.data?.items.length && <div className="p-4 text-xs muted">No supported media files in this folder.</div>}
                {listing.data?.items.map(item =>
                  <button key={item.path} className="media-row" data-selected={source.value === item.path}
                    onClick={() => {
                      if (item.kind === "directory") setBrowserDir(item.path);
                      else {setSource({kind: item.name === "recording.contract.json" ? "contract" : "path", value: item.path});
                        setOptions(prev => ({...prev, audio_stream: 0}));}
                    }}>
                    {item.kind === "directory" ? <Folder size={17} className="shrink-0 text-sky-300"/> : <Film size={17} className="shrink-0 text-teal-300"/>}
                    <span className="flex-1 truncate text-sm">{item.name}</span>
                    {source.value === item.path ? <Check size={16} className="text-teal-300"/> : item.kind === "directory" ? <ChevronRight size={16} className="text-slate-500"/> : null}
                  </button>)}
              </div>
              <p className="mt-3 text-xs muted">Browser file paths are selected from server-approved directories. This does not expose the host filesystem to the browser.</p>
            </div>}
            {sourceMethod === "plex" && <div>
              {plexLibraries.length > 0 && <div className="mb-3 flex flex-wrap gap-2">
                {plexLibraries.map(lib =>
                  <button key={lib.path} onClick={() => setPlexDir(lib.path)}
                    className={"rounded-lg border px-3 py-1.5 text-xs font-semibold " +
                      (plexListing.data?.library === lib.name ? "border-teal-500/70 bg-[#15383c] text-teal-200" : "border-[#304052] bg-[#111a26] text-slate-300 hover:bg-[#1d2c3a]")}>
                    {lib.name}
                  </button>)}
              </div>}
              <div className="mb-3 flex items-center gap-3 text-xs muted">
                <Clapperboard size={15}/>
                <span className="min-w-0 flex-1 truncate">{plexListing.data?.directory || "Configured Plex libraries"}</span>
                {plexListing.data?.parent && <button className="btn btn-ghost !min-h-8 !px-2" onClick={() => setPlexDir(plexListing.data?.parent || null)}><ChevronLeft size={16}/> Up</button>}
                {plexDir && <button className="btn btn-ghost !min-h-8 !px-2" onClick={() => setPlexDir(null)}>Libraries</button>}
              </div>
              <div className="scrollbar max-h-[275px] overflow-y-auto rounded-xl border border-[#2d3e50] bg-[#0c1420] p-2">
                {plexListing.isLoading && <div className="p-4 text-xs muted">Loading Plex library…</div>}
                {plexListing.isError && <div className="p-4 text-xs text-rose-300">Unable to browse the selected Plex library folder.</div>}
                {!plexListing.isLoading && !plexListing.data?.items.length && <div className="p-4 text-xs muted">
                  {plexLibraries.length === 0 ? "No Plex libraries configured on this host (set NEMOVOX_STUDIO_PLEX_ROOT)." : "No supported media files in this folder."}
                </div>}
                {plexListing.data?.items.map(item =>
                  <button key={item.path} className="media-row" data-selected={source.value === item.path}
                    onClick={() => {
                      if (item.kind === "directory") setPlexDir(item.path);
                      else {setSource({kind: "plex", value: item.path});
                        setOptions(prev => ({...prev, audio_stream: 0}));}
                    }}>
                    {item.kind === "directory" ? <Folder size={17} className="shrink-0 text-sky-300"/> : <Film size={17} className="shrink-0 text-teal-300"/>}
                    <span className="flex-1 truncate text-sm">{item.name}</span>
                    {source.value === item.path ? <Check size={16} className="text-teal-300"/> : item.kind === "directory" ? <ChevronRight size={16} className="text-slate-500"/> : null}
                  </button>)}
              </div>
              {task === "subtitles" && <label className="mt-3 flex items-center gap-2 text-xs text-slate-300">
                <input type="checkbox" checked={publishToPlex} onChange={e => setPublishToPlex(e.target.checked)}/>
                <span>Copy generated .ass / .srt subtitles alongside the source media in Plex on completion</span>
              </label>}
              <p className="mt-2 text-xs muted">Subtitles are written atomically as &lt;media_stem&gt;.&lt;lang&gt;.ass / .srt in the selected Plex folder; source media files are never modified.</p>
            </div>}
            {sourceMethod === "upload" && <label className="flex cursor-pointer flex-col items-center gap-3 rounded-xl border border-dashed border-[#4d6e81] bg-[#101b28] p-9 text-center hover:bg-[#192b3a]">
              <UploadCloud size={30} className="text-teal-300"/>
              <span className="text-sm font-semibold">Choose audio or video</span>
              <span className="text-xs muted">The file is copied to the local processing host.</span>
              <input type="file" className="sr-only" accept="audio/*,video/*,.mkv,.webm" disabled={upload.isPending}
                onChange={e => {const file = e.target.files?.[0]; if (file) upload.mutate({file, epoch: ++uploadEpoch.current});}}/>
              {upload.isPending && <span className="flex items-center gap-2 text-xs text-teal-300"><LoaderCircle size={14} className="animate-spin"/> Uploading…</span>}
            </label>}
            {sourceMethod === "url" && <Field title="Media URL" hint="YouTube and other public URLs supported by the installed yt-dlp downloader. No playlists.">
              <input type="url" className="control" placeholder="https://www.youtube.com/watch?v=..."
                value={source.kind === "url" ? source.value : ""}
                onChange={e => {setSource({kind: "url", value: e.target.value}); setOptions(prev => ({...prev, audio_stream: 0}));}}/>
            </Field>}
            {selectedSource && <div className="mt-4 flex items-center gap-3 rounded-lg border border-teal-800/50 bg-teal-950/20 p-3">
              <CheckCircle2 size={18} className="shrink-0 text-teal-300"/>
              <div className="min-w-0"><div className="text-[11px] font-semibold uppercase tracking-wide text-teal-300">Selected source</div>
                <div className="truncate text-xs text-slate-200">{selectedSource.value}</div></div>
            </div>}
          </section>

          <section className="panel p-6">
            <SectionTitle eyebrow="Output / Destination" title="Where should files be saved?"
              sub="Choose a folder on the Garuda processing host, not the browser's Downloads folder. Every job also keeps its full internal archive."/>
            <Field title="Host output folder" hint="Must be inside NEMOVOX_EXPORT_ROOTS (or the built-in outputs/exports root). Each run uses a unique nemovox-job directory.">
              <input className="control" type="text" value={outputFolder}
                onChange={e => setOutputFolder(e.target.value)} placeholder="/workspace/nvidia-transcribe/outputs/exports"/>
            </Field>
            {exportFolders.isError && <p role="alert" className="mt-3 text-xs text-rose-300">Output folder listing unavailable or outside approved roots.</p>}
            <div className="mt-3 flex flex-wrap gap-2">
              {exportFolders.data?.roots.map(root => <button key={root} className="btn btn-ghost !min-h-8"
                onClick={() => {setExportBrowseDir(root); setOutputFolder(root);}}><Folder size={13}/>{root}</button>)}
              {exportFolders.data?.parent && <button className="btn btn-ghost !min-h-8"
                onClick={() => setExportBrowseDir(exportFolders.data?.parent || null)}><ChevronLeft size={13}/>Up</button>}
            </div>
            {!!exportFolders.data?.directories.length && <div className="scrollbar mt-3 max-h-36 overflow-auto rounded-lg border border-[#314154] p-2">
              {exportFolders.data.directories.map(item => <button key={item.path} className="media-row"
                onClick={() => {setOutputFolder(item.path); setExportBrowseDir(item.path);}}>
                <Folder size={14}/><span className="truncate">{item.name}</span>
              </button>)}
            </div>}
            <h3 className="mb-2 mt-6 text-sm font-semibold">Save these finished files</h3>
            <p className="mb-3 text-xs muted">Only checked files are copied to your output folder. All generated artifacts remain in the internal job archive.</p>
            <div className="grid gap-2 sm:grid-cols-2">
              {availableArtifacts(task).map(item => <label key={item.id}
                className="flex items-center gap-2 rounded-lg border border-[#314154] bg-[#101925] p-3 text-xs">
                <input type="checkbox" className="h-4 w-4 accent-teal-400"
                  checked={exportSelection.includes(item.id)}
                  onChange={e => setExportSelection(prev => e.target.checked
                    ? [...prev, item.id] : prev.filter(v => v !== item.id))}/>
                <span>{item.label}</span>
              </label>)}
            </div>
            {sourceMethod === "url" && <label className="mt-3 flex items-center gap-3 rounded-lg border border-teal-700/40 p-3 text-sm">
              <input type="checkbox" className="h-4 w-4 accent-teal-400" checked={saveRemoteMedia}
                onChange={e => setSaveRemoteMedia(e.target.checked)}/>
              <span>Also save downloaded original media, even if later processing fails</span>
            </label>}
          </section>

          <section className="panel p-6">
            <SectionTitle eyebrow="02 / Objective" title="What would you like to create?" sub="The interface adjusts processing and output options to match the task."/>
            <div className="grid gap-3 md:grid-cols-3">{TASKS.map(t => <TaskCard key={t.id} task={t} active={task === t.id} onClick={() => setTask(t.id)}/>)}</div>
            <div className="mt-6 grid gap-4 sm:grid-cols-2">
              <Field title="Spoken language"><Select value={options.source_language} onChange={v => option("source_language", v)}>
                {LANGUAGES.map(([code, title]) => <option key={code} value={code}>{title}</option>)}
              </Select></Field>
              <Field title="Output language"><Select value={options.target_language} onChange={v => option("target_language", v)}>
                <option value="en">English</option>
              </Select></Field>
            </div>
          </section>
          <div className="flex justify-end">
            <button className="btn btn-primary" onClick={() => {if (!ready) setError("Select media first."); else {setError(""); setStep("configure");}}}>
              Continue to settings <ChevronRight size={16}/>
            </button>
          </div>
        </motion.div></Tabs.Content>

        <Tabs.Content value="configure" className="outline-none"><motion.div initial={{opacity: 0, y: 8}} animate={{opacity: 1, y: 0}} className="space-y-6">
          <section className="panel p-6">
            <SectionTitle eyebrow="03 / Processing" title="Tailor the workflow" sub="Only settings relevant to the selected task are shown. Defaults are optimized for personal subtitle generation."/>
            <div className="mb-5 flex flex-wrap items-center gap-2"><Pill><Film size={12}/>{source.value.split("/").pop() || "Source not selected"}</Pill>
              <Pill><Activity size={12}/>{TASKS.find(t => t.id === task)?.title}</Pill>
              <Pill>{options.source_language.toUpperCase()} → {options.target_language.toUpperCase()}</Pill>
              <Pill><Folder size={12}/>{outputFolder || "No output folder"}</Pill>
              <Pill>{selectedArtifacts(task, exportSelection).length} selected exports</Pill>
            </div>
            <div className="mb-5 rounded-lg border border-[#344c5f] bg-[#10222c] p-3 text-xs leading-5 text-slate-300" role="status">
              <p className="font-semibold text-teal-200">On-demand model resources</p>
              <p>Nemovox acquires each required model when its processing stage begins; a stopped managed service is not an error.</p>
              <p>ASR: {selectedSource?.kind === "contract" ? "Not needed for this recording contract" : (managedResources.data?.asr.state ?? (managedResources.isError ? "Readiness unavailable" : "Checking…"))}</p>
              {task !== "transcription" && <p>English review: {englishOnly || options.translation_review === "off" ? "Not required" : (managedResources.data?.translation_review.state ?? "Checking…")}</p>}
              {managedResources.data?.error && <p className="text-amber-300">Resource configuration needs attention: {managedResources.data.error}</p>}
            </div>
            <div className="grid gap-5 sm:grid-cols-2">
              <Field title="Dialogue recognition"><p className="text-sm muted">MOSS recognizes timed, speaker-attributed dialogue across the recording. Select its spoken language above.</p></Field>
              {isLocalMedia ? <Field title="Audio stream">
                {audioInfo.isPending ? <p className="text-xs muted">Inspecting audio streams in the selected file…</p>
                  : audioInfo.isError ? <p role="alert" className="text-xs text-rose-300">{(audioInfo.error as Error).message}</p>
                  : <Select value={options.audio_stream} onChange={v => option("audio_stream", Number(v))}>
                    {(audioTracks || []).map(stream => <option key={stream.index} value={stream.index}>{streamLabel(stream)}</option>)}
                  </Select>}
                <p className="mt-2 text-xs muted">Only actual FFprobe audio tracks in the selected file are selectable. These are audio-only indices, not container stream numbers.</p>
              </Field> : <Field title="Audio stream">
                <p className="text-xs leading-5 muted">
                  {selectedSource?.kind === "contract" ? "Existing transcript contract: no audio track is selected."
                    : "Remote source: audio tracks cannot be inspected until download; the first audio stream will be used."}
                </p>
              </Field>}
              {task !== "transcription" && <>
                <Field title="Primary translation engine">
                  {!englishOnly && <Select value={options.translator} onChange={v => option("translator", v as JobOptions["translator"])}>
                    <option value="specialist">Hy-MT3 + conditional PLaMo (default)</option>
                  </Select>}
                  <div className="rounded-lg border border-[#335867] bg-[#122a32] p-3 text-sm">
                    <strong className="text-teal-200">{englishOnly ? "English source · translation bypassed" : "Hy-MT3 · conditional PLaMo"}</strong>
                    <p className="mt-1 text-xs leading-5 muted">{englishOnly
                      ? "Already-English source dialogue is preserved as subtitles. No machine translation or text-model translation review is performed."
                      : "Hy-MT3 translates source occurrences; PLaMo handles eligible generation failures only. Qwen4 reviews the retained English with context."}</p>
                    {specialistLanguageInvalid && <p className="mt-2 text-xs text-amber-300">This direction is not admitted for specialist translation.</p>}
                    {!englishOnly && <p className={"mt-2 text-xs " + (mtAvailability?.configured ? "text-teal-300" : "text-amber-300")}>
                      {translationBackends.isPending ? "Checking local translation files…"
                        : translationBackends.isError ? "Unable to verify translation configuration."
                        : mtAvailability?.detail}
                    </p>}
                  </div>
                </Field>
                <Field title="English translation review"><ExplainedSelect label="English translation review"
                  value={options.translation_review} items={TRANSLATION_REVIEW}
                  onChange={v => option("translation_review", v as JobOptions["translation_review"])}/></Field>
                <Field title="Source quality"><Select value={options.source_quality ?? "auto"} onChange={v => option("source_quality", v as JobOptions["source_quality"])}>
                  <option value="auto">Automatic when configured</option><option value="off">Off</option>
                  {selectedSource?.kind !== "contract" && <option value="on">Explicit acoustic assessment</option>}
                </Select></Field>
                <Field title="Adaptive semantic assistance" hint="Let NemoVox use supported context, interpretation and pressure opportunities. Baseline disables additional automatic semantic routing; explicit advanced controls take precedence.">
                  <Select value={options.adaptive_semantics ?? "auto"} onChange={v => option("adaptive_semantics", v as JobOptions["adaptive_semantics"])}>
                    <option value="auto">Automatic when applicable</option><option value="off">Ordinary baseline</option>
                  </Select>
                </Field>
                <Field title="Adaptive review evidence"><Select value={options.review_evidence ?? "auto"} onChange={v => option("review_evidence", v as JobOptions["review_evidence"])}>
                  <option value="auto">Automatic when applicable</option><option value="off">Off</option>
                </Select></Field>
                <Field title="Evidence requests per review batch" hint="Bound acquisition; zero disables new supplementary requests.">
                  <input type="number" min={0} max={16} step={1} value={options.review_evidence_per_batch ?? 3}
                    onChange={e => option("review_evidence_per_batch", e.target.valueAsNumber)} className="w-full rounded border border-slate-600 bg-slate-900 p-2"/>
                </Field>
                <Field title="Review context"><Select value={options.review_context ?? "bilingual"} onChange={v => option("review_context", v as JobOptions["review_context"])}>
                  <option value="bilingual">Bilingual</option><option value="english">English</option>
                </Select></Field>
                {options.translation_review !== "off" && <SemanticControls draft={semanticDraft} change={setSemanticDraft}/>}
                <Field title="Advanced semantic processing" hint="Optional JSON controls for native Qwen4 review. Leave blank for the ordinary default. The server validates dependencies and effective settings.">
                  <textarea aria-label="Semantic processing configuration" rows={6}
                    className="w-full rounded-lg border border-[#344c5f] bg-[#12202d] p-3 font-mono text-xs"
                    value={semanticDraft} onChange={e => setSemanticDraft(e.target.value)}
                    placeholder={'{"interpretation":"source","hypotheses":2,"realization_use_interpretation":true}'}/>
                  <p className="mt-2 text-xs muted">Controls include interpretation, adjudication, proposal and comparison conditioning, uncertainty policy, context bounds, and per-stage reasoning budgets. Explicit advanced mechanisms retain their own dependency checks.</p>
                </Field>
                <Field title="Localization style"
                  hint={options.translation_review === "off"
                    ? "Style takes effect during English translation review. Enable a review profile to apply it; The direct translation does not use this control."
                    : "Applies to the separate English post-edit stage, not the primary translator."}>
                  <ExplainedSelect label="Localization style"
                    value={options.style} items={LOCALIZATION_STYLES}
                    onChange={v => option("style", v as JobOptions["style"])}/>
                </Field>
                <Field title="Character / terminology glossary" hint="Optional series-specific names and terms for context-aware English translation review. The source-language ASR transcript is never rewritten in Studio. No example glossary is applied automatically.">
                  <Select value={options.glossary || ""} onChange={v => option("glossary", v || null)}>
                    <option value="">No glossary (default)</option>
                    {(glossaries.data || []).map((g: Glossary) => <option value={g.path} key={g.path}>{g.name}</option>)}
                  </Select>
                  {selectedGlossary ? <div className="mt-2 max-h-56 overflow-y-auto rounded-lg border border-[#344c5f] bg-[#12202d] p-3 text-xs leading-5">
                    <p className="font-semibold text-teal-200">{selectedGlossary.name}</p>
                    {selectedGlossary.notes && <p className="mt-1 muted">{selectedGlossary.notes}</p>}
                    <p className="mt-2 text-slate-300"><strong>Characters:</strong> {selectedGlossary.characters.join(", ") || "None"}</p>
                    <p className="mt-2 text-slate-300"><strong>Terminology:</strong> {selectedGlossary.terms.join(", ") || "None"}</p>
                    <p className="mt-2 muted">Prompt hints only, not an ASR model, auto-detected series, or guaranteed text replacements.</p>
                  </div> : <p className="mt-2 text-xs muted">French and Mandarin examples are included for their own series. Leave this off for unrelated media.</p>}
                </Field>
              </>}
            </div>
          </section>
          {task === "subtitles" && <section className="panel p-6">
            <SectionTitle eyebrow="04 / Presentation" title="Subtitles that fit the scene" sub="Select a layout for ordinary video or footage with burned-in source-language subtitles."/>
            <div className="grid gap-3 sm:grid-cols-2">
              {([
                ["auto", "Automatic", "Measured ASS placement using sampled picture and caption-region evidence; unknown regions use conservative positioning."],
                ["standard", "Standard", "Classic lower subtitles, with upper lanes for overlaps."],
                ["raised_main", "Raised main", "Fixed raised lower position; not a guarantee of caption clearance."],
              ] as const).map(([value, title, desc]) => <button key={value} onClick={() => option("ass_layout", value)}
                className={"rounded-xl border p-4 text-left " + (options.ass_layout === value ? "border-teal-500 bg-[#16343b]" : "border-[#314154] bg-[#101925] hover:border-[#537085]")}>
                <div className="mb-2 flex items-center justify-between"><MonitorPlay size={21} className="text-teal-300"/>{options.ass_layout === value && <CheckCircle2 size={16} className="text-teal-300"/>}</div>
                <div className="text-sm font-bold">{title}</div><div className="mt-1 text-xs leading-5 muted">{desc}</div>
              </button>)}
            </div>
          </section>}
          {task === "subtitles" && <section className="panel p-6">
            <button onClick={() => setAdvanced(v => !v)} className="flex w-full items-center justify-between text-left">
              <div className="flex items-center gap-3"><Settings2 size={19} className="text-teal-300"/>
                <span className="text-sm font-semibold">Advanced subtitle settings</span></div>
              <ChevronRight className={"transition-transform " + (advanced ? "rotate-90" : "")} size={18}/>
            </button>
            {advanced && <div className="mt-6 grid gap-5 border-t border-[#2b3b4c] pt-6 sm:grid-cols-2">
              {task === "subtitles" && <Field title="Reading and presentation settings"><RenderControls options={options}
                change={patch => setOptions(p => ({...p,...patch}))}/></Field>}
              {task === "subtitles" && <Field title="Maximum ASS speaker lanes"><Select value={options.ass_max_lanes} onChange={v => option("ass_max_lanes", Number(v) as 2 | 3)}>
                <option value={2}>Two</option><option value={3}>Three</option>
              </Select></Field>}
            </div>}
          </section>}
          <div className="flex flex-wrap justify-between gap-3">
            <button className="btn btn-secondary" onClick={() => setStep("media")}><ChevronLeft size={16}/> Back</button>
            <button className="btn btn-primary" onClick={start}
              disabled={!ready || submit.isPending || !audioValid ||
                (selectedSource?.kind !== "contract" && options.source_language === "auto") ||
                (task !== "transcription" && specialistLanguageInvalid) ||
                (task !== "transcription" && dedicatedBackend && !englishOnly &&
                 mtAvailability?.configured !== true)}>
              {submit.isPending ? <LoaderCircle className="animate-spin" size={16}/> : <Play size={16}/>}
              {submit.isPending ? "Creating job…" : "Start processing"}
            </button>
          </div>
        </motion.div></Tabs.Content>

        <Tabs.Content value="preview" className="outline-none"><motion.div initial={{opacity: 0, y: 8}} animate={{opacity: 1, y: 0}} className="space-y-6">
          <SectionTitle eyebrow="05 / Output" title="Review your result" sub="Follow processing, play the source media, and inspect synchronized transcript or subtitle cues."/>
          {!jobId && <div className="panel flex flex-col items-center justify-center gap-4 px-6 py-20 text-center">
            <MonitorPlay size={38} className="text-teal-400"/>
            <h3 className="text-lg font-semibold">Nothing to preview yet</h3>
            <p className="max-w-md text-sm muted">Start a new task or select a recent run from the sidebar.</p>
            <button className="btn btn-primary" onClick={() => setStep("media")}>Choose media</button>
          </div>}
          {jobId && <>
            {selectedJob.isError && <div role="alert" className="panel p-5 text-rose-300">
              Could not load this job. It may have been removed or the service is unavailable.
            </div>}
            <section className="panel p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  {currentJob && <StatusIcon state={currentJob.state}/>}
                  <div><div className="text-sm font-semibold">{currentJob?.stage || "Loading job…"}</div>
                    <div className="mt-1 text-xs muted">Job {jobId.slice(0, 12)} · {currentJob?.request.task || "—"}</div></div>
                </div>
                <div className="flex items-center gap-2">
                  <Pill tone={currentJob?.state === "complete" ? "good" : currentJob?.state === "failed" ? "warning" : "neutral"}>
                    {currentJob?.state || "Loading"}
                  </Pill>
                  {(currentJob?.state === "running" || currentJob?.state === "queued") &&
                    <button onClick={() => cancel.mutate(jobId)} disabled={cancel.isPending} className="btn btn-secondary !min-h-8"><Square size={12}/> Cancel</button>}
                </div>
              </div>
              <div className="progress-track"><div className="progress-fill" style={{width: String(currentJob?.progress || 0) + "%"}}/></div>
              <div className="mt-2 flex justify-between text-xs muted"><span>{currentJob?.progress || 0}% recorded stage progress</span><span>{currentJob?.state === "complete" ? "Ready to review" : "Long-running tasks stay on the host"}</span></div>
              {currentJob?.error && <div className="mt-4 text-sm text-rose-300">{currentJob.error}</div>}
              {!!currentJob?.stage_history?.length && <div className="mt-4 rounded-xl border border-[#2c3c50] p-3">
                <p className="mb-2 text-xs font-semibold">Processing stages</p>
                <ol className="space-y-2">{currentJob.stage_history.map(event => <li key={event.id} className="flex gap-3 text-xs">
                  <span className={event.status === "complete" ? "text-teal-300" : event.status === "failed" ? "text-rose-300" : "text-slate-400"}>{event.status}</span>
                  <span className="font-semibold">{event.id === "review" ? "English review" : event.id === "render" ? "Render subtitles" :
                    event.id === "translation" ? "Primary translation" : event.id}</span>
                  {event.detail && <span className="muted">{event.detail}</span>}
                </li>)}</ol>
              </div>}
              <details className="mt-4 rounded-lg border border-[#2c3c50] bg-[#0b131d] p-3">
                <summary className="cursor-pointer text-xs font-semibold muted">Processing log (retained after completion)</summary>
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <button className="btn btn-ghost !min-h-8" onClick={() => void navigator.clipboard.writeText(
                    logs.data?.lines.filter(line => line.toLowerCase().includes(logSearch.toLowerCase())).join("\n") ?? ""
                  ).then(() => setLogCopyMessage("Visible log copied."), () => setLogCopyMessage("Clipboard unavailable."))}>Copy visible</button>
                  <button className="btn btn-ghost !min-h-8" onClick={() => void copyFullLog()}>Copy full log</button>
                  <a className="btn btn-ghost !min-h-8" href={studio.logDownload(jobId)}>Download full log</a>
                  {logCopyMessage && <span role="status" className="text-xs muted">{logCopyMessage}</span>}
                </div>
                <input className="control mt-3 !min-h-9 !text-xs" aria-label="Filter recent log lines"
                  placeholder="Search recent log lines…" value={logSearch}
                  onChange={e => setLogSearch(e.target.value)}/>
                <pre className="scrollbar mt-3 max-h-56 overflow-auto whitespace-pre-wrap text-[11px] leading-5 text-slate-400">{logs.data?.lines.filter(
                  line => line.toLowerCase().includes(logSearch.toLowerCase())
                ).join("\n") || (logSearch ? "No matching recent log lines." : "No log lines yet.")}</pre>
              </details>
            </section>
            <div className="grid gap-5 xl:grid-cols-[minmax(0,1.3fr)_minmax(320px,.7fr)]">
              <section className="panel min-w-0 overflow-hidden">
                <div className="flex items-center justify-between border-b border-[#2b3c4c] px-5 py-4">
                  <span className="text-sm font-semibold">Media preview</span>
                  <div className="flex items-center gap-2"><Pill>{assPreviewReady ? "ASS · libass" : assUrl ? "HTML text fallback" : preview.data?.kind === "subtitles" ? "SRT text cues" : preview.data?.kind === "transcript" ? "Transcript cues" : "Text preview"}</Pill><Pill><Clock3 size={12}/>{secondsLabel(currentTime)}</Pill></div>
                </div>
                {preview.data?.presentation && <div className="px-5 py-2 text-xs muted border-b border-[#2b3c4c]">
                  Layout: {preview.data.presentation.layout} · {preview.data.presentation.status.replaceAll("_", " ")}
                  {preview.data.presentation.caption_status && <> · caption evidence: {preview.data.presentation.caption_status.replaceAll("_", " ")}</>}
                  {preview.data.display_stats && <> · {preview.data.display_stats.ass_overflow_cues || 0} ASS overflow · {preview.data.display_stats.ass_placement_conflict_cues || 0} placement observations/conflicts</>}
                </div>}
                {preview.data?.adaptive_admission && <details className="px-5 py-2 text-xs muted border-b border-[#2b3c4c]">
                  <summary className="cursor-pointer">{preview.data.adaptive_admission.schedule_aware_dwell.applied} dwell allocations adjusted · {preview.data.adaptive_admission.constituent_srt_lines.applied} SRT line breaks improved</summary>
                  {Object.entries(preview.data.adaptive_admission).map(([key,result]) => <p key={key}>
                    {key.replaceAll("_"," ")}: {result.mode}, {result.state.replaceAll("_"," ")} ({result.examined} examined, {result.applied} applied{result.budget_skipped ? ", " + result.budget_skipped + " work-limited" : ""})
                  </p>)}
                </details>}
                <div className="preview-pane relative aspect-video w-full overflow-hidden">
                  {mediaState === "loading" || mediaState === "pending"
                    ? <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center" role="status">
                      <LoaderCircle size={28} className="animate-spin text-teal-400"/>
                      <div className="text-sm font-semibold text-slate-200">{mediaState === "pending" ? "Downloading remote media…" : "Loading media…"}</div>
                      <p className="max-w-md text-xs leading-5 muted">The player will load when the processing host has the source file.</p>
                    </div>
                    : canShowVideo ? <video ref={videoRef} controls playsInline preload="metadata"
                      src={"/api/jobs/" + jobId + "/media"} className="h-full w-full object-contain"
                      onTimeUpdate={e => setCurrentTime(e.currentTarget.currentTime)}
                      onError={() => setVideoError(true)}
                      aria-label="Media preview with synchronized subtitle text"/>
                    : <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center">
                      <Film size={28} className="text-slate-500"/>
                      <div className="text-sm font-semibold text-slate-200">Browser video preview unavailable</div>
                      <p className="max-w-md text-xs leading-5 muted">{mediaState === "unavailable"
                        ? "The remote source was not downloaded. Check job status and logs for details."
                        : "This container/codec cannot play natively in the browser or the job started from an existing transcript contract. Dialogue cues and exports remain available."}</p>
                    </div>}
                  {!assPreviewReady && canShowVideo && active.length > 0 && <div className="pointer-events-none absolute inset-x-3 bottom-14 flex flex-col items-center gap-1 text-center">
                    {active.map((cue, i) => <div key={String(cue.utterance_id || cue.start) + "-" + i} className="max-w-[90%] rounded-md bg-black/80 px-3 py-1.5 text-sm font-semibold text-white shadow-xl md:text-base"
                      style={{textShadow: "0 1px 3px black"}}>{cue.text}</div>)}
                  </div>}
                </div>
                <div className="border-t border-[#2a3b4b] p-4">
                  <div className="mb-2 flex items-center justify-between"><span className="text-xs font-bold text-slate-200">Saved files</span><span className="text-[11px] muted">Automatic host-side exports</span></div>
                  <p className="break-all text-xs muted">Folder: {exportsReport.data?.directory || currentJob?.request.export?.destination || "Internal job archive only"}</p>
                  <p className={"mt-2 text-xs " + (["partial", "failed"].includes(exportsReport.data?.status || "") ? "text-rose-300" : "text-teal-300")}>
                    Export status: {exportsReport.data?.status || "checking"} · {exportsReport.data?.items.filter(x => x.status === "saved" || x.status === "already_saved").length || 0} saved
                  </p>
                  {exportsReport.data?.items.map(item => <p key={item.type} className="mt-1 text-xs">
                    {item.type}: {item.status}{item.error && <span className="text-rose-300"> · {item.error}</span>}
                  </p>)}
                  {(currentJob?.plex_publish_report || currentJob?.request.export?.publish_to_plex) && <div className="mt-3 rounded-lg border border-[#304052] bg-[#0c1420] p-3">
                    <div className="flex items-center justify-between text-xs font-semibold text-slate-200">
                      <span>Plex sidecar subtitles</span>
                      <span className={["partial", "failed"].includes(currentJob?.plex_publish_report?.status || "") ? "text-rose-300" : "text-teal-300"}>
                        {currentJob?.plex_publish_report?.status || (["queued", "running"].includes(currentJob?.state || "") ? "scheduled on completion" : currentJob?.state === "complete" ? "pending" : "not run")}
                      </span>
                    </div>
                    {currentJob?.plex_publish_report?.directory && <p className="mt-1 break-all text-[11px] muted">Folder: {currentJob.plex_publish_report.directory}</p>}
                    {currentJob?.plex_publish_report?.items.map((item, idx) => <p key={(item.filename || item.format || item.type || "item") + idx} className="mt-1 text-xs">
                      {item.filename || item.format || item.type || "plex_publish"}: {item.status}{item.overwritten ? " (updated)" : ""}{item.error && <span className="text-rose-300"> · {item.error}</span>}
                    </p>)}
                  </div>}
                  <details className="mt-3 rounded-lg border border-[#304052] p-3">
                    <summary className="cursor-pointer text-xs muted">Advanced: all retained job artifacts</summary>
                    <div className="mt-3 flex flex-wrap gap-2">
                      {artifacts.data?.map(item => <a key={item.path} href={item.url} download={item.name} className="btn btn-secondary !min-h-9 !px-3"><Download size={13}/>{item.name}</a>)}
                      {!artifacts.data?.length && <span className="text-xs muted">No internal artifacts yet.</span>}
                    </div>
                  </details>
                </div>
              </section>
              <section className="panel flex min-h-[470px] min-w-0 flex-col overflow-hidden">
                <div className="border-b border-[#2a3b4b] p-4">
                  <div className="mb-3 flex items-center justify-between"><span className="text-sm font-semibold">Dialogue timeline{assPreviewReady && preview.data?.ass_cues ? " · ASS" : ""}</span><Pill>{cues.length} cues</Pill></div>
                  <input value={cueSearch} onChange={e => setCueSearch(e.target.value)} className="control !min-h-9 !py-2 !text-xs" placeholder="Search dialogue…"/>
                </div>
                <div className="scrollbar max-h-[540px] flex-1 overflow-auto">
                  {filteredCues.map((cue: Cue, i: number) => {
                    const isActive = cue.start !== null && cue.end !== null && currentTime >= cue.start && currentTime < cue.end;
                    return <button className="cue-row" data-active={isActive} key={String(cue.utterance_id || "cue") + String(i) + String(cue.start)}
                      onClick={() => {if (cue.start != null && videoRef.current) {videoRef.current.currentTime = cue.start; void videoRef.current.play().catch(() => {});}}}>
                      <div className="mb-1 flex items-center justify-between text-[11px] text-slate-500"><span>{secondsLabel(cue.start)} → {secondsLabel(cue.end)}</span><span className="text-teal-400/70">{cue.speaker || (cue.lane != null ? `Lane ${cue.lane + 1}` : "")}</span></div>
                      <div className="whitespace-pre-wrap text-sm leading-5 text-slate-200">{cue.text}</div>
                    </button>;
                  })}
                  {!filteredCues.length && <div className="p-6 text-center text-xs muted">No matching dialogue yet.</div>}
                </div>
              </section>
            </div>
            {currentJob && <ReviewPanel key={currentJob.id} job={currentJob} onJob={j => {setJobId(j.id); setStep("preview");}}/>}
            <div className="flex justify-end"><button className="btn btn-secondary" onClick={() => {setStep("media"); setJobId(null);}}>New task <ChevronRight size={15}/></button></div>
          </>}
        </motion.div></Tabs.Content>
      </main>
    </Tabs.Root>
  </div>;
}
