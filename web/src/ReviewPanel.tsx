import {useState} from "react";
import {useMutation, useQuery, useQueryClient} from "@tanstack/react-query";
import {studio, secondsLabel, type Job, type JobOptions, type RenderOptions, type ExportArtifactType, type ReviewItem} from "./api";

function MechanismOverride({label, value, change}: {
  label: string; value: unknown; change: (value: boolean | null) => void;
}) {
  return <label className="block text-xs">{label}
    <select className="w-full rounded border border-slate-600 bg-slate-900 p-2"
      value={value === true ? "request" : value === false ? "off" : "auto"}
      onChange={e => change(e.target.value === "auto" ? null : e.target.value === "request")}>
      <option value="auto">Automatic</option>
      <option value="off">Off</option>
      <option value="request">Request when admissible</option>
    </select>
  </label>;
}

export function RenderControls({options, change}: {
  options: Partial<RenderOptions>; change: (patch: Partial<RenderOptions>) => void;
}) {
  const fields = [
    ["max_chars", "Characters per line", 42, 16, 100, 1],
    ["max_lines", "Lines", 2, 1, 4, 1],
    ["min_display", "Minimum dwell (s)", 1.2, .2, 10, .1],
    ["max_display", "Maximum dwell (s)", 6.5, .2, 20, .1],
    ["target_cps", "Target characters/s", 18, 8, 40, 1],
    ["ass_margin_v", "Raised ASS margin", 150, 0, 540, 1],
  ] as const;
  return <div className="grid grid-cols-2 gap-3">
    {fields.map(([key,label,initial,min,max,step]) => <label className="text-xs" key={key}>
      {label}<input className="w-full rounded border border-slate-600 bg-slate-900 p-2"
        type="number" min={min} max={max} step={step} value={Number.isNaN(options[key]) ? "" : options[key] ?? initial}
        onChange={e => change({[key]: e.target.valueAsNumber})}/></label>)}
    <label className="text-xs"><input type="checkbox" checked={options.ass_opaque_box ?? false}
      onChange={e => change({ass_opaque_box: e.target.checked})}/> Opaque ASS background</label>
    <p className="col-span-2 text-xs muted">Reading dwell and English SRT line breaks are adjusted automatically when a safe improvement is available.</p>
    <details className="col-span-2 space-y-2 text-xs">
      <summary className="cursor-pointer muted">Advanced mechanism overrides</summary>
      <MechanismOverride label="Schedule-aware dwell" value={options.schedule_aware_dwell}
        change={value => change({schedule_aware_dwell:value})}/>
      <MechanismOverride label="Protected SRT line breaks" value={options.constituent_srt_lines}
        change={value => change({constituent_srt_lines:value})}/>
    </details>
  </div>;
}

// Keep the comparator choice separate from the final guarded delivery.
export function ReviewAlternativeDetails({item}: {item: ReviewItem}) {
  const set = item.alternative_set;
  const selection = item.alternative_selection;
  if (!set || !selection) return null;
  return <details className="space-y-2 text-xs rounded border border-slate-700 p-2">
    <summary className="cursor-pointer">Compared alternatives ({set.alternatives.length}) · {selection.disposition.replaceAll("_", " ")}</summary>
    <p className="muted">Comparator choice: {selection.selected_alternative_id}. Final guarded delivery is shown above; these are recorded model assessments, not independent truth.</p>
    {set.alternatives.map(alt => <div key={alt.id} className="space-y-1 border-t border-slate-700 pt-1">
      <p className="font-semibold">{alt.id} · {alt.origins.map(o => o.role).join(" / ")}{alt.id === selection.selected_alternative_id ? " · comparator choice" : ""}</p>
      {alt.allocation.map(row => <p key={row.id}>{row.id}: {row.english}</p>)}
      {!!alt.support.flatMap(s => s.caption_evidence_ids).length && <p className="muted">Candidate caption citations: {alt.support.flatMap(s => s.caption_evidence_ids).join(", ")}</p>}
      {(item.alternative_findings ?? []).map((finding,i) => {
        const assessment = finding.assessments[alt.id];
        if (!assessment) return null;
        return <div key={i}>
          <p>{finding.criterion} ({finding.materiality}): {assessment.status} · {assessment.basis}</p>
          {assessment.spans.map((span,j) => <p key={j} className="muted">{span.id}: “{span.quote}”</p>)}
          <p className="muted">Source basis: {finding.source_basis}</p>
        </div>;
      })}
    </div>)}
    <p className="break-all muted">Set receipt: {set.set_sha256}</p>
  </details>;
}

export function ReviewPanel({job, onJob}: {job: Job; onJob: (job: Job) => void}) {
  const [opened, setOpened] = useState(false);
  const [exportFolder, setExportFolder] = useState("");
  const [exportSelected, setExportSelected] = useState<("srt" | "ass")[]>([]);
  const [offset, setOffset] = useState(0);
  const [receipt, setReceipt] = useState<string>();
  const [options, setOptions] = useState<Partial<RenderOptions>>({ass_layout: job.request.options.ass_layout,
    ass_max_lanes: job.request.options.ass_max_lanes, formats: ["srt","ass"],
    max_chars: job.request.options.max_chars, max_lines: job.request.options.max_lines,
    min_display: job.request.options.min_display, max_display: job.request.options.max_display,
    target_cps: job.request.options.target_cps, ass_margin_v: job.request.options.ass_margin_v,
    ass_opaque_box: job.request.options.ass_opaque_box});
  // A new render uses the current automatic policy, not historical switches.
  // The retained selected-English snapshot itself is immutable.
  const queryClient = useQueryClient();
  const inspectable = job.state === "complete" || job.state === "failed";
  const terminal = inspectable || job.state === "cancelled" || job.state === "interrupted";
  const review = useQuery({queryKey: ["review", job.id, offset, receipt], queryFn: () => studio.review(job.id, offset, receipt),
    enabled: opened && inspectable, retry: false, refetchOnWindowFocus: false});
  const inventory = useQuery({queryKey: ["retention", job.id], queryFn: () => studio.retention(job.id),
    enabled: opened && terminal, retry: false});
  const destinations = useQuery({queryKey:["offline-export-directories"],queryFn:() => studio.exportDirectories(),
    enabled:opened && job.state === "complete",retry:false});
  const chosenExports: ExportArtifactType[] = exportSelected.filter(f => options.formats?.includes(f));
  const rerender = useMutation({mutationFn: () => studio.rerender(job.id, review.data!.contract_sha256!, options,
    chosenExports.length ? {destination:exportFolder.trim(),artifacts:chosenExports,save_remote_media:false} : undefined),
    onSuccess: result => {void queryClient.invalidateQueries({queryKey:["jobs"]}); onJob(result);}});
  const page = review.data;
  if (!terminal) return null;
  return <section className="panel p-5 space-y-4">
    <button className="btn btn-secondary" onClick={() => setOpened(!opened)}>{opened ? "Hide" : "Inspect"} review and offline delivery</button>
    {opened && <>
      <p className="text-xs muted">Recorded model decisions, not independent source truth. Original job and selected English remain unchanged.</p>
      {inspectable && review.isPending && <p>Loading review evidence…</p>}
      {review.isError && <p role="alert">Review evidence unavailable. <button onClick={() => {
        if (offset === 0 && !receipt) void review.refetch(); else {setOffset(0); setReceipt(undefined);}
      }}>Reload first page</button></p>}
      {page && <><p className="text-sm">Evidence: {page.state.replaceAll("_", " ")}{page.decision_count !== undefined && " · " + page.decision_count + " decisions"}</p>
        {!!page.advisory_gap_candidates?.length && <div className="rounded-lg border border-slate-700 p-3 space-y-1 text-sm">
          <h3 className="font-semibold">Uncovered caption investigation points</h3>
          <p className="text-xs muted">Observed caption at a requested frame seek outside known timed dialogue. Speech unverified; no source or subtitle changes.</p>
          {page.advisory_gap_candidates.map(gap => <p key={gap.observation_sha256 + ":" + gap.frame_sha256 + ":" + gap.requested_seek_s}>{secondsLabel(gap.requested_seek_s)} · {gap.literal_text}</p>)}
        </div>}
        {page.items.map((item,i) => <article key={item.owner + i} className="rounded-lg border border-slate-700 p-3 space-y-2">
          <div className="text-xs font-semibold">{item.atomic ? "Atomic allocation" : "Occurrence"} · {item.owner} · {item.comparison_state}
            {item.replayed_choice && " · comparator: " + item.replayed_choice}</div>
          {item.allocation.map(row => <div key={row.id} className="grid gap-1 text-sm">
            <p className="text-xs muted">{row.id} · {row.speaker_id ?? "Unknown speaker"} · {secondsLabel(row.source_start)} – {secondsLabel(row.source_end)}</p>
            <p>Source: {row.source_text}</p><p>Primary: {row.primary ?? "Unavailable"}</p>
            <p>{item.alternative_set ? "Comparator candidate" : item.comparison_state === "compared" ? "Proposal" : "Retained proposal (not comparator-validated)"}: {row.proposal ?? "Unavailable"}</p><p className="text-teal-200">Selected: {row.selected}</p>
            <p className="text-xs muted">{row.selection_status ?? "Status unavailable"} {row.rejection_reason ?? ""}</p>
          </div>)}
          <ReviewAlternativeDetails item={item}/>
          {item.selection_authority && <p className="text-xs muted">Comparison authority: {item.selection_authority.replaceAll("_", " ")}</p>}
          {item.allocation_adequacy && <div className="text-xs space-y-1">
            <p>Recorded complete-allocation assessment (not independent truth)</p>
            {(["original","proposal"] as const).map(k => <p key={k}>{k}: {item.allocation_adequacy![k].status} · {item.allocation_adequacy![k].basis}</p>)}
          </div>}
          {item.physical_assessment && <p className="text-xs muted">Isolated protected physical gain: {item.physical_assessment.protected_gain ? "yes" : "not established"} · final selection shown above.</p>}
          {!item.alternative_set && item.findings.map((f,j) => <p key={j} className="text-xs">{f.dimension}{f.materiality ? " (" + f.materiality + ")" : ""}: {f.criterion} · {f.original} → {f.proposal} · {f.source_basis}</p>)}
          {item.reason && <p className="text-xs muted">Recorded comparator explanation: {item.reason}</p>}
          {item.request_sha256 && <p className="text-xs break-all muted">Request receipt: {item.request_sha256}</p>}
        </article>)}
        <div className="flex gap-2">
          {offset > 0 && <button className="btn btn-secondary" onClick={() => {setOffset(0); setReceipt(undefined);}}>First page</button>}
          {page.next_offset !== null && <button className="btn btn-secondary" onClick={() => {setReceipt(page.receipt ?? undefined); setOffset(page.next_offset!);}}>Next allocations</button>}
        </div>
      </>}
      {job.state === "complete" && page?.contract_sha256 && <div className="space-y-3">
        <h3 className="font-semibold">Render a new copy without models</h3>
        <RenderControls options={options} change={patch => setOptions(prev => ({...prev,...patch}))}/>
        <label className="text-xs">ASS layout <select className="bg-slate-900" value={options.ass_layout}
          onChange={e => setOptions(p => ({...p, ass_layout:e.target.value as JobOptions["ass_layout"]}))}>
          <option value="auto">Measured automatic</option><option value="standard">Standard</option><option value="raised_main">Raised</option></select></label>
        <label className="text-xs">ASS speaker lanes <select className="bg-slate-900" value={options.ass_max_lanes}
          onChange={e => setOptions(p => ({...p, ass_max_lanes:Number(e.target.value) as 2 | 3}))}><option value={2}>2</option><option value={3}>3</option></select></label>
        <div className="flex gap-3 text-xs">{(["srt","ass"] as const).map(fmt => <label key={fmt}>
          <input type="checkbox" checked={options.formats?.includes(fmt) ?? false}
            onChange={e => setOptions(p => ({...p, formats:e.target.checked ? [...(p.formats ?? []),fmt] :
              (p.formats ?? []).filter(f => f !== fmt)}))}/> Render {fmt.toUpperCase()}</label>)}</div>
        <div className="space-y-2 text-xs">
          <label>Optional explicit export directory <input className="w-full rounded border border-slate-600 bg-slate-900 p-2"
            value={exportFolder} placeholder="Internal output only" onChange={e=>setExportFolder(e.target.value)}/></label>
          {destinations.data && <p className="muted">Admitted roots: {destinations.data.roots.join(", ")}</p>}
          {(options.formats ?? []).map(fmt => <label className="block" key={fmt}>
            <input type="checkbox" checked={exportSelected.includes(fmt)}
              onChange={e=>setExportSelected(p=>e.target.checked?[...p,fmt]:p.filter(f=>f!==fmt))}/> Export {fmt.toUpperCase()}</label>)}
        </div>
        <p className="text-xs muted">Creates a separate job; no original or external file is overwritten. No automatic export.</p>
        <button className="btn btn-primary" disabled={rerender.isPending || !options.formats?.length ||
          (chosenExports.length > 0 && !exportFolder.trim()) || Object.values(options).some(v => typeof v === "number" && !Number.isFinite(v))}
          onClick={() => rerender.mutate()}>Queue offline rerender</button>
        {rerender.isError && <p role="alert">{rerender.error.message}</p>}
      </div>}
      {inventory.data && <div className="text-xs"><h3 className="font-semibold">Generated subtitle inventory (read-only)</h3>
        {inventory.data.items.map(item => <p key={item.path}>{item.path} · {item.bytes} bytes</p>)}
        <p className="muted">Automatic deletion is off. No deletion is authorized.</p></div>}
    </>}
  </section>;
}

// Structured controls edit the same semantic JSON document used by the
// advanced editor. Server validation remains the only dependency authority.
export function SemanticControls({draft, change}: {draft:string; change:(draft:string)=>void}) {
  let config: Record<string, unknown> = {};
  try {
    if (draft.trim()) {
      const value: unknown = JSON.parse(draft);
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error();
      config = value as Record<string, unknown>;
    }
  } catch {
    return <p className="text-xs text-rose-300">Fix the advanced JSON before changing typed semantic controls.</p>;
  }
  const set = (key:string,value:unknown) => change(JSON.stringify({...config,[key]:value},null,2));
  const fields = [
    ["interpretation","Source interpretation",["off","source"]],
    ["adjudication","Adjudication",["off","source_supported"]],
    ["proposal_source_projection","Proposal source projection",["standard","mask_targets","source_only"]],
    ["meaning_policy","Meaning policy",["standard","meaning_contrast"]],
    ["uncertainty_policy","Uncertainty policy",["advisory","preserve_primary_on_unresolved"]],
  ] as const;
  return <div className="space-y-2 text-xs">
    <p className="muted">Optional native semantic controls. Unchanged settings retain the ordinary defaults. Dependencies are validated by the server.</p>
    {fields.map(([key,label,values])=><label className="block" key={key}>{label}
      <select className="w-full rounded border border-slate-600 bg-slate-900 p-2"
        value={String(config[key] ?? values[0])} onChange={e=>set(key,e.target.value)}>
        {values.map(value=><option key={value} value={value}>{value.replaceAll("_"," ")}</option>)}
      </select></label>)}
    <details className="space-y-2">
      <summary className="cursor-pointer muted">Caption advisory override</summary>
      <MechanismOverride label="Uncovered caption points (speech unverified; no extra acquisition)"
        value={config.advisory_gap_nomination} change={value=>set("advisory_gap_nomination",value)}/>
    </details>
    <label className="block"><input type="checkbox" checked={config.primary_pressure_conditioning === true} onChange={e=>set("primary_pressure_conditioning",e.target.checked)}/> Primary physical display budget (requires practical selection and both formats, with dwell not disabled; may occasionally worsen reading speed)</label>
    <button className="btn btn-secondary" onClick={()=>change("")}>Clear optional semantic overrides</button>
  </div>;
}
