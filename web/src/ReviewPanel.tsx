import {useState} from "react";
import {useMutation, useQuery, useQueryClient} from "@tanstack/react-query";
import {studio, secondsLabel, type Job, type JobOptions, type RenderOptions} from "./api";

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
  </div>;
}

export function ReviewPanel({job, onJob}: {job: Job; onJob: (job: Job) => void}) {
  const [opened, setOpened] = useState(false);
  const [offset, setOffset] = useState(0);
  const [receipt, setReceipt] = useState<string>();
  const [options, setOptions] = useState<Partial<RenderOptions>>({ass_layout: job.request.options.ass_layout,
    ass_max_lanes: job.request.options.ass_max_lanes, formats: ["srt","ass"],
    max_chars: job.request.options.max_chars, max_lines: job.request.options.max_lines,
    min_display: job.request.options.min_display, max_display: job.request.options.max_display,
    target_cps: job.request.options.target_cps, ass_margin_v: job.request.options.ass_margin_v,
    ass_opaque_box: job.request.options.ass_opaque_box});
  const queryClient = useQueryClient();
  const terminal = job.state === "complete" || job.state === "failed";
  const review = useQuery({queryKey: ["review", job.id, offset, receipt], queryFn: () => studio.review(job.id, offset, receipt),
    enabled: opened && terminal, retry: false, refetchOnWindowFocus: false});
  const inventory = useQuery({queryKey: ["retention", job.id], queryFn: () => studio.retention(job.id),
    enabled: opened && terminal, retry: false});
  const rerender = useMutation({mutationFn: () => studio.rerender(job.id, review.data!.contract_sha256!, options),
    onSuccess: result => {void queryClient.invalidateQueries({queryKey:["jobs"]}); onJob(result);}});
  const page = review.data;
  if (!terminal) return null;
  return <section className="panel p-5 space-y-4">
    <button className="btn btn-secondary" onClick={() => setOpened(!opened)}>{opened ? "Hide" : "Inspect"} review and offline delivery</button>
    {opened && <>
      <p className="text-xs muted">Recorded model decisions, not independent source truth. Original job and selected English remain unchanged.</p>
      {review.isPending && <p>Loading review evidence…</p>}
      {review.isError && <p role="alert">Review evidence unavailable. <button onClick={() => {
        if (offset === 0 && !receipt) void review.refetch(); else {setOffset(0); setReceipt(undefined);}
      }}>Reload first page</button></p>}
      {page && <><p className="text-sm">Evidence: {page.state.replaceAll("_", " ")}{page.decision_count !== undefined && " · " + page.decision_count + " decisions"}</p>
        {page.items.map((item,i) => <article key={item.owner + i} className="rounded-lg border border-slate-700 p-3 space-y-2">
          <div className="text-xs font-semibold">{item.atomic ? "Atomic allocation" : "Occurrence"} · {item.owner} · {item.comparison_state}
            {item.replayed_choice && " · comparator: " + item.replayed_choice}</div>
          {item.allocation.map(row => <div key={row.id} className="grid gap-1 text-sm">
            <p className="text-xs muted">{row.id} · {row.speaker_id ?? "Unknown speaker"} · {secondsLabel(row.source_start)} – {secondsLabel(row.source_end)}</p>
            <p>Source: {row.source_text}</p><p>Primary: {row.primary ?? "Unavailable"}</p>
            <p>Proposal: {row.proposal ?? "Unavailable / not compared"}</p><p className="text-teal-200">Selected: {row.selected}</p>
            <p className="text-xs muted">{row.selection_status ?? "Status unavailable"} {row.rejection_reason ?? ""}</p>
          </div>)}
          {item.findings.map((f,j) => <p key={j} className="text-xs">{f.dimension}: {f.criterion} · {f.original} → {f.proposal} · {f.source_basis}</p>)}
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
        <p className="text-xs muted">Creates a separate job with both SRT and ASS; internal output only. No original or external file is overwritten.</p>
        <button className="btn btn-primary" disabled={rerender.isPending || Object.values(options).some(v => typeof v === "number" && !Number.isFinite(v))}
          onClick={() => rerender.mutate()}>Queue offline rerender</button>
        {rerender.isError && <p role="alert">{rerender.error.message}</p>}
      </div>}
      {inventory.data && <div className="text-xs"><h3 className="font-semibold">Generated subtitle inventory (read-only)</h3>
        {inventory.data.items.map(item => <p key={item.path}>{item.path} · {item.bytes} bytes</p>)}
        <p className="muted">Automatic deletion is off. No deletion is authorized.</p></div>}
    </>}
  </section>;
}
