# Issue #97 — Package A, Slice 1: offline causal diagnosis and frozen evaluation

Authority: #97 A1 plus offline preparation of A3 and the prospective A2/A3 comparison design; parent #96 and current AGENTS.md. Implementation baseline 3ad948410d042d87423e310bc44c9b76c47388b5, tree fba620887c7a91af2003dc61b9ade133bd0d142c. Main exact-head push Verify 49423377268 passed. No prior #97 implementation or PR. The accepted PARTIAL Frostwork audit is the diagnostic anchor, not an accepted new source or current producing identity. Previous #90/#91/#93/C2/C2R/CSU outcomes stand.

## Scope and decision boundary

Complete one host-offline campaign: authenticate and replay retained evidence, classify F01/F02 and protected controls, inventory actual physical pressure and primary-preview eligibility, exercise scheduling-only counterfactual on fixed selected English, freeze authored/independent natural controls and return the causal evidence needed for Central to implement A2/A3. Do not execute model inference, ASR, MT, supplementary acquisition, new media processing, new generation, or any production change. Central has already inspected canonical replay and render validators, comparator findings policy, pressure admission and pipeline binding. Current findings policy explicitly asks for every consequential contrast, includes unsupported specificity, and treats reason as non-authoritative. evaluate_findings selects proposal iff a consequential status changes to supported and no consequential status change ends in deficient or uncertain (any changed non-supported status counts as a regression), treating missing materiality as consequential and equal deficiencies/uncertainties as non-veto for independent repair. F01 is NOT proof of reducer inconsistency. Do not alter it or parse prose. Diagnose request exposure before changing elicitation. No production source/test/schema change is staged because selection of the intervention depends on actual private request/effective occurrence/alternative evidence; Central owns subsequent full source/consumer inspection and implementation. No separate PR for this diagnostic. A2, remaining A3, and A4 should be consolidated on this branch as soon as supported.

ASSURANCE=standard with strict provenance/privacy/ownership and zero-new-inference gates.
LOCAL_AGENT_HARNESS=codex (Antigravity interchangeable under standing contract)
LOCAL_AGENT_PRIMARY=build (authorized preparation, scratch and evidence publication; not native OpenCode role)
REPO_ID=fvanevski/nemovox
BRANCH=issue/97
PR=none
LAUNCH_WORKDIR=/workspace/nvidia-transcribe
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (only semantics-preserving execution/scratch or diagnostic-document normalization; no production/test/criterion edits)
SOURCE_REMOTE_UPDATE=forbidden
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=forbidden except one evidence-only branch commit
EVIDENCE_ROOT=.handoff/issue-97/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
INDEPENDENT_PR_REVIEW=forbidden (Central-owned)
GPU/INFERENCE=forbidden
DEPLOY/PROMOTION/MERGE/CLOSE/PR_CREATION=forbidden

The operator's delivery of the kickoff and this exact contract authorizes every declared task and effect. No further approval for routine preparation, isolated scratch, read-only original evidence, bounded mechanical command/config/path remediation, or the evidence-only push. You may iterate to finish the campaign, fix routine tooling/permission/path issues within actual permissions, and continue independent work on a typed blocker. No changing production code, tests or expected grades, public behavior, schema, dependency versions/lockfiles, global harness or service settings, source authority, runtime semantics or acceptance standards. Never weaken guards, assertions, privacy, evidence or cost bounds. No unrelated cleanup, no native requests, no credential exposure, no production data writes, no user-data deletion, no stop/evict/restart of resident GPU services, no changing /workspace/pyannote. Escalate actual semantic ambiguity requiring design, source/ref drift, unsafe writes, outside-scope mutations, permission conflicts or secrets; preserve other admissible work. The local agent may adapt command syntax mechanically, not design a comparator/prompt, policy, fixture expected answer, or new selector. Record all deviations with diff/reason. Source remote writes forbidden for this offline phase; only packet files may be committed. No guard bypass; use actual harness/native permission. Honor current RTK route; raw evidence via native Git/commands or supported RTK passthrough only if live route requires; record requested/effective shapes. Serena for exact semantic symbols, GitNexus only graph questions on a fresh index, Probe supplemental, native source/Git authoritative. No new indexing/service or unrelated memory campaign.

## T1 — admission and frozen private inputs

Work from the operator-established launch path. Verify remote owner/repository without exposing any credential-bearing URL, actual harness/route, branch and current exact start passed in kickoff (STAGED_SHA, STAGED_TREE, INSTRUCTION_BLOB). Use separate literal Git calls at /workspace/nvidia-transcribe, not a pull/reset/switch of owner checkout:
    git status --short
    git fetch --no-tags origin refs/heads/issue/97
    git rev-parse FETCH_HEAD
    git cat-file -t "$STAGED_SHA"
    git rev-parse "$STAGED_SHA^{tree}"
    git rev-parse "$STAGED_SHA:.handoff/issue-97/slice-1.md"
    git ls-remote --exit-code origin refs/heads/issue/97
Require fetched/remote commit, tree, blob exactly match kickoff before acting. Read the staged instruction in full. Run in a fresh scratch root; shell variables shown are explicit host-bound bindings; repeat bindings in fresh tool shells. Use bash with scoped options, not persistent operator shell. No env file needed; do not source model or credential env. Never use system Python or implicit editable source for imports.
    umask 077
    SCRATCH_ROOT=$(mktemp -d /workspace/nemovox-97-a1.XXXXXXXX)
    mkdir "$SCRATCH_ROOT/private"
    mkdir "$SCRATCH_ROOT/private/logs"
    git worktree add --detach "$SCRATCH_ROOT/worktree" "$STAGED_SHA"
    OWNER_REPO=/workspace/nvidia-transcribe
    TARGET_WORKTREE="$SCRATCH_ROOT/worktree"
    PY="$OWNER_REPO/.venv/bin/python"
    test -x "$PY"
    export TMPDIR="$SCRATCH_ROOT/private"
    export PYTHONDONTWRITEBYTECODE=1
In tool workdir TARGET_WORKTREE:
    git rev-parse HEAD
    git status --short
    PYTHONPATH=src:. "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.evaluate_semantic_review as e, scripts.semantic_evidence as f; root=Path.cwd().resolve(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(root/"src"); assert Path(e.__file__).resolve().is_relative_to(root/"scripts"); assert Path(f.__file__).resolve().is_relative_to(root/"scripts"); print("candidate imports verified")'
Record exact identities and actual interpreter, Python version and no-change source tree. Original evidence path and job ID supplied privately by kickoff. Do not publish either path, media name, dialogue, raw request/response, reasoning, references or original owner IDs. The accepted audit archive must be 419022 bytes, SHA256 7099cc109c5198e520166c8172aa8a52cfb8e061c0d178bce73eb2d092b56a9c; accepted manifest SHA256 8dbc8afd89f9bc607a029079b9d0634d37cc4aff51bc2105a41e5309ad1f8ea8; 25 regular members, 24 committed payloads. Check before reading payloads:
    stat -c '%s %a' "$AUDIT_ARCHIVE"
    sha256sum "$AUDIT_ARCHIVE"
    tar -tzf "$AUDIT_ARCHIVE"
Inspect archive using Python tarfile read-only (never extract arbitrary paths or follow links): require normalized unique regular members, no path traversal, verify manifest exact bytes and every listed size/hash against archive members, inventory missing/extra. Use archive commitments as authoritative; don't invent member names/schema. Recover original translated.contract.json, translation-review.checkpoint.json, translation.checkpoint.json, subtitles.metadata.json, actual physical ASS/SRT and presentation.observations.json from original retained job/export or archive; verify against archive's actual original-input commitments and recorded output identities. Current producer source of historical job is UNVERIFIED; current replay is compatibility only. Copy only admitted bytes to private scratch and retain originals unchanged. If a required input is absent/unbound, return typed criterion BLOCKED, recover only existing evidence, never reconstruct by rerunning native work. Distinguish original canonical source from effective interpreted occurrence and diagnostic reference. No independent acoustic claim. Set CONTRACT, CHECKPOINT, MT_CHECKPOINT, METADATA, SRT, ASS, OBSERVATIONS to authenticated private paths and C_SHA, R_SHA, M_SHA, META_SHA, SRT_SHA, ASS_SHA, OBS_SHA to independently verified digest strings; optional MT/presentation missingness explicitly recorded. Before/after hash actual retained input files. Preserve original source/MT, checkpoints, exports and owner checkout; report no change. No broad scan or model asset downloads. 
Done: admitted remote/worktree/producer inputs and private immutable archive evidence; historical provenance remains unknown.

## T2 — canonical comparison and physical replay (zero inference)

Existing producer: scripts/evaluate_semantic_review.py export-foundation calls semantic_evidence.export_foundation; exact source and selected units, deferred review, complete ownership, record/request digests, request projection, selected allocation, MT checkpoint and emitted physical validation are enforced. The source files inspected centrally include review_projection.py 52b8a00f476959e4d6e21eb820bcb755d4ed4841, review_execution.py ef5772912ba561f950fe6b417e2cb2e8b668b874, delivery_validation.py d4d9afe7473588b30b19d8b4ca6038649900d655, connected_units.py bc857013d8bf1cab91e40877c1857ace49e64e75. The exporter writes originals and blinded cases only to a new private directory outside Git. Use actual source (no code edits/monkeypatches of authority); the following literal command is the normal complete-input route, candidate-root workdir:
    FOUNDATION="$SCRATCH_ROOT/private/foundation"
    PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review export-foundation --source-root "$TARGET_WORKTREE" --expected-commit "$STAGED_SHA" --contract "$CONTRACT" --contract-sha256 "$C_SHA" --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$R_SHA" --mt-checkpoint "$MT_CHECKPOINT" --mt-checkpoint-sha256 "$M_SHA" --metadata "$METADATA" --metadata-sha256 "$META_SHA" --srt "$SRT" --srt-sha256 "$SRT_SHA" --ass "$ASS" --ass-sha256 "$ASS_SHA" --output "$FOUNDATION"
    PYTHONPATH=src:. "$PY" -m scripts.evaluate_semantic_review verify-foundation --bundle "$FOUNDATION"
Use the authenticated pre-overlay contract for comparator attribution (the native exporter rejects applied validation overlay); if actual emitted output used a distinct post-overlay contract, bind and validate that physical contract separately, never pair incompatible artifacts or infer historical selection. Use paired omission of optional MT flags only if original MT checkpoint missing, mark MT receipt criterion BLOCKED; don't omit either required physical format to manufacture full PASS. Record real producer exits/logs to private logs (if command fails retain log, fix only invocation; no repeated equivalent failure). No credentials or env sourcing, no production CLI or worker, no run/replay-supplement/qualification inference route. Existing exporter is read-only offline; record actual commands, no native start/done requests or model acquisition and no writes to original job/checkpoints. Retain no inferred history from current code.

Inspect actual decision-evidence.json fields comparison.decisions[].allocation, findings, reason, replayed_choice, request_sha256, response_sha256, batch_key, context_exposure if present; original-review-checkpoint.json records[batch_key].record.requests[request_sha256] messages/schema/response/diagnostics; actual contract row bindings and effective/native source lineage. Map private prior F01/F02 case IDs from the audit by exact owner/request/occurrences, not by nearest text. Retain complete ordered allocation incl context-only vs owned rows; actual proposition and ambiguity; blinded A/B source-relative grades BEFORE looking at findings/reason where possible; exposed prior grades are regression evidence only. For F01, independently distinguish missing participant finding, wrong statuses/materiality, absent request evidence, unsupported generation, deterministic reducer inconsistency, and legitimate ambiguity. For F02 do not assume source establishes subject/speech-act/modality. For protected controls reconstruct positive repairs, retention, same-sense continuity, legitimate condensation, no-op, and material veto from already retained audit (do not regrade entire episode; keep all prior 24 as regression context). Record first demonstrated failure per case, competing explanations, uncertainty, whether actual effective request exposed the evidence needed, original/replayed/selected outcomes, and proposed *evidence question* for Central; do not choose implementation or infer intent. F03/F04 acoustic issues out of scope. Check 211 groups / 24 sample / 21 determinate grades per axis from audit; note denominators honestly. If replay choice matches structured findings but reason mentions omitted concern, record comparator-elicitation gap, not reducer bug or reason authority. Preserve both adequate alternatives and both-inadequate possibilities; no literal-fidelity standard.
Done: exact replayed owner evidence with independently inspectable original inputs, causal disposition for F01/F02 and positive/protected controls, or criterion-specific uncertainty/blocker.

## T3 — actual pressure inventory and scheduling-only comparison

Read actual render metadata render_config, episode_stem, target_language and presentation.observations_sha256; verify retained observations match if present; do not substitute defaults or reconstruct config from memory. Canonical delivery_validation.render_inventory already matches actual SRT/ASS text, durations, lanes/style, placement, ownership, suppression and text conservation; logical placement not pixels. From verified foundation report render.formats.{ass,srt}.lineage take displayed groups by display_event_id, sort by (display_interval[0], display_event_id) as canonical validator; join to each actual emitted event in order only after reconciliation. Use actual physical timestamps and char counts, not unrounded metadata interval. Exact metrics helper from scripts.evaluate_display_schedule: events(Path,fmt), metrics(rows,fmt), seconds(timestamp) returns milliseconds. For each event retain privately event_id, all owner IDs, time stamps, char count, CPS, lane/position, conflict flags, suppressed/overflow status and neighboring active events. Compute nearest-rank p90/p95, max, above 20/22/25 counts, simultaneous and same-lane conflicts separately per format. Keep rows with severe rate >25 CPS (diagnostic not universal target); distinguish selected final geometry vs primary-preview geometry. Compare audit 307 emitted each format, 314 occurrences, ASS 16 / SRT 21 above 25, max 46.81 as regression anchors; actual measured divergence is a finding, not permission to change count. Use existing metrics canonical escaped-text convention; report any char normalization distinction. Execute this literal diagnostic projection from candidate root against independently authenticated actual physical input bytes; it does not depend on successful comparator replay, and never synthesizes a physical event:
    PYTHONPATH=src:. "$PY" - "$CONTRACT" "$METADATA" "$SRT" "$ASS" "$SCRATCH_ROOT/private/physical-inventory.json" <<'PY'
    import hashlib, json, math, sys
    from pathlib import Path
    from nvidia_transcribe.delivery_validation import physical_events, render_inventory
    from scripts.evaluate_display_schedule import events, metrics, seconds
    cpath, mpath, spath, apath, out = map(Path, sys.argv[1:])
    cb = cpath.read_bytes()
    contract, metadata = json.loads(cb), json.loads(mpath.read_bytes())
    paths = {"srt": spath, "ass": apath}
    files = {fmt: p.read_bytes() for fmt, p in paths.items()}
    reconciled = render_inventory(contract, metadata, files, contract_sha256=hashlib.sha256(cb).hexdigest())
    report = {"scope": "physical-event reconciliation; private owner and geometry records", "contract_sha256": hashlib.sha256(cb).hexdigest(), "formats": {}}
    for fmt, p in paths.items():
        native = reconciled["formats"][fmt]
        if native["state"] != "physical_events_reconciled":
            raise ValueError("Missing physical reconciliation: " + fmt)
        grouped = {}
        for line in native["lineage"]:
            grouped.setdefault(line["display_event_id"], []).append(line)
        owned = sorted(((eid, lines) for eid, lines in grouped.items() if lines[0]["disposition"] == "displayed"), key=lambda pair: (pair[1][0]["display_interval"][0], pair[0]))
        raw, canonical = events(p, fmt), physical_events(files[fmt], fmt)
        if not (len(raw) == len(canonical) == len(owned) == native["event_count"]):
            raise ValueError("Physical event inventory mismatch: " + fmt)
        projected = []
        for (eid, lines), (start, end, style, chars), actual in zip(owned, raw, canonical, strict=True):
            if (start, end) != (seconds(actual[0]), seconds(actual[1])) or end <= start:
                raise ValueError("Physical timestamp mismatch: " + fmt)
            projected.append({"event_id": eid, "start_ms": start, "end_ms": end, "characters": chars, "cps": 1000 * chars / (end-start), "style": style, "physical_lane": actual[2], "position": actual[5], "owner_ids": lines[0]["display_occurrence_ids"], "lineage": lines})
        for item in projected:
            item["active_neighbor_event_ids"] = [other["event_id"] for other in projected if other["event_id"] != item["event_id"] and other["start_ms"] < item["end_ms"] and item["start_ms"] < other["end_ms"]]
        values = sorted(item["cps"] for item in projected)
        def nearest_rank(q):
            return values[math.ceil(q*len(values))-1] if values else None
        report["formats"][fmt] = {"sha256": native["sha256"], "metrics": metrics(raw, fmt), "p90_cps": nearest_rank(.9), "p95_cps": nearest_rank(.95), "events": projected, "nonemitted_lineage": [line for line in native["lineage"] if line["disposition"] != "displayed"]}
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    PY
If physical contract differs from comparator pre-overlay contract, substitute only the separately admitted actual render contract and record both exact hashes. Keep the complete projection private. No replacement of failed reconciliation with approximate owner inference.

For fixed selected-English renderer control, create private render-config.json from original metadata["render_config"], and no-dwell-config.json differing only schedule_aware_dwell=false using this exact command:
    PYTHONPATH=src:. "$PY" - "$METADATA" "$SCRATCH_ROOT/private" <<'PY'
    import json, sys
    from pathlib import Path
    from nvidia_transcribe.subtitles import SubtitleConfig
    m = json.loads(Path(sys.argv[1]).read_bytes())
    cfg = m["render_config"]
    if not isinstance(cfg, dict) or m.get("target_language") != "en":
        raise ValueError("Expected authenticated English render config")
    other = dict(cfg, schedule_aware_dwell=False)
    for name, value in (("render-config.json", cfg), ("no-dwell-config.json", other)):
        SubtitleConfig(**value)
        with (Path(sys.argv[2])/name).open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, allow_nan=False)
    PY
Use actual retained physical contract for both render arms; if different from comparator contract, bind separately. No other changes. If presentation observations are recorded, require authenticated bytes and pass --observations; if absent by actual historical policy omit the flag and explicitly record; missing expected observations blocks equivalent replay. Target must be English, both formats, original stem. Reuse candidate-root and private output leaves (must be absent; producer creates leaf):
    PYTHONPATH=src:. "$PY" -m scripts.evaluate_display_schedule --contract "$CONTRACT" --config "$SCRATCH_ROOT/private/render-config.json" --observations "$OBSERVATIONS" --repo "$TARGET_WORKTREE" --output "$SCRATCH_ROOT/private/selected-replay" --episode-stem "$EPISODE_STEM"
    PYTHONPATH=src:. "$PY" -m scripts.evaluate_display_schedule --contract "$CONTRACT" --config "$SCRATCH_ROOT/private/no-dwell-config.json" --observations "$OBSERVATIONS" --repo "$TARGET_WORKTREE" --output "$SCRATCH_ROOT/private/no-dwell" --episode-stem "$EPISODE_STEM"
For proved absent observations omit exactly that option pair. Capture both native exits and metrics.json, private-lineage.json, emitted files. Compare current replay to original bytes and canonical parsed geometry first; if not equivalent label current-only counterfactual and explain differences; never label as original cause. Use all emitted rows, per-owner allocation and neighbors; preserve M13 guarded benefit 29.51 -> 21.82 recorded, M14 abstention and M16 placement, do not demand a newly identical numerical result from an unverified historical producer. No artificial disabling of ownership or protected constraints. If actual presentation binding unavailable, still analyze original physical inventory, stop affected replay only. The script performs repeat render for byte/deterministic proof, not inference.

Separately inspect actual translated-contract translation_review.physical_display_budgets, semantic_processing/adaptive_semantics and per-batch request physical_display_budget from T2; two M15 singleton proposals reportedly met soft budgets and were not selected. Trace actual budget, proposal/primary/selected English, structured findings and selection, actual emitted geometry; prove retention rather than inferring nomination from final CPS. Current primary preview is a different stage: src/nvidia_transcribe/pressure_conditioning.py preview/from_render and qualification_eligible; src/nvidia_transcribe/adaptive_semantics.py pressure_budgets. The current exact preview uses original primary MT text, removes reviewed units, binds independent groups and calls render_subtitles with constituent_srt_lines=False and both formats; config/presentation and cap matter. Execute a bounded native offline read-only diagnostic on authenticated original config/rows from candidate root:
    PYTHONPATH=src:. "$PY" - "$CONTRACT" "$METADATA" "$OBSERVATIONS" "$SCRATCH_ROOT/private/preview.json" <<'PY'
    import json, sys
    from pathlib import Path
    from nvidia_transcribe import pressure_conditioning as pc, adaptive_semantics as adaptive
    from nvidia_transcribe.subtitles import SubtitleConfig
    contract, metadata = (json.loads(Path(p).read_bytes()) for p in sys.argv[1:3])
    cfg = SubtitleConfig(**metadata["render_config"])
    obs = json.loads(Path(sys.argv[3]).read_bytes()) if sys.argv[3] else None
    rows = contract["utterances"]
    raw = pc.preview(contract, rows, cfg, obs, permit_next_clamp=True)
    qualified = adaptive.pressure_budgets(contract, rows, cfg, obs)
    with Path(sys.argv[4]).open("x", encoding="utf-8") as f:
        json.dump({"preview": raw, "qualified": qualified,
                   "retained_historical_budgets": (contract.get("translation_review") or {}).get("physical_display_budgets", {}),
                   "scope": "current-code on retained final rows; not historical nomination proof"}, f, indent=2)
    PY
This is an illustrative current-code opportunity projection on retained final rows, not guaranteed exact pre-review input: actual primary input must be authenticated from retained checkpoint and stage contract before claiming exact current primary admission. Retain actual native/effective lineage, original final unit vs pre-review group differences; compare historical vs current without conflation. No preview if required presentation missing. Empty preview is not absence of severe final pressure. For every severe owner/group report observed exclusion indicators: connected group, split/merged, overlap, next-clamp removing native speech vs padding, uncertainty, unavailable presentation, format/interval mismatch, cap/other; use actual primary lineage when provable and pc predicates, otherwise unknown. Do not extend eligibility, modify renderer, or fabricate reason. Cap eight is actual policy, not target; separate no feasible gain. Fixed-text schedule contrast isolates scheduling; proposals are later semantic experiment. 
Done: physical dual-format evidence, selected vs primary opportunity inventory, fixed-text scheduling result and residual/conflict matrix; original and replay identities separated.

## T4 — freeze independent contrast families and prospective experiment contract

The authored synthetic input and assessor key are separate immutable files a1-contrasts.json and a1-assessment-key.json in this directory; verify exact staged blobs, count 18, family IDs unique and ordered allocation complete. These are synthetic diagnostic/positive/protected controls, not independent natural evidence. A15's vertical bar separates two ordered owned cues; its connected grouping permits separate and joint physical allocations only with complete ownership and text conservation. A16 sign/lyric remain typed distinct/non-dialogue roles, no forced admission. A17 is overlapping dialogue with distinct owners/lanes; A18 is a single owner with split display fragments. The diagnostic geometry records are authored test-design annotations, not canonical production wire fields. Later Central implementation must bind them to actual source/renderer contracts and qualify structural negatives independently of semantic grading. A14's last sentence is context annotation, not source speech. For native execution later Central owns exact wire/schema and fixture construction, using current production projection and actual context where relevant. Do not send labels/key/reference/known failure flags to any generator/comparator. Blinded assessor sees only source/context and alternatives, not arm identity/model reasons, and records uncertainty, acceptable alternative interpretations, material deficiencies, and reading adequacy before unblinding. Separate source-relative, diagnostic reference and independent acoustic truth. Exposed original Frostwork cases and all earlier #90/#91/#93 families regression only. Do NOT treat prior A2R/C2R natural controls as unseen. Prior inventory found zero independent current-format families before fresh acquisition; don't repeat broad 46-job or filesystem scan. Use only delta since known prior inventory, or newly available independently authenticated retained recordings; record exposure ledger across known campaigns and recording/media/series identities. Candidate family with unknown exposure is not independent. Freeze at most three independent families, two complete chronological allocation cases per family (one consequential risk, one adequate/context or condensation control), choosing first available by stable recording hash then chronological occurrence; use retained source/MT and context, no new ASR/MT. Do not tune selection to model outcomes. If no admissible unseen family, freeze this absence and specific later minimal acquisition requirement for Central, keep all other work moving. Natural-case assessment is not a new model call in this slice. No retry/expansive corpus campaign. Preserve immutable privately blinded case membership/ordering/source/MT/request identities, assessment independence/limitations and prospective acceptance criteria; never publish private text, filenames or IDs.

Prospective native comparison design for Central A2: compare current ordinary baseline with one changed boundary only. First hold exact actual source/evidence/context, complete alternatives, owner and output schema/settings fixed for comparator contrast, vary only justified elicitation/representation. If evidence exposure itself missing, diagnose that input boundary before elicitation; no proposal rewrite in this pair. Then isolate proposal generation under unchanged qualified comparator with actual same primary/context/owner; integrated witness only when necessary. Preserve all failed outcomes and unknown attempts; no retry for favorable outputs. Protected causal checks: independent source-supported repairs and regressions, both deficient, omission/misclassification of consequential findings, prose/structured divergence (prose not truth), legitimate contextual completion, actual chosen allocation, appropriate abstention, source/MT and atomic ownership, original material veto. A class is useful if at least two independent diagnostic supports with one independent natural family when available, or a deterministic proof for deterministic functionality, plus applicable positive and protected controls; never assert population accuracy from the small cohort. One authored and one natural support are evidence of scoped utility, not universal superiority. No newly introduced consequential harm within the proposed automatic class; distinguish unchanged baseline defects, ambiguity, immaterial differences, and defects outside that class. No global improvement quota. A failure in one arm doesn't discard supported constituent utility. If no independent natural family, no generalization claim: Central decides minimal novel acquisition/qualified deterministic scope, without converting unavailable evidence into pass. Source/MT, actual ownership, veto, no-replay, safety and receipts hard gates. Proposed bound for later authorization: up to 18 synthetic + 6 novel allocation cases plus F01/F02 regression, matched controls first; batch where real canonical request semantics permit (no more than four independent owners per diagnostic request, atomic groups indivisible), at most 24 comparator requests and 12 generation/integrated requests in one campaign, aggregate known uncached-prompt+output <=600000 tokens, zero supplementary acquisition, max 90 minutes native wall time; Central freezes effective exact request/work budget with admitted runtime before any execution. No native spend authorized here; record unknown failed work and stop unknown attempt; no retrospective change. Use one existing owned native Messages client, no extra checker/third selector or model replacement. A later bounded refinement needs a demonstrated causal gap and prospective controls, not arbitrary retries.
A3 future paired gain criterion: actual selected/delivered adequate English and complete owners, in both emitted formats; for supported severe owner/group, at least 15% lower worst owner/event CPS OR crossing from >25 to <=25 with >=2 CPS absolute reduction in the affected format; other format no material pressure worsening, unchanged consequential meaning, full selected-text conservation, no native-time intrusion, no new suppression/overflow/conflict, placement/lane and neighbor timing protected. Report p90/p95/max/threshold crossings, paired per-owner and neighbor geometry; diagnostic threshold not global cap, no requirement all severe cues admit concise alternative. Compare scheduling-only, conditioned proposal, then selection with same actual alternatives; not candidate-length alone. Where no feasible safe gain, retain no-op. Qualify pressure based on independently defensible communication, not exact proposition/word equivalence. No forced M15 pressure preference; no new semantic decision authority. Distinguish historical M13/M14/M16 controls. For any candidate class record observable stage-local admission (actual context/ownership/semantic uncertainty or actual primary/selected geometry, caps and presentation), bypass, protected dependencies, cost and how the ordinary CLI/Studio realizes selected/delivered benefit; no label/episode/reference predicates. Broad failed treatment -> preserve supported scoped function and Central bounded refinement; demonstrated useful class must operate ordinarily or have evidence-supported integration blocker and explicit operator disposition per #96. No research-only/advanced-only default endpoint. Do not decide design here.
Done: frozen authored key/input, natural admission/exposure ledger or precise absence, comparison/grade/cost/stop design and actual integration-opportunity inventory, no inference.

## T5 — evidence, preservation and publication

Required evidence matrix (R=required; S=supporting):
- A1 identity R: admission.json + archive verification and pre/post original commitments; fetch/remote/worktree/tree/blob, native exporter import identity and manifest verification; current executing SHA vs historical unknown; public sanitized fields/counts/commitments only, exact paths/owner identities private.
- A1 causal R: causal-summary.json public aggregate/class counts, case IDs F01/F02 only, boundaries/status/missingness, original-vs-replayed disposition. Private full matched request/schema/response/structured findings/reasons, exact source/effective/MT/alternatives, complete owner binding and protected control grades, native foundation and original commitments; source-relative, not acoustic truth. Use export-foundation/verify-foundation and actual audit mapping. S: prior audit totals and CI anchor.
- A3 offline R: physical-summary.json both actual format counts/tail metrics, eligibility/exclusion and schedule contrast status, M13/M14/M15/M16 disposition; private per-event physical records, lineage, paired baseline/no-dwell output/config/observations and actual preview JSON; canonical render_inventory, events/metrics, actual timestamp/owner joins. Preserve baseline replay divergence and no-feasible-gain. Public aggregate only.
- A1 freeze R: cohort.json with public synthetic input/key blob, count and natural family counts/status/commitments (no private identities or text); private full natural membership/exposure and blinded grades/limitations, explicit prospective arms/material/cost/stop criteria as above. S: useful scoped class integration-opportunity ledger.
- Safety R: preservation.json, commands.json with sanitized actual command/workdir/exit and no-inference/no-acquisition/no-original-mutation observation, before/after input hash equality and owner checkout preservation, remote source identity, scope deviations; friction.yaml per canonical schema. No secrets/media/model weights/full logs/raw dialogue on GitHub.
- Delivery R: README.md per criterion PASS/FAIL/BLOCKED with evidence locations, private archive commitment and member inventory, public manifest.json with SHA256+size of every packet member other than manifest itself. Private archive owner-only mode 0600, list normalized regular files (no symlinks, secrets, weights or full media); include only needed originals/selected exact payloads, private foundation and per-case/geometry/cost/grade evidence plus manifest of members/size/hash, independently verify archive against manifest. If prior archive already contains required original bytes, refer to its authenticated exact member and include only necessary new proof (no duplicate raw corpus). If required private evidence cannot be published, provide one secure operator-attachable private tar.gz with bounded artifacts; return exact local path, length, SHA256, manifest SHA, counts and omissions; private archive path only in conversational handback, never in public files. No duplicate full-output archive or repeat campaign for extraction. Keep raw sensitive evidence outside Git; agent summary alone insufficient.

Create packet under TARGET_WORKTREE/.handoff/issue-97/evidence/slice-1; privacy-screen complete staged bytes before commit; exact allowed file set README.md, admission.json, causal-summary.json, physical-summary.json, cohort.json, preservation.json, commands.json, friction.yaml, manifest.json. Do not add source, private archive or raw evidence. Return complete substantive results even if a criterion BLOCKED. Use git diff --check, git status --short, git diff --cached --name-only and inspect complete staged diff. Immediately prior to mutation in TARGET_WORKTREE:
    git ls-remote --exit-code origin refs/heads/issue/97
Require same STAGED_SHA. Stage only explicit nine packet files (no git add -A). One consolidated evidence-only commit, exact parent STAGED_SHA, no unrelated paths:
    git commit -m "Record issue 97 offline diagnostic evidence"
    git rev-parse HEAD
    git rev-parse HEAD^
    git diff-tree --no-commit-id --name-status -r HEAD
    git diff --check HEAD^ HEAD
    git ls-remote --exit-code origin refs/heads/issue/97
If exact parent/ref holds, ordinary non-force push from detached HEAD:
    git push origin HEAD:refs/heads/issue/97
    git ls-remote --exit-code origin refs/heads/issue/97
Require exact new commit and complete packet file readback (fetch exact remote selector and prove FETCH_HEAD; inspect immutable commit files/blob and compare manifest). No retry ambiguous push before state readback. No force, reset, rebase, PR, merge/deploy or branch cleanup. A moved head is STALE; preserve private evidence and return without mutation. No source mutation in this phase. Current deterministic baseline Verify remains main receipt; Central will revalidate exact final implementation head after A2–A4, not duplicate full suites on doc-only diagnostic stage. 
Done: public-safe verified packet and one necessary private archive where evidence cannot enter Git; return exact original and tested source identity, carrier commit and evidence hash, preservation and per-criterion disposition; source changes none, any mechanical command corrections and diffs explicit. No PR readiness claim. Stop when all admissible A1/offline tasks complete; if blocked on one, continue others. Central adjudicates evidence, friction, class-specific intervention and subsequent source changes on same branch.

## Canonical handback

Return in conversation plus packet: repo, issue/gate, actual harness/intent/launch directory, observed baseline/staged/tree/blob/ref, executing source and imports, actual interpreter, exact input commitments and original producer provenance UNVERIFIED; T1..T5 and criterion-specific PASS/FAIL/BLOCKED/STALE, actual commands/exits, no-inference/ownership/preservation, adverse/protected results, original and replay identities, natural exposure/absence, residuals, every deviation/diff/reason, source mutation flags, evidence commit/tree/path/manifest hashes/readback, private archive path/size/hash/manifest/counts where required, unknowns, final status. No recommendation to merge. No further approval prompts for declared work.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded command/invocation shape submitted by the agent/tool call, sanitized of secrets>
      effective_shape=<bounded post-hook/runtime command actually executed or rejected|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction code, decisive error, or guard annotation text>
      replacement_shape=<successful corrected requested/effective shape|none>
      recipe_reference=<GHDEV-10 recipe key used|none>
      resource_reference=<plugin/repository resource used to recover|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>

Empty form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

For nonempty events retain all canonical fields, successful corrections, guard annotations, unknown outcomes and sanitized requested/effective differences; COMMANDS_MATCH_HANDOFF reflects actual deviations, not substantive result. Don't rerun to improve friction receipts. Central adjudicates separately.
