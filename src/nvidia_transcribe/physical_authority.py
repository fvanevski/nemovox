"""Typed semantic assessment and exclusive measured physical preference.

Keep raw semantic findings. Model-origin improvements in readability are
diagnostic for measured owners; their consequential regressions still veto.
Only a supported independent meaning repair or application-measured protected
benefit can authorize a proposal in that scope. Ordinary unmeasured owners
retain the ordinary findings reducer. No inference or linguistic oracle here.
"""
from copy import deepcopy

from nvidia_transcribe import allocation_physics as physics
from nvidia_transcribe.recording_context import digest

UNAVAILABLE="allocation-physical-unavailable/v1"
POLICY="typed-physical-authority/v1"


def adequacy_schema():
    assessment={"type":"object","properties":{
        "status":{"type":"string","enum":["supported","deficient","uncertain"]},
        "basis":{"type":"string"}},"required":["status","basis"],"additionalProperties":False}
    return {"type":"object","properties":{"original":deepcopy(assessment),"proposal":deepcopy(assessment)},
            "required":["original","proposal"],"additionalProperties":False}


def validate_adequacy(value):
    from nvidia_transcribe.review_execution import _finding_text, FINDING_STATUSES
    if (not isinstance(value,dict) or set(value)!={"original","proposal"} or any(
            not isinstance(v,dict) or set(v)!={"status","basis"}
            or v["status"] not in FINDING_STATUSES or not _finding_text(v["basis"])
            for v in value.values())):
        raise ValueError("Invalid typed allocation adequacy")
    return value


def unavailable_contrast(context,rows):
    return {"schema":UNAVAILABLE,"context_sha256":context,
            "alternatives_sha256":physics._alternatives(rows),"protected_gain":False}


def validate_contrast(value,rows):
    if isinstance(value,dict) and value.get("schema")==UNAVAILABLE:
        if (not physics._hex(value.get("context_sha256"))
                or value!=unavailable_contrast(value["context_sha256"],rows)
                or value["protected_gain"] is not False):
            raise ValueError("Invalid unavailable physical contrast")
        return value
    return physics.validate_measurement(value,rows)


def reduce_assessment(item,measurement, *, allow_empty=False, prefer_adequate_proposal=False):
    from nvidia_transcribe.review_execution import evaluate_findings, MAX_FINDINGS, adequate_tie, settle_consistency
    if not isinstance(item,dict) or set(item)!={"allocation_adequacy","findings","reason"}:
        raise ValueError("Missing typed allocation adequacy")
    adequacy=validate_adequacy(item["allocation_adequacy"])
    raw={"findings":item["findings"],"reason":item["reason"]}
    ordinary=evaluate_findings(raw,allow_empty=allow_empty)
    findings=ordinary["findings"]
    if any("materiality" not in f for f in findings):
        raise ValueError("missing_explicit_finding_materiality")
    if any(" ".join(f["criterion"].casefold().split())==physics.MEASURED_CRITERION for f in findings):
        raise ValueError("reserved_application_physical_criterion")
    if measurement is None:
        authority="ordinary" if ordinary["choice"]=="proposal" else "primary"
        if (authority=="primary" and prefer_adequate_proposal
                and adequate_tie(findings,adequacy["original"]["status"],adequacy["proposal"]["status"])):
            authority="adequate_proposal"
        return settle_consistency({**ordinary,"choice":"original" if authority=="primary" else "proposal",
                "allocation_adequacy":deepcopy(adequacy),
                "selection_authority":authority,"physical_assessment":None})
    # Do not rewrite raw findings or downgrade a material regression. Only
    # remove positive model-origin readability authority in this evaluation view.
    effective=deepcopy(findings)
    for f in effective:
        if f["dimension"]=="readability" and f["proposal"]=="supported":
            f["original"]=f["proposal"]
    semantic=evaluate_findings({"findings":effective,"reason":raw["reason"]},allow_empty=allow_empty)
    original=adequacy["original"]["status"]
    proposal=adequacy["proposal"]["status"]
    typed_regression=original!=proposal and proposal!="supported"
    meaning=[f for f in findings if f["dimension"]=="meaning" and f["materiality"]=="consequential"]
    positive=(original==proposal=="supported" and all(
        f["original"]==f["proposal"]=="supported" for f in meaning))
    # Even equal meaning deficiencies cannot justify a physical-only preference.
    veto=any(f["materiality"]=="consequential" and f["original"]!=f["proposal"]
             and f["proposal"]!="supported" for f in findings)
    authority="primary"
    app_finding=None
    if not typed_regression and not veto and semantic["choice"]=="proposal":
        authority="independent_meaning"
    elif (not typed_regression and not veto and positive and measurement["protected_gain"]
            and len(findings)<MAX_FINDINGS):
        basis="; ".join(f"{fmt}: {v['before_peak']:.2f} -> {v['after_peak']:.2f} CPS"
                        for fmt,v in measurement["formats"].items())
        app_finding={"dimension":"readability","criterion":physics.MEASURED_CRITERION,
            "source_basis":basis+"; isolated protected preview "+digest(measurement),
            "original":"deficient","proposal":"supported","materiality":"consequential"}
        effective.append(app_finding)
        if evaluate_findings({"findings":effective,"reason":raw["reason"]})["choice"]=="proposal":
            authority="measured_physical"
        else:
            app_finding=None
    return settle_consistency({"choice":"original" if authority=="primary" else "proposal","reason":raw["reason"],
        "findings":[*findings,*([app_finding] if app_finding is not None else [])],
        "allocation_adequacy":deepcopy(adequacy),"selection_authority":authority,
        "physical_assessment":{"policy":POLICY,"contrast_sha256":digest(measurement),
            "protected_gain":measurement["protected_gain"],"positive_adequacy":positive,
            "typed_regression":typed_regression,"consequential_veto":veto}})


RECONCILIATION="physical-delivery-reconciliation/v1"
WITHDRAWN="review_rejected_physical_delivery_preserved_machine_translation"


def render_context_identity(contract,config,presentation):
    from dataclasses import asdict
    selected_language=(contract.get("source_language")
                       if (contract.get("translation") or {}).get("backend")=="none"
                       else contract.get("target_language"))
    return digest({"source":contract.get("source"),"source_interpretation":contract.get("source_interpretation"),
                   "selected_language":selected_language,"config":asdict(config),"presentation":presentation})


def geometry_identity(snapshot):
    # ASS title and job output filenames are not geometry. Use actual emitted
    # events, owner lineage and nondisplay dispositions, not file titles.
    return digest({fmt:{k:snapshot[fmt][k] for k in ("events","nondisplay")}
                   for fmt in physics.FORMATS})


def allocation_identity(rows):
    from nvidia_transcribe.connected_units import uid
    return digest([[uid(r),r.get("translated_text"),r.get("translation_review_status"),
                    r.get("translation_unit")] for r in rows])


def _physical_choice(row):
    return (row.get("translation_comparative_review") or {}).get("selection_authority")=="measured_physical"


def _wire(chunk):
    from nvidia_transcribe.connected_units import uid
    return [{"utterance_id":uid(r),"machine_translation":r["machine_translated_text"],
             "proposed_translation":r.get("translation_reviewed_text",r["machine_translated_text"])}
            for r in chunk]


def _request_ref(chunk):
    changed=[r for r in chunk if r.get("translation_reviewed_text",r["machine_translated_text"]).strip()
             !=r["machine_translated_text"].strip()]
    refs={r.get("translation_review_comparison_request_sha256") for r in changed}
    if (not changed or len(refs)!=1 or not all(_physical_choice(r) for r in changed)
            or not physics._hex(next(iter(refs)))):
        raise ValueError("Invalid complete physical preference receipt")
    return next(iter(refs))


def _groups(rows,partitions,selected):
    from nvidia_transcribe.connected_units import uid
    return [g for g in partitions if all(uid(rows[i]) in selected for i in g)
            and any(rows[i].get("translation_review_status")=="corrected" and _physical_choice(rows[i])
                    for i in g)]


def _withdraw(rows,group):
    for i in group:
        row=rows[i]
        if row.get("translation_review_status")=="corrected":
            if not _physical_choice(row):
                raise ValueError("Cannot withdraw independent meaning repair")
            row["translated_text"]=row["machine_translated_text"]
            row["translation_review_status"]=WITHDRAWN
            row.pop("translation_review_discourse_terms",None)


def _validate_step(step,chunk,context_identity):
    wire=_wire(chunk)
    if (not isinstance(step,dict) or set(step)!={"members","request_sha256","measurement",
            "disposition","before_geometry_sha256","after_geometry_sha256"}
            or step["members"]!=[r["utterance_id"] for r in wire]
            or step["request_sha256"]!=_request_ref(chunk)
            or step["disposition"] not in ("retained","withdrawn_unprotected","withdrawn_unavailable","withdrawn_budget")
            or any(v is not None and not physics._hex(v)
                   for v in (step["before_geometry_sha256"],step["after_geometry_sha256"]))):
        raise ValueError("Invalid physical reconciliation step")
    m=step["measurement"]
    if m is not None:
        physics.validate_measurement(m,wire)
        if m["context_sha256"]!=context_identity or step["before_geometry_sha256"] is None or step["after_geometry_sha256"] is None:
            raise ValueError("Physical reconciliation context mismatch")
    expected=("retained" if m["protected_gain"] else "withdrawn_unprotected") if m is not None else None
    if (expected is not None and step["disposition"]!=expected
            or expected is None and step["disposition"] not in ("withdrawn_unavailable","withdrawn_budget")):
        raise ValueError("Physical reconciliation outcome mismatch")
    return step["disposition"]=="retained"


def validate_final_record(rows,record,context_identity):
    """Read-only check of final selection and ordered proof chain.

    Authenticates stored decisions and proof projections, not a fresh render.
    The renderer independently checks actual geometry when using this context.
    """
    from nvidia_transcribe import connected_units as cu
    if (not isinstance(record,dict) or set(record)!={"schema","input_sha256","context_sha256",
            "render_context_sha256","initial_geometry_sha256","steps","final_geometry_sha256",
            "final_allocation_sha256"} or record["schema"]!=RECONCILIATION
            or record["context_sha256"]!=context_identity
            or not all(physics._hex(record[k]) for k in ("input_sha256","context_sha256",
                       "render_context_sha256","final_allocation_sha256"))
            or not isinstance(record["steps"],list) or not record["steps"]
            or any(v is not None and not physics._hex(v)
                   for v in (record["initial_geometry_sha256"],record["final_geometry_sha256"]))
            or record["final_allocation_sha256"]!=allocation_identity(rows)):
        raise ValueError("Invalid final physical reconciliation receipt")
    expected=[]
    for group in cu.groups(rows):
        chunk=[rows[i] for i in group]
        if any(_physical_choice(r) and r.get("translation_review_status") in ("corrected",WITHDRAWN)
               for r in chunk):
            expected.append(chunk)
    if len(expected)!=len(record["steps"]):
        raise ValueError("Incomplete physical reconciliation owners")
    current=record["initial_geometry_sha256"]
    accepted=0
    for index,(chunk,step) in enumerate(zip(expected,record["steps"],strict=True)):
        retained=_validate_step(step,chunk,record["render_context_sha256"])
        if step["before_geometry_sha256"]!=current:
            raise ValueError("Physical reconciliation proof chain mismatch")
        if index>=physics.MAX_OWNERS and step["disposition"]!="withdrawn_budget":
            raise ValueError("Physical reconciliation budget exceeded")
        if retained:
            current=step["after_geometry_sha256"]
            accepted+=1
        for row in chunk:
            if row.get("translation_reviewed_text",row["machine_translated_text"]).strip()==row["machine_translated_text"].strip():
                continue
            if (row.get("translation_review_status")!=("corrected" if retained else WITHDRAWN)
                    or row["translated_text"]!=(row["translation_reviewed_text"].strip() if retained
                                                 else row["machine_translated_text"])):
                raise ValueError("Final physical preference selection mismatch")
    if record["final_geometry_sha256"]!=current or accepted and current is None:
        raise ValueError("Final physical geometry commitment mismatch")
    return accepted


def validate_contract_reconciliation(contract):
    """Validate historical selection separately from explicit viewing overrides.

    A viewing overlay is operator display authority, not a new model choice or
    a new measured gain. Reconstruct the original ordered selection with the
    same retained fields used by the specialist/deferred-review validators.
    Never mutate effective rows or rewrite the historical receipt.
    """
    report=contract.get("translation_review") or {}
    record=report.get("physical_reconciliation")
    rows=contract.get("utterances") or []
    active=any(_physical_choice(r) and r.get("translation_review_status") in ("corrected",WITHDRAWN)
               for r in rows)
    if active!=(record is not None):
        raise ValueError("Missing or unexpected physical delivery receipt")
    if record is None:
        return None
    if (contract.get("validation_overlay") or {}).get("status")=="applied":
        if contract.get("source_interpretation") is not None:
            raise ValueError("Viewing overlays cannot override an evidence-bound source interpretation")
        from nvidia_transcribe.subtitle_pipeline import _pre_overlay_review_rows
        rows=_pre_overlay_review_rows(rows,report,contract.get("translation") or {})
    return validate_final_record(rows,record,report.get("physical_context_sha256"))


def reconcile(context,rows,partitions,selected,progress,evidence_receipts):
    """Admit physical-only choices against actual combined canonical geometry.

    Start with all independently admitted semantic repairs, no contingent
    physical selections. In chronological owner order add only a protected
    gain against the current full render. Each subsequent substitution must
    preserve every other owner's actual events. At most one baseline and eight
    substitutions, zero additional inference. Failed or unavailable evidence
    withdraws only the contingent preference.
    """
    from nvidia_transcribe import connected_units as cu
    from nvidia_transcribe.caption_context import merge_frame_observations
    groups=_groups(rows,partitions,selected)
    if not groups:
        if progress.physical_reconciliation is not None:
            progress.physical_reconciliation=None
            progress.save()
        return rows,None,0
    presentation=merge_frame_observations(context.presentation,evidence_receipts,context.contract.get("source") or {})
    render_identity=render_context_identity(context.contract,context.config,presentation)
    input_identity=digest({"context":context.identity,"render_context":render_identity,
                           "rows":rows,"groups":groups})
    candidate=deepcopy(rows)
    base=deepcopy(rows)
    for group in groups:
        _request_ref([candidate[i] for i in group])
        _withdraw(base,group)
    cu.bind_selected_units(base,partitions,selected)
    cu.validate_selected_units(base)
    cached=progress.physical_reconciliation
    if cached is not None and cached.get("input_sha256")==input_identity:
        if cached.get("render_context_sha256")!=render_identity or cached.get("context_sha256")!=context.identity:
            raise ValueError("Retained physical reconciliation identity mismatch")
        if len(cached.get("steps",[]))!=len(groups):
            raise ValueError("Retained physical reconciliation owner mismatch")
        for group,step in zip(groups,cached["steps"],strict=True):
            if _validate_step(step,[candidate[i] for i in group],render_identity):
                for i in group:
                    base[i]=deepcopy(candidate[i])
        cu.bind_selected_units(base,partitions,selected)
        cu.validate_selected_units(base)
        validate_final_record(base,cached,context.identity)
        return base,deepcopy(cached),0
    snapshot=context._snapshot(base,(),presentation)
    current=geometry_identity(snapshot) if snapshot is not None else None
    initial=current
    steps=[]
    attempts=0
    for index,group in enumerate(groups):
        chunk=[candidate[i] for i in group]
        wire=_wire(chunk)
        step={"members":[r["utterance_id"] for r in wire],"request_sha256":_request_ref(chunk),
              "measurement":None,"before_geometry_sha256":current,"after_geometry_sha256":None,
              "disposition":"withdrawn_budget" if index>=physics.MAX_OWNERS else "withdrawn_unavailable"}
        if index<physics.MAX_OWNERS and snapshot is not None:
            trial=deepcopy(base)
            for i in group:
                trial[i]=deepcopy(candidate[i])
            cu.bind_selected_units(trial,partitions,selected)
            cu.validate_selected_units(trial)
            attempts+=1
            after=context._snapshot(trial,(),presentation)
            if after is not None:
                step["after_geometry_sha256"]=geometry_identity(after)
                measurement=physics.measurement_from_snapshots(render_identity,wire,snapshot,after)
                step["measurement"]=measurement
                if measurement is not None:
                    step["disposition"]="retained" if measurement["protected_gain"] else "withdrawn_unprotected"
                    if measurement["protected_gain"]:
                        base,snapshot,current=trial,after,step["after_geometry_sha256"]
        steps.append(step)
    record={"schema":RECONCILIATION,"input_sha256":input_identity,"context_sha256":context.identity,
            "render_context_sha256":render_identity,"initial_geometry_sha256":initial,"steps":steps,
            "final_geometry_sha256":current,"final_allocation_sha256":allocation_identity(base)}
    validate_final_record(base,record,context.identity)
    progress.physical_reconciliation=deepcopy(record)
    progress.save()
    return base,record,attempts
