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


def reduce_assessment(item,measurement):
    from nvidia_transcribe.review_execution import evaluate_findings, MAX_FINDINGS
    if not isinstance(item,dict) or set(item)!={"allocation_adequacy","findings","reason"}:
        raise ValueError("Missing typed allocation adequacy")
    adequacy=validate_adequacy(item["allocation_adequacy"])
    raw={"findings":item["findings"],"reason":item["reason"]}
    ordinary=evaluate_findings(raw)
    findings=ordinary["findings"]
    if any("materiality" not in f for f in findings):
        raise ValueError("missing_explicit_finding_materiality")
    if any(" ".join(f["criterion"].casefold().split())==physics.MEASURED_CRITERION for f in findings):
        raise ValueError("reserved_application_physical_criterion")
    if measurement is None:
        return {**ordinary,"allocation_adequacy":deepcopy(adequacy),
                "selection_authority":"ordinary" if ordinary["choice"]=="proposal" else "primary",
                "physical_assessment":None}
    # Do not rewrite raw findings or downgrade a material regression. Only
    # remove positive model-origin readability authority in this evaluation view.
    effective=deepcopy(findings)
    for f in effective:
        if f["dimension"]=="readability" and f["proposal"]=="supported":
            f["original"]=f["proposal"]
    semantic=evaluate_findings({"findings":effective,"reason":raw["reason"]})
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
    return {"choice":"original" if authority=="primary" else "proposal","reason":raw["reason"],
        "findings":[*findings,*([app_finding] if app_finding is not None else [])],
        "allocation_adequacy":deepcopy(adequacy),"selection_authority":authority,
        "physical_assessment":{"policy":POLICY,"contrast_sha256":digest(measurement),
            "protected_gain":measurement["protected_gain"],"positive_adequacy":positive,
            "typed_regression":typed_regression,"consequential_veto":veto}}
