"""Physical contrast is measured, never a substitute for positive semantic authority."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from nvidia_transcribe import allocation_physics as ap, connected_units
from nvidia_transcribe.review_execution import evaluate_findings, comparison_ownership, keyed_decisions
from nvidia_transcribe.review_projection import replay_comparisons
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles
from nvidia_transcribe.translation_review import review_translated_utterances
from scripts.issue97_preflight import synthetic_scene, complete_groups
from scripts.qualify_issue97 import Capture, config
from test_issue97_physical_first import suite


def setup_scene():
    spec=next(s for s in suite()["physical"] if s["id"]=="compact-pack")
    cohort,alternatives=synthetic_scene(spec)
    context=ap.PhysicalContrast(cohort["contract"],cohort["rows"],
                                SubtitleConfig(**cohort["render_config"]),cohort["observations"])
    return cohort,alternatives,context


def finding(criterion=ap.MEANING_CRITERION,original="supported",proposal="supported",
            materiality="consequential",dimension="meaning"):
    return {"criterion":criterion,"dimension":dimension,"original":original,"proposal":proposal,
            "materiality":materiality,"source_basis":"Authored semantic assessment fixture."}


def adequacy(original="supported",proposal="supported"):
    return {k:{"status":v,"basis":"Authored assessment fixture."}
            for k,v in (("original",original),("proposal",proposal))}


def assessed(findings,measurement,assessment=None):
    from nvidia_transcribe.physical_authority import reduce_assessment
    return reduce_assessment({"findings":findings,"reason":"Fixture assessment, not linguistic proof.",
        "allocation_adequacy":adequacy() if assessment is None else assessment},measurement)


def test_actual_dual_format_proof_and_semantic_guard():
    cohort,alternatives,context=setup_scene()
    # Fixed authored alternatives already established offline geometry;
    # the new private preview must reproduce genuine protected utility.
    assert complete_groups(cohort)==[["P1"],["P2a","P2b"],["P3"]]
    for members in complete_groups(cohort):
        measurement=context.measure(members,[alternatives[uid] for uid in members])
        assert measurement is not None and measurement["protected_gain"], measurement
        assert all(v["protected"] and not v["material_worsening"] for v in measurement["formats"].values())
        assert assessed([finding()],measurement)["choice"]=="proposal"
        assert assessed([finding("particular_role")],measurement)["choice"]=="proposal"
        assert assessed([finding("particular_role")],measurement,adequacy(proposal="uncertain"))["choice"]=="original"
        # Missing typed coverage cannot be substituted by a criterion string.
        from nvidia_transcribe.physical_authority import reduce_assessment
        with pytest.raises(ValueError,match="Missing typed"):
            reduce_assessment({"findings":[finding()],"reason":"No typed coverage."},measurement)
        assert assessed([finding(proposal="uncertain")],measurement)["choice"]=="original"
        assert assessed([finding(),finding("count",proposal="deficient")],measurement)["choice"]=="original"
        assert assessed([finding(),finding("source uncertainty",original="uncertain",proposal="uncertain")],
                        measurement)["choice"]=="original"
        assert assessed([finding(),finding("minor emphasis",proposal="deficient",materiality="minor")],
                        measurement)["choice"]=="proposal"
        assert assessed([finding(),finding("fluency",proposal="deficient",dimension="readability")],
                        measurement)["choice"]=="original"
        with pytest.raises(ValueError,match="reserved_application"):
            assessed([finding(ap.MEASURED_CRITERION)],measurement)
    assert context.attempted==3
    context.measure(["P1"],[alternatives["P1"]])
    assert context.attempted==3


def test_private_preview_never_admits_ordinary_joint_selection(tmp_path):
    cohort,alternatives,context=setup_scene()
    rows=deepcopy(context.rows)
    chunk=[r for r in rows if r["id"] in ("P2a","P2b")]
    for r in chunk:
        r["translated_text"]=alternatives[r["id"]]
        r["translation_review_status"]="hypothetical_physical_preview"
    record=connected_units.selected_unit(chunk,jointly_adjudicated=True)
    for r in chunk:
        r["translation_unit"]=record
    with pytest.raises(ValueError,match="Hypothetical"):
        render_subtitles({**cohort["contract"],"utterances":rows},output_dir=tmp_path,
                         episode_stem="forbidden")
    assert not list(tmp_path.iterdir())


def test_proof_recomputes_rate_protection_and_alternative_binding():
    cohort,alternatives,context=setup_scene()
    measurement=context.measure(["P1"],[alternatives["P1"]])
    row=next(r for r in cohort["rows"] if r["id"]=="P1")
    wire=[{"utterance_id":"P1","machine_translation":row["machine_translated_text"],
           "proposed_translation":alternatives["P1"]}]
    assert ap.validate_measurement(measurement,wire)==measurement
    bad=deepcopy(measurement)
    bad["formats"]["ass"]["proof"]["after_events"][0]["cps"]+=1
    with pytest.raises(ValueError,match="rate mismatch"):
        ap.validate_measurement(bad,wire)
    bad=deepcopy(measurement)
    bad["formats"]["ass"]["proof"]["after_neighbors_sha256"]="a"*64
    with pytest.raises(ValueError,match="gain/protection"):
        ap.validate_measurement(bad,wire)
    wire[0]["proposed_translation"]="different alternative"
    with pytest.raises(ValueError,match="binding mismatch"):
        ap.validate_measurement(measurement,wire)


def assert_overlay_delivery(tmp_path, cohort, selected, report, *, retained_count):
    """Authored rows: exercise the actual overlay and delivery consumers, no MT claim."""
    from dataclasses import asdict
    from nvidia_transcribe.utterances import apply_validation_overlay
    from nvidia_transcribe.studio_review import validate_physical_delivery, validate_physical_selection
    from nvidia_transcribe.studio_exports import export_selected
    # The fixture has synthetic MT. Supply the original order and a synthetic
    # MT marker solely to exercise overlay retention of the original interval.
    rows=deepcopy(selected)
    for row in rows:
        row["mt_receipt"]={"synthetic_overlay_test":True}
    contract={**cohort["contract"],"utterances":rows,"translation_review":report,
              "translation":{"source_order":[r["id"] for r in rows]}}
    before=deepcopy(contract)
    assert validate_physical_selection(contract)==retained_count
    assert contract==before
    cfg=SubtitleConfig(**cohort["render_config"])
    # Unrelated owner edit, connected member timing/text change, suppression.
    edits=[
        {"id":"P3","translated_text":"Operator wording for unrelated owner."},
        {"id":"P2a","source_start":next(r["source_start"] for r in rows if r["id"]=="P2a")+0.01,
         "source_end":next(r["source_end"] for r in rows if r["id"]=="P2a"),
         "translated_text":"Operator wording for one connected member."},
        {"id":"P1","suppress":True},
    ]
    for index,edit in enumerate(edits):
        overlaid,summary=apply_validation_overlay(contract,{"utterances":[edit]})
        assert summary["status"]=="applied" and contract==before
        assert overlaid["translation_review"]["physical_reconciliation"]==report["physical_reconciliation"]
        effective=deepcopy(overlaid)
        assert validate_physical_selection(overlaid)==retained_count
        assert overlaid==effective
        job=tmp_path/f"overlay-{index}"
        output=job/"output"
        output.mkdir(parents=True)
        result=render_subtitles(overlaid,output_dir=output,episode_stem="overlaid",
            config=cfg,presentation_observations=cohort["observations"])
        expected={"status":"not_requalified_viewing_overlay","receipt_sha256":None}
        assert result["physical_reconciliation_check"]==expected
        raw=json.dumps(overlaid).encode()
        (output/"translated.contract.json").write_bytes(raw)
        if cohort["observations"] is not None:
            (output/"presentation.observations.json").write_text(json.dumps(cohort["observations"]))
        meta={**result,"files":result["outputs"],"subtitles":result["stats"],"render_config":asdict(cfg)}
        meta_path=output/"subtitles.metadata.json"
        meta_path.write_text(json.dumps(meta))
        assert validate_physical_delivery(job,raw,overlaid)["state"]=="ordinary_render"
        dest=tmp_path/f"export-{index}"
        assert export_selected(job,f"overlay-{index}",{"destination":str(dest),"artifacts":["srt","ass"]},(dest,))["status"]=="complete"
        tampered=deepcopy(meta)
        tampered["physical_reconciliation_check"]={"status":"verified","receipt_sha256":"a"*64}
        meta_path.write_text(json.dumps(tampered))
        with pytest.raises(ValueError,match="viewing-overlay physical"):
            validate_physical_delivery(job,raw,overlaid)
        bad=deepcopy(overlaid)
        bad["translation_review"]["physical_reconciliation"]["final_allocation_sha256"]="a"*64
        with pytest.raises(ValueError,match="Invalid final physical"):
            validate_physical_selection(bad)
        # Historical fields, not just the overlay marker, are binding.
        bad=deepcopy(overlaid)
        next(r for r in bad["utterances"] if r["id"]==edit["id"])["pre_overlay_translated_text"]="tampered historical text"
        with pytest.raises((ValueError,RuntimeError)):
            validate_physical_selection(bad)


def test_canonical_measured_selection_and_zero_call_resume(tmp_path,monkeypatch):
    cohort,alternatives,context=setup_scene()
    class Adequate(Capture):
        def complete(self,**wire):
            response=super().complete(**wire)
            payload=json.loads(wire["messages"][-1]["content"])
            if "ordered_passage" in payload:
                aliases,_,_=comparison_ownership(payload,wire["response_format"]["schema"])
                assert all("physical_contrast" in b for b in payload["ordered_passage"] if "key" in b)
                body={"decisions":{key:{"findings":[finding("material relation")],
                    ("owned_meaning" if "candidate_admission_policy" in payload else "allocation_adequacy"):adequacy(),"reason":"Fixture positive adequacy."}
                                   for key in aliases}}
                response={"choices":[{"finish_reason":"stop","message":{"content":json.dumps(body)}}]}
            return response
    model=Adequate(alternatives)
    cp=tmp_path/"review.json"
    kw=dict(source_language=cohort["language"],config=config(),target_utterance_ids=set(cohort["targets"]),
            checkpoint_path=cp,adaptive_semantics=True)
    selected,report=review_translated_utterances(cohort["rows"],text_client=model,physical_context=context,**kw)
    assert report["status"]=="completed", report["errors"]
    record=report["physical_reconciliation"]
    from nvidia_transcribe.physical_authority import validate_final_record
    count=validate_final_record(selected,record,context.identity)
    assert count>0
    assert_overlay_delivery(tmp_path/"overlay-regression",cohort,selected,report,retained_count=count)
    assert all(r["translated_text"]==alternatives[r["id"]]
               for r in selected if r["id"] in alternatives and r["translation_review_status"]=="corrected")
    assert all(r["translated_text"]==r["machine_translated_text"]
               for r in selected if r["translation_review_status"].startswith("review_rejected_physical_delivery"))
    delivery=render_subtitles({**cohort["contract"],"utterances":selected,"translation_review":report},
        output_dir=tmp_path/"delivery",episode_stem="actual",config=SubtitleConfig(**cohort["render_config"]),
        presentation_observations=cohort["observations"],require_reconciled_delivery=True)
    assert delivery["physical_reconciliation_check"]["status"]=="verified"
    # Retained Studio review/export must independently consume the final
    # physical receipt, not merely trust an internally consistent lineage.
    from dataclasses import asdict
    from shutil import copyfile
    from nvidia_transcribe.studio_review import validate_physical_delivery, validate_physical_selection
    from nvidia_transcribe.studio_exports import export_selected
    job=tmp_path/"studio-job"
    output=job/"output"
    output.mkdir(parents=True)
    contract={**cohort["contract"],"utterances":selected,"translation_review":report}
    raw_contract=json.dumps(contract).encode()
    (output/"translated.contract.json").write_bytes(raw_contract)
    if cohort["observations"] is not None:
        (output/"presentation.observations.json").write_text(json.dumps(cohort["observations"]))
    metadata={**delivery,"files":delivery["outputs"],"subtitles":delivery["stats"],
              "render_config":asdict(SubtitleConfig(**cohort["render_config"]))}
    for filename in delivery["outputs"].values():
        copyfile(filename,output/Path(filename).name)
    meta=output/"subtitles.metadata.json"
    meta.write_text(json.dumps(metadata))
    assert validate_physical_delivery(job,raw_contract,contract)["state"]=="ordinary_render"
    bad=deepcopy(contract)
    bad["translation_review"].pop("physical_reconciliation")
    with pytest.raises(ValueError,match="Missing or unexpected"):
        validate_physical_selection(bad)
    tampered=deepcopy(metadata)
    tampered["physical_reconciliation_check"]["geometry_sha256"]="a"*64
    meta.write_text(json.dumps(tampered))
    with pytest.raises(ValueError,match="reconciled geometry"):
        validate_physical_delivery(job,raw_contract,contract)
    # Same inputs rendered offline by changed layout code: accepted only with
    # the bound offline receipt.
    import hashlib
    from nvidia_transcribe import pressure_delivery
    real_snapshot=pressure_delivery.physical_snapshot
    def changed_layout(*args,**kwargs):
        result=real_snapshot(*args,**kwargs)
        result["ass"]["events"][0]["event"][5]="changed-layout"
        return result
    sha=lambda b:hashlib.sha256(b).hexdigest()
    obs=output/"presentation.observations.json"
    changed={**metadata,"physical_reconciliation_check":{"status":"not_requalified_changed_renderer","receipt_sha256":None}}
    receipt={"schema":"nemovox-offline-render/v1","input_contract_sha256":sha(raw_contract),
             "output_contract_sha256":sha(raw_contract),
             "observations_sha256":sha(obs.read_bytes()) if obs.exists() else None,
             "outputs":{fmt:{"name":Path(f).name,"sha256":sha((output/Path(f).name).read_bytes())}
                        for fmt,f in delivery["outputs"].items()}}
    with monkeypatch.context() as local:
        local.setattr(pressure_delivery,"physical_snapshot",changed_layout)
        meta.write_text(json.dumps(changed))
        with pytest.raises(ValueError,match="reconciled geometry"):
            validate_physical_delivery(job,raw_contract,contract)
        meta.write_text(json.dumps({**changed,"offline_render_receipt":receipt}))
        assert validate_physical_delivery(job,raw_contract,contract)["state"]=="ordinary_render"
    # Relief changed the emitted geometry: Studio re-derives both renders from
    # the contract-bound inputs instead of trusting the metadata digest.
    from nvidia_transcribe import subtitles as subtitle_module
    from nvidia_transcribe.physical_authority import geometry_identity
    files={fmt:(output/Path(f).name).read_bytes() for fmt,f in delivery["outputs"].items()}
    relieved=geometry_identity(changed_layout(contract,metadata,files))
    final=report["physical_reconciliation"]["final_geometry_sha256"]
    held={**metadata,"physical_reconciliation_check":{**metadata["physical_reconciliation_check"],
                                                      "delivered_geometry_sha256":relieved}}
    with monkeypatch.context() as local:
        local.setattr(pressure_delivery,"physical_snapshot",changed_layout)
        meta.write_text(json.dumps(held))
        local.setattr(subtitle_module,"rendered_geometry",
                      lambda c,delivery_relief=True,**kw: relieved if delivery_relief else final)
        assert validate_physical_delivery(job,raw_contract,contract)["state"]=="ordinary_render"
        # Metadata and files agree, but the files are not what the inputs render.
        local.setattr(subtitle_module,"rendered_geometry",
                      lambda c,delivery_relief=True,**kw: "c"*64 if delivery_relief else final)
        with pytest.raises(ValueError,match="reconciled geometry"):
            validate_physical_delivery(job,raw_contract,contract)
        # Or the relief-free render no longer matches the receipt.
        local.setattr(subtitle_module,"rendered_geometry",
                      lambda c,delivery_relief=True,**kw: relieved if delivery_relief else "d"*64)
        with pytest.raises(ValueError,match="reconciled geometry"):
            validate_physical_delivery(job,raw_contract,contract)
    # A verified claim must match the bound delivered geometry.
    wrong={**metadata,"physical_reconciliation_check":{**metadata["physical_reconciliation_check"],
                                                       "delivered_geometry_sha256":"b"*64}}
    meta.write_text(json.dumps(wrong))
    with pytest.raises(ValueError,match="reconciled geometry"):
        validate_physical_delivery(job,raw_contract,contract)
    meta.write_text(json.dumps(tampered))
    destination=tmp_path/"export-root"
    export_plan={"destination":str(destination),"artifacts":["ass","srt"]}
    blocked=export_selected(job,"physical-test",export_plan,(destination,))
    assert blocked["status"]=="failed"
    assert not destination.exists()
    meta.write_text(json.dumps(metadata))
    exported=export_selected(job,"physical-test",export_plan,(destination,))
    assert exported["status"]=="complete"
    # The same-context public renderer must not publish sidecars when actual
    # physical reconciliation disagrees with the selected receipt.
    from nvidia_transcribe import pressure_delivery
    snapshot=pressure_delivery.physical_snapshot
    def drift(*args,**kwargs):
        result=snapshot(*args,**kwargs)
        result["ass"]["events"][0]["event"][5]="injected-geometry-drift"
        return result
    export=tmp_path/"sidecars"
    export.mkdir()
    with monkeypatch.context() as local:
        local.setattr(pressure_delivery,"physical_snapshot",drift)
        with pytest.raises(ValueError,match="Actual emitted geometry"):
            render_subtitles({**cohort["contract"],"utterances":selected,"translation_review":report},
                output_dir=tmp_path/"drift",episode_stem="drift",config=SubtitleConfig(**cohort["render_config"]),
                presentation_observations=cohort["observations"],sidecar_dir=export,
                require_reconciled_delivery=True)
    assert not list(export.iterdir())
    # An explicit offline render of the same inputs by changed layout code
    # keeps the selection but makes no physical claim for the new geometry.
    with monkeypatch.context() as local:
        local.setattr(pressure_delivery,"physical_snapshot",drift)
        changed=render_subtitles({**cohort["contract"],"utterances":selected,"translation_review":report},
            output_dir=tmp_path/"changed",episode_stem="changed",config=SubtitleConfig(**cohort["render_config"]),
            presentation_observations=cohort["observations"],sidecar_dir=export)
    assert changed["physical_reconciliation_check"]=={"status":"not_requalified_changed_renderer","receipt_sha256":None}
    assert sorted(p.name for p in export.iterdir())==sorted(Path(f).name for f in changed["outputs"].values())
    for f in export.iterdir():
        f.unlink()
    # An explicit different-context offline render preserves the selection
    # but cannot claim the historical physical qualification.
    from dataclasses import replace
    retained=deepcopy(selected)
    offline=render_subtitles({**cohort["contract"],"utterances":selected,"translation_review":report},
        output_dir=tmp_path/"offline",episode_stem="offline",
        config=replace(SubtitleConfig(**cohort["render_config"]),
                       font_size=SubtitleConfig(**cohort["render_config"]).font_size+1),
        presentation_observations=cohort["observations"])
    assert offline["physical_reconciliation_check"]["status"]=="not_requalified_different_render_context"
    assert selected==retained
    raw=cp.read_bytes()
    replay=replay_comparisons({**cohort["contract"],"utterances":selected,"translation_review":report},json.loads(raw))
    assert replay["decision_count"]==3
    assert all(any(f["criterion"]==ap.MEASURED_CRITERION for f in d["findings"]) for d in replay["decisions"])
    fresh=ap.PhysicalContrast(cohort["contract"],cohort["rows"],
                              SubtitleConfig(**cohort["render_config"]),cohort["observations"])
    monkeypatch.setattr(fresh,"_snapshot",lambda *a:pytest.fail("cache-only resume rendered again"))
    class NoCalls:
        def complete(self,**kwargs):
            pytest.fail("cache-only resume inferred again")
    again,summary=review_translated_utterances(cohort["rows"],text_client=NoCalls(),physical_context=fresh,**kw)
    assert again==selected and summary["api_calls"]==0 and cp.read_bytes()==raw
    assert summary["physical_reconciliation"]==record
    assert summary["physical_preview_execution"]["reconciliation_owner_attempts_this_invocation"]==0


def test_unavailable_geometry_abstains_without_semantic_authority(monkeypatch):
    cohort,alternatives,context=setup_scene()
    monkeypatch.setattr(context,"_render_snapshot",lambda *a:(_ for _ in ()).throw(ValueError("unreconciled")))
    assert context.measure(["P1"],[alternatives["P1"]]) is None
    assert context.abstentions=={"baseline:ValueError":1}
    assert assessed([finding()],None)["choice"]=="original"
    from nvidia_transcribe.physical_authority import validate_contrast
    value=context.authority_measure(["P1"],[alternatives["P1"]])
    wire=[{"utterance_id":"P1","machine_translation":context.rows[context.by_id["P1"]]["machine_translated_text"],
           "proposed_translation":alternatives["P1"]}]
    assert validate_contrast(value,wire)==value
    improvement=finding("model reading load",original="deficient",dimension="readability")
    assert assessed([finding(),improvement],value)["choice"]=="original"
    assert assessed([finding("independent meaning",original="deficient")],value,
                    adequacy(original="deficient"))["selection_authority"]=="independent_meaning"



def test_failed_measurement_cannot_be_bypassed_and_independent_repair_survives():
    cohort,alternatives,context=setup_scene()
    from nvidia_transcribe.physical_authority import unavailable_contrast
    row=next(r for r in cohort["rows"] if r["id"]=="P1")
    wire=[{"utterance_id":"P1","machine_translation":row["machine_translated_text"],
           "proposed_translation":alternatives["P1"]}]
    gain=context.measure(["P1"],[alternatives["P1"]])
    failed=unavailable_contrast(context.identity,wire)
    reading=finding("reading load",original="deficient",dimension="readability")
    assert assessed([finding(),reading],failed)["choice"]=="original"
    result=assessed([finding(),reading],gain)
    assert result["selection_authority"]=="measured_physical"
    assert any(f["criterion"]==ap.MEASURED_CRITERION for f in result["findings"])
    assert assessed([finding(),reading],gain,adequacy(proposal="deficient"))["choice"]=="original"
    harm=finding("participant addition",proposal="deficient")
    assert assessed([finding(),reading,harm],gain)["choice"]=="original"
    repair=finding("role correction",original="deficient")
    assert assessed([repair,reading],failed,adequacy(original="deficient"))["selection_authority"]=="independent_meaning"
    assert assessed([repair,reading,harm],failed,adequacy(original="deficient"))["choice"]=="original"


@pytest.mark.parametrize("all_withdrawn",[False,True])
def test_combined_reconciliation_withdraws_only_contingent_choice(tmp_path,monkeypatch,all_withdrawn):
    from nvidia_transcribe.physical_authority import WITHDRAWN, validate_final_record
    cohort,alternatives,context=setup_scene()
    class Assessor(Capture):
        def complete(self,**wire):
            response=super().complete(**wire)
            payload=json.loads(wire["messages"][-1]["content"])
            if "ordered_passage" in payload:
                aliases,_,owners= comparison_ownership(payload,wire["response_format"]["schema"])
                decisions={}
                for alias,owner in aliases.items():
                    independent=owners[owner]==["P3"]
                    decisions[alias]={"findings":[finding("meaning",original="deficient" if independent else "supported")],
                        ("owned_meaning" if "candidate_admission_policy" in payload else "allocation_adequacy"):adequacy(original="deficient" if independent else "supported"),
                        "reason":"Authored regression control."}
                response={"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"decisions":decisions})}}]}
            return response
    actual=context._snapshot
    def interaction(rows,members=(),presentation=None):
        snapshot=actual(rows,members,presentation)
        by={r["id"]:r for r in rows}
        if all_withdrawn and not members and any(
                r.get("translation_review_status")=="corrected" and
                (r.get("translation_comparative_review") or {}).get("selection_authority")=="measured_physical"
                for r in rows):
            return None
        # Deliberately inject a synthetic combined-only neighbor interference
        # into the measured snapshot, not into the real renderer or source.
        if (snapshot and not members and by["P1"].get("translation_review_status")=="corrected"
                and by["P2a"].get("translation_review_status")=="corrected"):
            for fmt in ap.FORMATS:
                for e in snapshot[fmt]["events"]:
                    if "P1" in e["ids"]:
                        e["event"][5]="synthetic-interaction"
        return snapshot
    monkeypatch.setattr(context,"_snapshot",interaction)
    selected,report=review_translated_utterances(cohort["rows"],text_client=Assessor(alternatives),
        source_language=cohort["language"],config=config(),target_utterance_ids=set(cohort["targets"]),
        checkpoint_path=tmp_path/"progress.json",adaptive_semantics=True,physical_context=context)
    assert report["status"]=="completed", report["errors"]
    by={r["id"]:r for r in selected}
    assert by["P1"]["translation_review_status"]==(WITHDRAWN if all_withdrawn else "corrected")
    assert by["P2a"]["translation_review_status"]==by["P2b"]["translation_review_status"]==WITHDRAWN
    assert by["P3"]["translation_review_status"]=="corrected"
    assert by["P3"]["translation_comparative_review"]["selection_authority"]=="independent_meaning"
    record=report["physical_reconciliation"]
    count=0 if all_withdrawn else 1
    assert validate_final_record(selected,record,context.identity)==count
    assert record["steps"][1]["disposition"]==("withdrawn_unavailable" if all_withdrawn else "withdrawn_unprotected")
    assert_overlay_delivery(tmp_path/"overlay-regression",cohort,selected,report,retained_count=count)
    bad=deepcopy(record)
    bad["steps"][1]["disposition"]="retained"
    with pytest.raises(ValueError,match="outcome mismatch"):
        validate_final_record(selected,bad,context.identity)
