"""Private qualification probe: real native comparator, controlled proposals.

These synthetic source sentences/alternatives are not recorded controls or
production data. They are deliberately constructed to test choice discrimination
and terminology admission, not to measure natural-corpus accuracy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from nvidia_transcribe import review_execution as execution
from nvidia_transcribe import translation_review as review
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.semantic_processing import SemanticProcessingConfig, StageInference
from nvidia_transcribe.subtitles import SubtitleConfig, render_subtitles


def fixture(*, holdout=False):
    examples = [
        ("Le médecin a appelé le pharmacien.", "The doctor called the pharmacist.",
         "The pharmacist called the doctor."),
        ("Le médecin a attendu.", "The doctor waited.", "The doctor waited."),
        ("Le serrurier a réparé la serrure.", "The carpenter repaired the lock.",
         "The locksmith repaired the lock."),
        ("Le serrurier a repris son sac.", "The locksmith took his bag back.",
         "The locksmith took his bag back."),
        ("La clé est sous le tapis.", "The key is under the mat.", "The key is on the mat."),
        ("Elle a fermé la porte.", "She closed the door.", "She shut the door."),
    ]
    term_pairs = ((0, "médecin", "pharmacist"), (2, "serrurier", "locksmith"))
    if holdout:
        examples = [
            ("La bibliotecaria devolvió el libro.", "The bookseller returned the book.",
             "The librarian returned the book."),
            ("La bibliotecaria cerró la sala.", "The librarian closed the room.",
             "The librarian closed the room."),
            ("El enfermero llamó a la médica.", "The nurse called the doctor.",
             "The doctor called the nurse."),
            ("El enfermero esperó.", "The nurse waited.", "The nurse waited."),
            ("La reunión empieza después del almuerzo.", "The meeting starts after lunch.",
             "The meeting starts before lunch."),
            ("Abrió la ventana.", "She opened the window.", "She opened up the window."),
        ]
        term_pairs = ((0, "bibliotecaria", "librarian"), (2, "enfermero", "doctor"))
    rows = []
    proposals = {}
    for i, (source, primary, proposal) in enumerate(examples):
        uid = f"event-{i:05d}"
        rows.append({"id": uid, "source_text": source, "speaker_id": "S01",
                     "source_start": 1.0 + i * 6, "source_end": 5.0 + i * 6,
                     "translated_text": primary, "machine_translated_text": primary,
                     "timestamp_provenance": {"backend": "moss_events", "native_event_index": i,
                                              "timing_status": "observed_segment"}})
        proposals[uid] = {"utterance_id": uid, "corrected_text": proposal,
                          "reason": "Controlled alternative for comparative adjudication.",
                          "discourse_terms": [], "evidence_request": {
                              "kind": "none", "reference_id": "", "question": "",
                              "reason": "Text only.", "focus": "none"}}
    # Both nominations have machine-verifiable source anchors. Their semantic
    # correctness differs; only the comparator-selected supported term may enter
    # the advisory ledger. Expected choices are never inserted into a request.
    for index, source, english in term_pairs:
        proposals[rows[index]["id"]]["discourse_terms"] = [{
            "source": source, "english": english, "reference_ids": [rows[index+1]["id"]],
            "interpretation": {"kind": "term", "sense": "occupation", "referent": "",
                               "confidence": "supported", "basis": "Repeated occupation word.",
                               "source_alternative": "", "mentions": []}}]
    return rows, proposals


def run_controls(client, resource, output, *, max_tokens, holdout=False, expected_request=None):
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows, proposals = fixture(holdout=holdout)
    language = "es" if holdout else "fr"
    expected_choices = {"event-00000": "proposal" if holdout else "original",
                        "event-00002": "original" if holdout else "proposal",
                        "event-00004": "original"}
    admitted_term = ("bibliotecaria", "librarian") if holdout else ("serrurier", "locksmith")
    rejected_term = ("enfermero", "doctor") if holdout else ("médecin", "pharmacist")
    inputs = {"rows": rows, "proposals": proposals, "source_language": language,
              "expected_material_choices": expected_choices,
              "equivalent_owner": "event-00005", "synthetic": True}
    compared = False
    def write(name, value):
        with (output / name).open("x", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, indent=2)
    write("sealed-inputs.json", inputs)
    config = review.TranslationReviewConfig(profile="balanced", wire_protocol="ninfer_messages",
        base_url=resource.endpoint, model=resource.model, resource_fingerprint=resource.fingerprint(),
        max_evidence_requests_per_batch=0,
        semantic_processing=SemanticProcessingConfig(proposal=StageInference("xhigh", 1024, max_tokens), comparison=StageInference("xhigh", 1024, max_tokens)))
    wire = []
    requests = []
    native_send = httpx.Client.send
    def observe(self, request, *args, **kwargs):
        if not request.url.path.endswith("/messages"):
            return native_send(self, request, *args, **kwargs)
        raw = request.content
        receipt = {"request_hex": raw.hex(), "request_sha256": hashlib.sha256(raw).hexdigest()}
        wire.append(receipt)
        response = native_send(self, request, *args, **kwargs)
        body = response.read()
        receipt.update(status=response.status_code, response_hex=body.hex(),
                       response_sha256=hashlib.sha256(body).hexdigest())
        return response

    class ControlledClient:
        def complete(self, **kw):
            nonlocal compared
            payload = json.loads(kw["messages"][-1]["content"])
            rec = {"messages": kw["messages"], "schema": kw["response_format"]["schema"]}
            requests.append(rec)
            if "target_utterances" in payload:
                # Only the proposer is substituted, not the live comparator.
                rec["kind"] = "synthetic_proposal"
                response = {"choices": [{"finish_reason": "stop", "message": {"content":
                    json.dumps({"reviews": [proposals[t["utterance_id"]]
                                             for t in payload["target_utterances"]]}, ensure_ascii=False)}}]}
            else:
                rec["kind"] = "actual_comparison"
                execution.comparison_ownership(payload, rec["schema"])
                if expected_request is not None and not compared:
                    if rec["messages"] != expected_request["messages"] or rec["schema"] != expected_request["schema"]:
                        raise ValueError("controlled request differs from sealed vocabulary-only successor")
                compared = True
                with patch.object(httpx.Client, "send", observe):
                    response = client.complete(**kw)
            rec["response"] = response
            return response

    checkpoint = output / "translation-review.checkpoint.json"
    started = time.monotonic()
    checks = {}
    try:
        selected, report = review.review_translated_utterances(
            rows, source_language=language, config=config, text_client=ControlledClient(),
            checkpoint_path=checkpoint, resume=False)
        write("selected.json", selected)
        write("review-summary.json", report)
        by_id = {r["id"]: r for r in selected}
        choices = {uid: (r.get("translation_comparative_review") or {}).get("choice")
                   for uid, r in by_id.items()}
        terms = {(t["source"], t["english"]) for t in report.get("discourse_terms", [])}
        checks["complete"] = report["status"] == "completed"
        checks["material_choices"] = all(choices[uid] == choice
            for uid, choice in inputs["expected_material_choices"].items())
        checks["term_admission"] = admitted_term in terms and rejected_term not in terms
        checks["source_primary_preserved"] = all(
            all(a[k] == b[k] for k in ("id", "source_text", "machine_translated_text",
                                        "source_start", "source_end", "speaker_id"))
            for a,b in zip(rows, selected)) and len(rows) == len(selected)
        checks["selected_material_text"] = all(
            by_id[uid]["translated_text"] == (proposals[uid]["corrected_text"] if choice == "proposal"
                                             else by_id[uid]["machine_translated_text"])
            for uid, choice in inputs["expected_material_choices"].items())
        checks["unchanged_context"] = all(by_id[uid]["translated_text"] == by_id[uid]["machine_translated_text"]
                                          for uid in ("event-00001", "event-00003"))
        # Tie behavior is retained as a separate semantic finding, not used to
        # erase a genuine material error or force exact stylistic output.
        write("choices.json", {"choices": choices, "terms": sorted(terms),
                               "equivalent_kept_original": choices["event-00005"] == "original"})
        if checks["complete"]:
            class NoCalls:
                def complete(self, **kw):
                    raise AssertionError("completed current-version state attempted inference")
            before = checkpoint.read_bytes()
            resumed, receipt = review.review_translated_utterances(
                rows, source_language=language, config=config, text_client=NoCalls(),
                checkpoint_path=checkpoint, resume=True)
            write("resume-summary.json", receipt)
            checks["current_resume"] = resumed == selected and receipt["api_calls"] == 0
            checks["checkpoint_stable"] = digest(json.loads(before)) == digest(json.loads(checkpoint.read_bytes()))
            contract = {"source": {"path": "synthetic.wav", "duration_s": 40.0},
                        "source_language": language, "utterances": selected, "translation_review": report}
            write("translated.contract.json", contract)
            cfg = SubtitleConfig(ass_layout="standard")
            first = render_subtitles(contract, output_dir=output/"first", episode_stem="control", config=cfg)
            second = render_subtitles(contract, output_dir=output/"second", episode_stem="control", config=cfg)
            write("render-first.json", first)
            write("render-second.json", second)
            checks["render_repeat"] = (first["cue_lineage"] == second["cue_lineage"]
                                       and first["srt_cue_lineage"] == second["srt_cue_lineage"]
                                       and all(Path(first["outputs"][fmt]).read_bytes() ==
                                               Path(second["outputs"][fmt]).read_bytes() for fmt in ("srt","ass")))
            for fmt, key in (("srt", "srt_cue_lineage"), ("ass", "cue_lineage")):
                lineage = first[key]
                checks[fmt+"_ownership"] = (set(r["occurrence_id"] for r in lineage) == set(by_id)
                    and all(r["disposition"] == "displayed" and
                            " ".join(r["text"].split()) ==
                            " ".join(by_id[r["occurrence_id"]]["translated_text"].split()) for r in lineage))
    finally:
        write("requests.json", requests)
        write("wire.json", wire)
        write("checks.json", {"checks": checks, "actual_http_entities": len(wire),
                              "elapsed_s": time.monotonic() - started, "synthetic": True})
    return bool(wire) and bool(checks) and all(checks.values())
