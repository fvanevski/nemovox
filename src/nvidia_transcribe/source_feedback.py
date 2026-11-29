"""One bounded source feedback pass from actual contextual review observations.

Source fragments nominate localized substitutions, not whole-event replacement.
Independent speech is required; neither caption nor contextual inference alone
admits words. No inferred character times or speaker mappings.
"""
from __future__ import annotations

from copy import deepcopy
from difflib import SequenceMatcher
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from nvidia_transcribe import source_recovery as p
from nvidia_transcribe.recording_context import digest as review_digest
from nvidia_transcribe.review_execution import visual_digest

POLICY = "contextual-source-feedback/v1"
MAX_CROPS = 4
MAX_SECONDS = 48
MAX_EVENT_S = 16
SHA = re.compile(r"[0-9a-f]{64}\Z")
# Individual CJK/kana characters; contiguous words in spaced scripts. Retain
# original string offsets (never use normalized offsets to splice raw text).
TOKEN = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]|(?:(?![\u3400-\u9fff\u3040-\u30ff])[^\W_])+(?:['’](?:(?![\u3400-\u9fff\u3040-\u30ff])[^\W_])+)*")


def tokens(text):
    return [(unicodedata.normalize("NFC", m.group()).casefold(), m.start(), m.end())
            for m in TOKEN.finditer(text)]


def keys(text):
    return [v[0] for v in tokens(text)]


def sha_value(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def align_fragment(source, fragment):
    """Return unique best contiguous token correspondence, not a time alignment.

    Allow bounded local substitutions with exact surrounding anchors. The
    longest matching context wins; equal-best placements abstain. No pure
    insertion/deletion or unanchored single-word replacement is admitted.
    """
    src, alt = tokens(source), tokens(fragment)
    x, y = [t[0] for t in src], [t[0] for t in alt]
    if not 3 <= len(y) <= 120 or len(x) > 180 or len(y) > len(x)+4:
        return None
    best = []
    score = None
    for lo in range(len(x)):
        for hi in range(lo+max(2,len(y)-4), min(len(x),lo+len(y)+4)+1):
            match = SequenceMatcher(None,x[lo:hi],y,autojunk=False)
            ops = match.get_opcodes()
            # SequenceMatcher can choose one of several repeated anchors.
            # Reverse traversal must give the same disputed token spans.
            reverse=SequenceMatcher(None,x[lo:hi][::-1],y[::-1],autojunk=False)
            forward_edits=[(a,b,c,d) for tag,a,b,c,d in ops if tag!="equal"]
            reverse_edits=[(hi-lo-b,hi-lo-a,len(y)-d,len(y)-c)
                           for tag,a,b,c,d in reversed(reverse.get_opcodes()) if tag!="equal"]
            if forward_edits!=reverse_edits:
                continue
            equal = sum(b-a for tag,a,b,c,d in ops if tag=="equal")
            if equal < 2 or match.ratio() < .5 or not any(
                    tag=="equal" and b-a>=2 for tag,a,b,c,d in ops):
                continue
            if any(tag not in ("equal","replace") or tag=="replace" and
                   (max(b-a,d-c)>4 or min(b-a,d-c)<1) for tag,a,b,c,d in ops):
                continue
            # Ranking is geometry-free lexical correspondence. Prefer exact
            # matches, then context, then minimal edit distance.
            rank=(match.ratio(),equal,-sum(max(b-a,d-c) for tag,a,b,c,d in ops if tag!="equal"))
            if score is not None and rank < score:
                continue
            edits=[]
            for tag,a,b,c,d in ops:
                if tag!="replace":
                    continue
                start,end=src[lo+a][1],src[lo+b-1][2]
                replacement=fragment[alt[c][1]:alt[d-1][2]]
                if "\n" in replacement or "\r" in replacement:
                    break
                edits.append({"start":start,"end":end,"before":source[start:end],
                              "after":replacement,"tokens":y[c:d]})
            else:
                item={"token_start":lo,"token_end":hi,"edits":edits,
                      "equal_spans":[[src[lo+a][1],src[lo+b-1][2]]
                                     for tag,a,b,c,d in ops if tag=="equal"]}
                if score is None or rank>score:
                    best,score=[item],rank
                elif item not in best:
                    best.append(item)
    return best[0] if len(best)==1 else None


def edit_key(edit):
    return (edit["start"],edit["end"],tuple(edit["tokens"]))


def fragment_alignments(source, fragments):
    # Each actual segment and each contiguous ordered group (up to four).
    # The separator is synthetic only for lexical matching; replacements
    # spanning segment boundaries are not allowed to introduce it.
    out=[]
    for i in range(len(fragments)):
        for j in range(i+1,min(len(fragments),i+4)+1):
            parts=fragments[i:j]
            if any(a["end"]>b["start"]+.001 or b["start"]-a["end"]>3
                   for a,b in zip(parts,parts[1:])):
                continue
            txt="\n".join(x["text"] for x in parts)
            alignment=align_fragment(source,txt)
            if alignment is not None and alignment not in out:
                out.append(alignment)
    return out


def acoustic_fragments(rows, iv):
    """A crop is not one linguistic unit. Admit ordered local segments only."""
    result=[]
    for r in rows:
        span=p.interval(r)
        if (not span or not iv[0]-.001<=span[0]<span[1]<=iv[1]+.001
                or not isinstance(r.get("source_text"),str) or not keys(r["source_text"])):
            continue
        result.append({"start":span[0],"end":span[1],"text":r["source_text"]})
    result.sort(key=lambda r:(r["start"],r["end"]))
    return result


def receipt_fragments(contract, receipt, row):
    """Read only authenticated literal or same-model speech observations."""
    uid=row["id"]
    iv=p.interval(row)
    provider=receipt.get("provider") or {}
    request=receipt.get("request") or {}
    kind=receipt.get("kind")
    if (receipt.get("status")!="observed" or receipt.get("independently_confirmed") is not False
            or request.get("kind")!=kind or request.get("reference_id")!=uid
            or provider.get("media_sha256")!=contract["source"]["content_sha256"]
            or provider.get("source_language")!=contract["source_language"]
            or provider.get("selected_audio_stream")!=contract["source"]["selected_audio_stream"]
            or provider.get("duration_s")!=contract["native_dialogue"]["decoded_duration_s"]
            or provider.get("selected_source_sha256") != (
                contract["source_interpretation"]["selected_source_sha256"]
                if contract["source_interpretation"]["decisions"] else None)
            or not provider.get("available") or not provider.get("enabled")
            or receipt.get("target_id") not in {r["id"] for r in contract["utterances"]}):
        return []
    if kind=="visual":
        stream=receipt.get("visual_stream") or {}
        if (not provider.get("visual_resource") or stream.get("selector")!="0:V:0"
                or type(stream.get("container_index")) is not int
                or receipt.get("observation_sha256")!=visual_digest(receipt)):
            return []
        frames=receipt.get("frames",[])
        by_frame={f["id"]:f for f in frames}
        limit=provider.get("max_frames")
        if (type(limit) is not int or not 3<=limit<=8
                or not 1<=len(frames)<=limit or len(by_frame)!=len(frames)
                or any(not sha_value(f.get("sha256")) or not finite(f.get("requested_seek_s"))
                       or not 0<=f["requested_seek_s"]<=provider["duration_s"] for f in frames)):
            return []
        absent=set(receipt.get("caption_absent_frame_ids",[]))
        if not absent<=set(by_frame):
            return []
        records={}
        occupied={}
        for lit in receipt.get("visible_text",[]):
            if lit.get("text_kind")!="dialogue_caption":
                continue
            ids=lit.get("frame_ids",[])
            if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(by_frame):
                return []
            inside=[fid for fid in ids if iv[0]<=by_frame[fid]["requested_seek_s"]<iv[1]]
            if not inside:
                continue
            if (lit.get("source_language_match") is not True or lit.get("uncertainty")!=""
                    or lit.get("related_occurrence_ids")!=[uid]
                    or lit.get("reference_occurrence_id")!=uid
                    or lit.get("independently_confirmed") is not False
                    or lit.get("frame_sha256")!=[by_frame[fid]["sha256"] for fid in ids]
                    or len(inside)!=len(ids) or absent.intersection(ids)
                    or not isinstance(lit.get("literal_text"),str) or not keys(lit["literal_text"])):
                return []
            text=lit["literal_text"]
            for fid in ids:
                if fid in occupied and occupied[fid]!=text:
                    return []
                occupied[fid]=text
            rec=records.setdefault(text,[])
            rec.extend(by_frame[fid]["requested_seek_s"] for fid in ids)
        out=sorted(({"text":text,"start":min(times),"end":max(times)}
                    for text,times in records.items()),key=lambda r:r["start"])
        if any(a["end"]>=b["start"] for a,b in zip(out,out[1:])):
            return []
        return out
    if kind=="acoustic":
        fields=("crop_offset_s","requested_crop_end_s","crop_sha256","observations",
                "model_receipt","native_dialogue")
        body={k:receipt.get(k) for k in fields}
        lo,hi=body["crop_offset_s"],body["requested_crop_end_s"]
        if (not provider.get("acoustic_resource") or not sha_value(body["crop_sha256"])
                or not finite(lo) or not finite(hi) or not 0<=lo<=iv[0]<iv[1]<=hi<=provider["duration_s"]
                or hi-lo>30 or receipt.get("observation_sha256")!=review_digest(body)):
            return []
        native=body["native_dialogue"] or {}
        model=body["model_receipt"] or {}
        if (model.get("adapter")!="moss_events" or native.get("schema")!="nemovox-native-dialogue/v1"
                or native.get("event_count")!=len(body["observations"])
                or not sha_value(native.get("generation_sha256"))
                or not sha_value(native.get("audio_sha256"))):
            return []
        projected=[]
        for i,item in enumerate(body["observations"]):
            span=item.get("crop_interval")
            absolute=item.get("absolute_interval")
            if span==[None,None] and absolute==[None,None]:
                continue
            if (not isinstance(span,list) or len(span)!=2 or not all(finite(v) for v in span)
                    or not 0<=span[0]<span[1]<=hi-lo+.01
                    or absolute!=[lo+span[0],lo+span[1]]):
                return []
            projected.append({"id":str(i),"source_text":item["source"],
                              "source_start":absolute[0],"source_end":absolute[1]})
        fragments=acoustic_fragments(projected,iv)
        return [] if any(a["end"]>b["start"]+.001 for a,b in zip(fragments,fragments[1:])) else fragments
    return []


def plan(contract, receipts, tracks):
    """Reuse ordinary review nominations; bound only additional CPU challenges."""
    ledger=contract["source_interpretation"]
    native={r["id"]:r for r in ledger["native_utterances"]}
    duration=contract["native_dialogue"]["decoded_duration_s"]
    speech=p.union(tracks["speech"],duration)
    noise=p.union([*tracks["singing"],*ledger["acquisition"]["overlap_intervals"]],duration)
    music=p.union(tracks["music"],duration)
    rows=contract["utterances"]
    by_id={r["id"]:r for r in rows}
    nominations={}
    for receipt in receipts:
        uid=(receipt.get("request") or {}).get("reference_id")
        row=by_id.get(uid)
        if row is None or uid not in native or row.get("source_lineage") or row["source_text"]!=native[uid]["source_text"]:
            continue
        iv=p.interval(row)
        if (not iv or not 1<=iv[1]-iv[0]<=MAX_EVENT_S
                or p.covered(iv,speech)<.7*(iv[1]-iv[0])
                or p.covered(iv,noise)>.1*(iv[1]-iv[0])
                or any(r["id"]!=uid and p.overlap(iv,p.interval(r))>.05 for r in rows)):
            continue
        fragments=receipt_fragments(contract,receipt,row)
        alignments=fragment_alignments(row["source_text"],fragments)
        edits={}
        for al in alignments:
            for e in al["edits"]:
                edits[edit_key(e)]=e
        if not edits:
            continue
        entry=nominations.setdefault(uid,{"id":uid,
            "start_sample":round(iv[0]*p.RATE),"end_sample":round(iv[1]*p.RATE),
            "music_fraction":p.covered(iv,music)/(iv[1]-iv[0]),"observations":[]})
        observation={"receipt_sha256":p.digest(receipt),"kind":receipt["kind"],"alignments":alignments}
        if observation not in entry["observations"]:
            entry["observations"].append(observation)
    selected,deferred=[],[]
    used=0
    for row in rows:
        entry=nominations.get(row["id"])
        if entry is None:
            continue
        size=entry["end_sample"]-entry["start_sample"]
        if size>0 and len(selected)<MAX_CROPS and used+size<=MAX_SECONDS*p.RATE:
            selected.append(entry)
            used+=size
        else:
            deferred.append(entry)
    return {"selected":selected,"deferred":deferred}


def conflicts(alignment, edit):
    for other in alignment["edits"]:
        if (other["start"]<edit["end"] and edit["start"]<other["end"]
                and edit_key(other)!=edit_key(edit)):
            return True
    return any(a<=edit["start"] and edit["end"]<=b for a,b in alignment["equal_spans"])


def adjudicate(contract, planned, independent):
    """Require independent localized agreement and no contradictory alignment."""
    rows=deepcopy(contract["utterances"])
    by_id={r["id"]:r for r in rows}
    decisions=[]
    audit=[]
    if set(independent)!={n["id"] for n in planned["selected"]}:
        raise ValueError("Independent feedback inventory mismatch")
    for target in planned["selected"]:
        uid=target["id"]
        row=by_id[uid]
        source=row["source_text"]
        raw=independent[uid]
        expected=(target["end_sample"]-target["start_sample"])/p.RATE
        if raw["duration_s"]!=round(expected,6) or raw["language"]!=contract["source_language"]:
            raise ValueError("Independent feedback duration/language mismatch")
        from nvidia_transcribe.source_recovery_runtime import project
        projected,rejected=project(raw["segments"],target,independent=True)
        good=[r for r in projected if -.85<=r["avg_logprob"] and 0<=r["no_speech_prob"]<=.35
              and p.looks_source(r["source_text"],contract["source_language"])]
        iv=[target["start_sample"]/p.RATE,target["end_sample"]/p.RATE]
        fragments=acoustic_fragments(good,iv)
        # Overlapping independent segments are ambiguous, not separate votes.
        acoustic=([] if any(a["end"]>b["start"]+.001 for a,b in zip(fragments,fragments[1:]))
                  else fragment_alignments(source,fragments))
        nominations=[a for obs in target["observations"] for a in obs["alignments"]]
        possible={edit_key(e):e for a in nominations for e in a["edits"]}
        acoustic_keys={edit_key(e) for a in acoustic for e in a["edits"]}
        accepted=[]
        for key,edit in possible.items():
            if key not in acoustic_keys or any(conflicts(a,edit) for a in [*acoustic,*nominations]):
                continue
            if any(o["start"]<edit["end"] and edit["start"]<o["end"]
                   and edit_key(o)!=key for o in possible.values()):
                continue
            accepted.append(edit)
        accepted.sort(key=lambda e:e["start"])
        audit.append({"id":uid,"nominated_edits":list(possible.values()),
                      "independent_alignments":acoustic,"rejected_segments":rejected,
                      "accepted_edits":accepted})
        if not accepted:
            continue
        selected=source
        for e in reversed(accepted):
            selected=selected[:e["start"]]+e["after"]+selected[e["end"]:]
        row["source_text"]=selected
        row["source_lineage"]={"policy":p.POLICY,"kind":"corroborated_lexical_correction",
            "native_occurrence_ids":[uid],"native_interval":p.interval(row),
            "native_speaker_id":row["speaker_id"],"timing_status":"unchanged_native_segment",
            "speaker_status":"native_label_unverified",
            "evidence":{"feedback_policy":POLICY,"target_sha256":p.digest(target),
                        "independent_sha256":p.digest(raw),"edits":accepted}}
        decisions.append({"kind":"lexical_correction","native_id":uid,"interpreted_ids":[uid]})
    return rows,decisions,audit


def apply_feedback(contract, *, receipts, tracks, independent, planned, acquisition):
    """Extend the existing ledger; return unchanged source on abstention."""
    from nvidia_transcribe import source_recovery_runtime as rt
    rt.validate_interpretation(contract)
    if planned!=plan(contract,receipts,tracks):
        raise ValueError("Source feedback plan mismatch")
    rows,decisions,audit=adjudicate(contract,planned,independent)
    record={"policy":POLICY,"prior_selected_sha256":contract["source_interpretation"]["selected_source_sha256"],
            "receipts":receipts,"tracks":tracks,"plan":planned,"independent":independent,
            "acquisition":acquisition,"audit":audit}
    if not decisions:
        return contract,{"status":"no_admission","record":record}
    ledger=contract["source_interpretation"]
    base={**contract,"utterances":ledger["native_utterances"]}
    prior=deepcopy(ledger["acquisition"])
    if "contextual_feedback" in prior:
        raise ValueError("Only one source feedback pass is supported")
    prior["contextual_feedback"]={"record":record,"sha256":p.digest(record)}
    # build_interpretation checks the old quality summary if present; remove
    # only while materializing, then restore with synchronized decisions.
    quality=deepcopy(base.pop("source_quality",{}))
    out=rt.build_interpretation(base,rows,[*ledger["decisions"],*decisions],acquisition=prior)
    quality.update(applied_corrections=len(out["source_interpretation"]["decisions"]),
                   selected_source_sha256=out["source_interpretation"]["selected_source_sha256"])
    quality["source_recovery"]={**quality.get("source_recovery",{}),
        "decisions":out["source_interpretation"]["decisions"],"contextual_feedback_count":len(decisions)}
    out["source_quality"]=quality
    rt.validate_interpretation(out)
    return out,{"status":"admitted","record":record}


def validate_feedback(contract, base, ledger):
    """Re-derive every localized decision offline from retained observations."""
    from nvidia_transcribe.source_recovery_runtime import row_projection
    decisions=[d for d in ledger["decisions"] if d["kind"]=="lexical_correction"]
    wrapped=ledger["acquisition"].get("contextual_feedback")
    if not decisions and wrapped is None:
        return
    if not decisions or not isinstance(wrapped,dict) or p.digest(wrapped["record"])!=wrapped["sha256"]:
        raise ValueError("Source feedback evidence missing or corrupted")
    record=wrapped["record"]
    if record.get("policy")!=POLICY:
        raise ValueError("Unsupported source feedback policy")
    native={r["id"]:r for r in base["utterances"]}
    ids={d["native_id"] for d in decisions}
    before=[native[r["id"]] if r["id"] in ids or not r.get("source_lineage") else r
            for r in contract["utterances"]]
    prior=deepcopy(ledger)
    prior["decisions"]=[d for d in ledger["decisions"] if d["kind"]!="lexical_correction"]
    del prior["acquisition"]["contextual_feedback"]
    prior["selected_source_sha256"]=p.digest(row_projection(before))
    if prior["selected_source_sha256"]!=record["prior_selected_sha256"]:
        raise ValueError("Source feedback prior identity mismatch")
    previous={**contract,"utterances":before,"source_interpretation":prior}
    expected_plan=plan(previous,record["receipts"],record["tracks"])
    if expected_plan!=record["plan"]:
        raise ValueError("Source feedback plan does not replay")
    acq=record["acquisition"]
    recovery_binding=acq["recovery_binding"]
    activity=acq["activity"]
    worker_key=acq["worker_key"]
    expected_key={"identity":acq["worker_identity"],"inputs":{"language":base["source_language"],
                   "item_ids":[n["id"] for n in expected_plan["selected"]]},
                  "pcm_sha256":acq["crop_sha256"]}
    if (p.digest(recovery_binding)!=prior["acquisition"]["binding_sha256"]
            or recovery_binding["source_identity"]!=ledger["native_source_identity"]
            or recovery_binding["activity_identity"]!=p.digest(activity)
            or activity["audio_sha256"]!=base["native_dialogue"]["audio_sha256"]
            or activity["decoded_duration_s"]!=base["native_dialogue"]["decoded_duration_s"]
            or activity["event_intervals"]!=record["tracks"]
            or recovery_binding["resources"]["source_challenger"]!=acq["worker_identity"]
            or worker_key!=expected_key
            or acq["worker_raw_sha256"]!=p.digest({"device":"cpu","result":record["independent"]})):
        raise ValueError("Source feedback original recovery/worker binding mismatch")
    if (acq["parent_audio_sha256"]!=base["native_dialogue"]["audio_sha256"]
            or acq["media_sha256"]!=base["source"]["content_sha256"]
            or acq["stream"]!=base["source"]["selected_audio_stream"]
            or set(acq["crop_sha256"])!={n["id"] for n in expected_plan["selected"]}
            or not all(sha_value(v) for v in acq["crop_sha256"].values())
            or not acq.get("worker_identity")):
        raise ValueError("Source feedback acquisition identity mismatch")
    if any(r.get("status")=="observed" and r.get("kind")=="acoustic"
           and (r.get("model_receipt") or {}).get("resource_identity")!=recovery_binding["resources"]["asr"]
           for r in record["receipts"]):
        raise ValueError("Source feedback acoustic resource identity mismatch")
    rows,expected,audit=adjudicate(previous,expected_plan,record["independent"])
    if (expected!=decisions or audit!=record["audit"]
            or row_projection(rows)!=row_projection(contract["utterances"])):
        raise ValueError("Source feedback decision mismatch")
    for row in contract["utterances"]:
        if row["id"] in ids:
            origin=native[row["id"]]
            for k in ("source_words","source_characters","source_unit_ids","unit_count",
                      "timed_unit_count","untimed_unit_count","alignment_status",
                      "raw_speaker_tag","local_speaker_id","chunk_indices"):
                if row.get(k)!=origin.get(k):
                    raise ValueError("Source feedback changed native observation metadata")


def recover_feedback(contract, *, receipts, media_path, resources, output_dir, resume=True,
                     recovery_input_dir=None):
    """Use the existing recovery worker and exact parent PCM; no new model."""
    from nvidia_transcribe import source_recovery_runtime as rt
    from nvidia_transcribe.media import probe_media, extract_wav_segment
    from nvidia_transcribe.speech_activity import _normalize
    rt.validate_interpretation(contract)
    if not receipts:
        return contract,{"status":"no_nomination","plan":{"selected":[],"deferred":[]}}
    root=Path(output_dir)/"source-recovery"
    input_root=Path(recovery_input_dir)/"source-recovery" if recovery_input_dir is not None else root
    native=contract["native_dialogue"]
    ledger=contract["source_interpretation"]
    original_binding_sha=ledger["acquisition"]["binding_sha256"]
    if not sha_value(original_binding_sha):
        raise ValueError("Invalid source recovery binding identity")
    recovery_binding=rt.read(input_root/original_binding_sha[:32]/"inputs.json")
    if (p.digest(recovery_binding)!=original_binding_sha
            or recovery_binding["source_identity"]!=ledger["native_source_identity"]):
        raise ValueError("Source feedback original recovery binding mismatch")
    activity=rt.read(input_root/"speech-activity.raw.json")
    key=activity["key"]
    if (key["audio_sha256"]!=native["audio_sha256"]
            or key["media_sha256"]!=contract["source"]["content_sha256"]
            or key["stream"]!=contract["source"]["selected_audio_stream"]
            or key["decoded_duration_s"]!=native["decoded_duration_s"]):
        raise ValueError("Source feedback activity identity mismatch")
    normalized=_normalize(activity["raw"],duration=native["decoded_duration_s"],
                           audio_sha=native["audio_sha256"],identity=key["resource"])
    if (normalized!=activity["activity"]
            or p.digest(normalized)!=recovery_binding["activity_identity"]):
        raise ValueError("Source feedback activity receipt mismatch")
    tracks=normalized["event_intervals"]
    # The original review provider is bound to the selected source. A
    # same-model crop also must use the actual admitted recovery ASR identity.
    for receipt in receipts:
        if (receipt.get("status")=="observed" and receipt.get("kind")=="acoustic"
                and (receipt.get("model_receipt") or {}).get("resource_identity")
                    != recovery_binding["resources"]["asr"]):
            raise ValueError("Source feedback acoustic resource identity mismatch")
    planned=plan(contract,receipts,tracks)
    if not planned["selected"]:
        return contract,{"status":"no_nomination","plan":planned}
    resource=resources["source_challenger"]
    identity=rt.worker_identity(resource)
    if (resource.adapter!="whisper_challenger"
            or identity!=recovery_binding["resources"]["source_challenger"]):
        raise ValueError("Source feedback independent worker identity changed")
    binding={"policy":POLICY,"source":contract["source_interpretation"]["selected_source_sha256"],
             "receipts_sha256":p.digest(receipts),"plan":planned,"activity_sha256":p.digest(normalized),
             "worker":identity,"code_sha256":rt.sha(__file__)}
    run=root/("feedback-"+p.digest(binding)[:32])
    run.mkdir(parents=True,exist_ok=True)
    marker=run/"inputs.json"
    if marker.exists() and rt.read(marker)!=binding:
        raise ValueError("Source feedback checkpoint binding mismatch")
    rt.atomic(marker,binding)
    with TemporaryDirectory(prefix="feedback-pcm-",dir=run) as scratch:
        parent=Path(scratch)/"parent.wav"
        media=probe_media(media_path,audio_stream_index=contract["source"]["selected_audio_stream"])
        duration=extract_wav_segment(media.path,start_s=0,duration_s=media.duration_s,
                                    out_wav=parent,audio_stream_index=contract["source"]["selected_audio_stream"])
        if duration!=native["decoded_duration_s"] or rt.sha(parent)!=native["audio_sha256"]:
            raise ValueError("Source feedback parent PCM mismatch")
        items=[]
        for target in planned["selected"]:
            crop=Path(scratch)/(target["id"]+".wav")
            rt.pcm_slice(parent,crop,target["start_sample"],target["end_sample"])
            items.append({"id":target["id"],"path":str(crop)})
        crops={item["id"]:rt.sha(item["path"]) for item in items}
        independent=rt.worker(resource,identity,{"items":items,"language":contract["source_language"]},
                              run/"independent.json",resume)
        if (rt.sha(parent)!=native["audio_sha256"]
                or rt.sha(media_path)!=contract["source"]["content_sha256"]
                or any(rt.sha(item["path"])!=crops[item["id"]] for item in items)):
            raise ValueError("Source feedback media changed during acquisition")
    retained=rt.read(run/"independent.json")
    acquisition={"recovery_binding":recovery_binding,"activity":normalized,
                 "worker_key":retained["key"],"worker_raw_sha256":retained["digest"],
                 "parent_audio_sha256":native["audio_sha256"],
                 "media_sha256":contract["source"]["content_sha256"],
                 "stream":contract["source"]["selected_audio_stream"],"crop_sha256":crops,
                 "worker_identity":identity,"binding_sha256":p.digest(binding)}
    result,summary=apply_feedback(contract,receipts=receipts,tracks=tracks,independent=independent,
                                  planned=planned,acquisition=acquisition)
    rt.atomic(run/"feedback.json",summary)
    return result,summary
