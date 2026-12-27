"""Compact immutable episode context and source-cited discourse hints."""
from __future__ import annotations

import hashlib
import json
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def source_first_projection(context, target_ids):
    """Keep dialogue geometry and neighbor context, but hide target primary MT.

    The full bilingual projection is still the comparison/checkpoint context.
    This derived projection belongs only to source-first and supplementary
    proposals. A null provisional English cell is deliberately withheld,
    not a missing source occurrence or a blank translation candidate.
    """
    if context is None:
        return None
    columns = context["columns"]
    english = columns.index("provisional_english")
    identifiers = columns.index("id")
    withheld = set(target_ids)
    dialogue = []
    for source in context["dialogue"]:
        row = list(source)
        if row[identifiers] in withheld:
            row[english] = None
        dialogue.append(row)
    return {**context, "dialogue": dialogue,
            "target_primary_english_withheld": True}


class RecordingContext:
    """Complete dialogue where admitted; explicitly bounded subsets otherwise.

    UTF-8 bytes are a conservative input-size proxy, not tokenizer receipts.
    The caller reserves separate headroom for prompts, schemas and completion.
    """
    def __init__(self, rows, mode, max_bytes):
        if mode not in ("english", "bilingual"):
            raise ValueError("Unsupported review context representation")
        if type(max_bytes) is not int or not 1024 <= max_bytes <= 180000:
            raise ValueError("Review context budget must be 1024..180000 UTF-8 bytes")
        self.mode = mode
        self.max_bytes = max_bytes
        self.rows = []
        for i, row in enumerate(rows):
            self.rows.append({
                "id": str(row.get("utterance_id") or row.get("id") or f"utt-{i:04d}"),
                "speaker": row.get("speaker_id") or row.get("global_speaker_id"),
                "interval": [row.get("source_start"), row.get("source_end")],
                "source": str(row.get("source_text") or ""),
                "english": str(row.get("machine_translated_text") or ""),
            })
        self.identity = digest(self.rows)

    def for_targets(self, start, end):
        bilingual = self.mode == "bilingual"
        def render(i):
            row = self.rows[i]
            return [row["id"], row["speaker"], *row["interval"],
                    *([row["source"]] if bilingual else []), row["english"]]
        records = [render(i) for i in range(len(self.rows))]
        # Reserve envelope overhead, not only the encoded row data.
        available = self.max_bytes - 512
        sizes = [len(encode(row).encode()) + 1 for row in records]
        if sum(sizes) <= available:
            selected = list(range(len(records)))
        else:
            # Keep whole observations, both preceding and following. Detailed
            # targets/local evidence are supplied separately even if omitted here.
            selected = []
            for i in sorted(range(len(records)),
                            key=lambda i: (max(start-i, i-end+1, 0), i)):
                if sizes[i] <= available:
                    selected.append(i)
                    available -= sizes[i]
            selected.sort()
        return {"representation": self.mode,
                "coverage": "complete" if len(selected) == len(records) else "bounded",
                "total_occurrences": len(records), "included_occurrences": len(selected),
                "columns": ["id", "speaker", "start", "end",
                            *(["source"] if bilingual else []), "provisional_english"],
                "dialogue": [records[i] for i in selected]}


# Every nominated term carries a structured advisory interpretation, not an
# independently confirmed identity. The collection itself may be empty.
INTERPRETATION_SCHEMA = {"type":"object","properties":{
    "kind":{"type":"string","enum":["entity","title","referent","term"]},
    "sense":{"type":"string"},"referent":{"type":"string"},
    "confidence":{"type":"string","enum":["tentative","supported"]},
    "basis":{"type":"string"},"source_alternative":{"type":"string"},
    "mentions":{"type":"array","maxItems":4,"items":{"type":"object","properties":{
        "source":{"type":"string"},"reference_id":{"type":"string"},
        "relation":{"type":"string","enum":["alias","context"]}},
        "required":["source","reference_id","relation"],"additionalProperties":False}}},
    "required":["kind","sense","referent","confidence","basis","source_alternative","mentions"],
    "additionalProperties":False}


def _bounded_text(value, maximum, *, empty=False):
    return isinstance(value,str) and len(value)<=maximum and (empty or bool(value.strip()))


TERM_LIMITS = {"source":80,"english":100}
SENSE_LIMITS = {"sense":300,"referent":120,"basis":300,"source_alternative":80}
TERM_LIMIT_GUIDANCE = (
    "Keep each discourse term within these character limits: source 80, english 100, sense 300, "
    "referent 120, basis 300, source_alternative 80. Longer or incomplete entries are discarded. ")


def structured_term_defect(term):
    """Name the first defect in one optional advisory, or None if complete.

    This checks the generation shape, not semantic reference links. A complete
    advisory with an unsupported link is not malformed English or an invalid
    caption citation. Its evidence admission is independent.
    """
    if not isinstance(term,dict) or set(term)!={"source","english","reference_ids","interpretation"}:
        return "incomplete_term"
    for field,limit in TERM_LIMITS.items():
        if not _bounded_text(term[field],limit):
            return "invalid_or_overlong_"+field
    refs=term["reference_ids"]
    if (not isinstance(refs,list) or not 1<=len(refs)<=4
            or any(not isinstance(ref,str) or not ref.strip() for ref in refs)):
        return "invalid_reference_ids"
    info=term["interpretation"]
    if (not isinstance(info,dict) or set(info)!=set(INTERPRETATION_SCHEMA["required"])
            or info["kind"] not in ("entity","title","referent","term")
            or info["confidence"] not in ("tentative","supported")):
        return "incomplete_interpretation"
    for field,limit in SENSE_LIMITS.items():
        empty=field=="source_alternative" or field=="referent" and info["kind"]=="term"
        if not _bounded_text(info[field],limit,empty=empty):
            return "invalid_or_overlong_"+field
    mentions=info["mentions"]
    if (not isinstance(mentions,list) or len(mentions)>4
            or any(not isinstance(m,dict) or set(m)!={"source","reference_id","relation"}
                   or not _bounded_text(m["source"],80) or not isinstance(m["reference_id"],str)
                   or not m["reference_id"].strip() or m["relation"] not in ("alias","context")
                   for m in mentions)):
        return "invalid_mentions"
    return None


def structured_term_shape(term):
    return structured_term_defect(term) is None


def admit_discourse_terms(item):
    """Withdraw only defective optional advisories; never the owning translation.

    Deterministic, so resume and replay reproduce the same withdrawals from the
    exact stored response.
    """
    terms=item["discourse_terms"]
    if not isinstance(terms,list):
        return {**item,"discourse_terms":[],
                "withdrawn_discourse_terms":[{"index":None,"reason":"invalid_collection"}]}
    kept,withdrawn=[],[]
    for index,term in enumerate(terms):
        reason=structured_term_defect(term) or ("over_term_limit" if len(kept)==4 else None)
        if reason is None:
            kept.append(term)
        else:
            withdrawn.append({"index":index,"reason":reason})
    if not withdrawn:
        return item
    return {**item,"discourse_terms":kept,"withdrawn_discourse_terms":withdrawn}


def _interpretation(term, item, target, all_rows):
    info=term["interpretation"]
    anchored=set()
    for mention in info["mentions"]:
        ref=mention["reference_id"]
        # The target is already bound by the proposal; requiring it again in
        # the external support list rejects legitimate local context mentions.
        # Every other mention still requires an explicit source occurrence
        # reference. A visual caption ID is never a source occurrence ID.
        if ref==target["utterance_id"]:
            row=target
        elif ref in term["reference_ids"] and ref in all_rows:
            row=all_rows[ref]
        else:
            return None
        if mention["source"] not in row["source_text"]:
            return None
        anchored.add(ref)
    if any(term["source"] not in all_rows[ref]["source_text"] and ref not in anchored
           for ref in term["reference_ids"]):
        return None
    alternative=info["source_alternative"]
    cited=[]
    if alternative:
        # Alternative literal must be actually observed and explicitly used
        # by this occurrence's admitted supplementary proposal.
        cited=[v["caption_id"] for v in item.get("caption_observations_used",[])
               if v.get("source_language_match") is True and v.get("text_kind")=="dialogue_caption"
               and target["utterance_id"] in v.get("related_occurrence_ids",[])
               and alternative in v.get("literal_text","")]
        if not cited:
            return None
    return {"interpretation":info,"caption_evidence_ids":sorted(set(cited)),
            "evidence_status":"advisory_model_interpretation_not_identity_confirmation"}


def supported_terms(item, target, all_rows):
    """Validate literal citations; a model's accepted term is still advisory."""
    from nvidia_transcribe.source_track import contradicts_term

    result = []
    for term in item.get("discourse_terms", []):
        if not structured_term_shape(term):
            continue
        source, english, refs = term["source"], term["english"], term["reference_ids"]
        if (not isinstance(source, str) or not 1 <= len(source.strip()) <= 80
                or source not in target["source_text"]
                or contradicts_term(target, source)
                or not isinstance(english, str) or not 1 <= len(english.strip()) <= 100
                or not re.search(r"(?<!\w)"+re.escape(english.casefold())+r"(?!\w)",
                                 item["corrected_text"].casefold())
                or not isinstance(refs, list) or not 1 <= len(refs) <= 4
                or any(not isinstance(ref,str) or ref not in all_rows for ref in refs)):
            continue
        structured=_interpretation(term,item,target,all_rows)
        if structured is None:
            continue
        # A distinct, occurrence-owned caption is a second evidence channel.
        # Self-only citations without that actual alternate literal are not
        # sufficient to propagate an interpretation to subsequent batches.
        if not any(ref!=target["utterance_id"] for ref in refs) and not structured["caption_evidence_ids"]:
            continue
        result.append({"source": source, "english": english,
                       "reference_ids": sorted(set(refs)), "accepted_target_id": target["utterance_id"],
                       "status": "advisory_translation_interpretation",**structured})
    return result[:4]


def term_applies(term, t):
    """Literal/citation relevance, not proof of same sense or identity."""
    info=term.get("interpretation") or {}
    # A pronoun/referent hypothesis belongs to cited contextual occurrences;
    # do not propagate it just because the same pronoun appears elsewhere.
    if info.get("kind")=="referent":
        return t["utterance_id"] in term["reference_ids"]
    aliases=[m["source"] for m in info.get("mentions",[]) if m["relation"]=="alias"]
    alternative=info.get("source_alternative") if term.get("caption_evidence_ids") else None
    return (t["utterance_id"] in term["reference_ids"] or
            any(literal and literal in t["source_text"]
                for literal in [term["source"],*aliases,alternative]))


def relevant_terms(ledger, targets, limit=32, max_bytes=16000):
    # Never apply a global string replacement.
    relevant = [term for term in ledger if any(term_applies(term,t) for t in targets)]
    # Collapse repeated equal interpretations while preserving competing senses
    # and their exact accepted occurrences. Do not let frequent repetitions evict
    # every distinct term in the current target batch.
    grouped = {}
    for term in relevant:
        info=term.get("interpretation")
        # Collapse repeated identical semantic descriptions, not competing
        # senses. Preserve each bounded supporting record, not a guessed merge.
        key = (term["source"],term["english"].casefold(),
               tuple(info[k].strip().casefold() for k in
                     ("kind","sense","referent","source_alternative")) if info else None)
        prior = grouped.get(key)
        ids = [*(prior["accepted_target_ids"] if prior else []),
               *([term["accepted_target_id"]] if term["accepted_target_id"] is not None else [])]
        record={**term,"accepted_target_ids":list(dict.fromkeys(ids))[-8:]}
        # A prior-episode series rendering has no occurrence in this recording.
        if info and term["accepted_target_id"] is not None:
            context={"accepted_target_id":term["accepted_target_id"],"reference_ids":term["reference_ids"],
                     "interpretation":info,"caption_evidence_ids":term["caption_evidence_ids"]}
            contexts=[*(prior.get("supporting_contexts",[]) if prior else [])]
            if context not in contexts:
                contexts.append(context)
            record["supporting_contexts"]=contexts[-4:]
        grouped[key]=record
    # Keep the advisory projection bounded independently of recording context.
    # Whole records only; do not truncate evidence anchors or alias literals.
    selected=[]
    remaining=max_bytes
    for record in reversed(list(grouped.values())):
        size=len(encode(record).encode("utf-8"))+1
        if size<=remaining and len(selected)<limit:
            selected.append(record)
            remaining-=size
    return list(reversed(selected))
