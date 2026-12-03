"""A3 reference-only annotation/alignment helpers. No candidate generation import."""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import math
import re
import unicodedata

MUSIC = "♪♫♬♩"
MODES = {"song", "dialogue", "non_dialogue", "unknown"}
# Fixed before seeing A3 candidate output; not production policy thresholds.
PAD = .25
COVERAGE = .70
COMPETING = .05


def timecode(value):
    m = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)[,.](\d{1,3})", value.strip())
    if not m:
        raise ValueError("Invalid subtitle timestamp: " + value)
    h, minute, sec, fraction = m.groups()
    return int(h)*3600 + int(minute)*60 + int(sec) + int(fraction)/10**len(fraction)


def event(index, start, end, text, style=""):
    s, e = timecode(start), timecode(end)
    if not 0 <= s < e:
        raise ValueError("Invalid cue interval")
    return {"id": f"c{index:05d}", "start": s, "end": e,
            "raw": text, "style": style}


def parse(text, codec):
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    rows = []
    if codec == "subrip":
        for block in re.split(r"\n\s*\n", text.strip()):
            lines = block.splitlines()
            if not lines:
                continue
            if re.fullmatch(r"\d+", lines[0].strip()):
                lines.pop(0)
            if not lines or " --> " not in lines[0]:
                raise ValueError("Malformed SRT block")
            start, end = lines[0].split(" --> ", 1)
            rows.append(event(len(rows)+1, start, end.split()[0], "\n".join(lines[1:])))
    elif codec == "ass":
        section = ""
        fields = None
        for line in text.splitlines():
            if line.strip().startswith("["):
                section = line.strip().casefold()
            if section != "[events]":
                continue
            if line.lower().startswith("format:"):
                fields = [x.strip().lower() for x in line.split(":",1)[1].split(",")]
                if fields[-1] != "text" or len(fields) != len(set(fields)) or not {"start","end","style","text"} <= set(fields):
                    raise ValueError("Unsupported ASS event format")
            elif line.lower().startswith("dialogue:"):
                if fields is None:
                    raise ValueError("ASS event format missing")
                parts = line.split(":",1)[1].lstrip().split(",",len(fields)-1)
                if len(parts) != len(fields):
                    raise ValueError("Malformed ASS dialogue")
                d = dict(zip(fields,parts))
                rows.append(event(len(rows)+1,d["start"],d["end"],d["text"],d["style"].strip()))
    else:
        raise ValueError("Only native SubRip/ASS text tracks are supported")
    if not rows:
        raise ValueError("No subtitle events")
    return rows


def plain(raw):
    # Remove only subtitle formatting, never words or arbitrary bracket text.
    return re.sub(r"</?(?:i|b|u|s|font)(?:\s+[^>]*)?>", "",
                  re.sub(r"\{[^}]*\}", "", raw),
                  flags=re.I).replace(r"\N","\n").replace(r"\n","\n").replace(r"\h"," ")


def normalized(text):
    return "".join(c.casefold() for c in unicodedata.normalize("NFKC", text)
                   if c.isalnum())


def annotate(rows, rules):
    if (not {"styles", "unmarked_dialogue", "basis"} <= set(rules)
            or set(rules)-{"styles","unmarked_dialogue","basis","lyric_marker_mode"}
            or type(rules["unmarked_dialogue"]) is not bool or not rules["basis"].strip()):
        raise ValueError("Explicit audited track convention required")
    marker_mode=rules.get("lyric_marker_mode","paired_each_line")
    if marker_mode not in {"paired_each_line","leading_each_line","paired_block"}:
        raise ValueError("Unrecognized explicit lyric convention")
    if not isinstance(rules["styles"],dict) or not set(rules["styles"].values()) <= MODES:
        raise ValueError("Invalid style roles")
    if set(rules["styles"]) - {r["style"] for r in rows}:
        raise ValueError("Style role references absent style")
    out = []
    for r in rows:
        txt = plain(r["raw"]).strip()
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        marks = [bool(l and l[0] in MUSIC and l[-1] in MUSIC and normalized(l)) for l in lines]
        if marker_mode=="leading_each_line":
            marks=[bool(l and l[0] in MUSIC and normalized(l)) for l in lines]
        elif marker_mode=="paired_block":
            marks=[bool(txt and txt[0] in MUSIC and txt[-1] in MUSIC and normalized(txt))]
        marker = any(c in MUSIC for c in txt)
        mapped = rules["styles"].get(r["style"])
        if re.search(r"\\p[1-9]", r["raw"]) or not normalized(txt):
            mode = "non_dialogue"
        elif mapped == "non_dialogue":
            mode = "non_dialogue"
        elif marker:
            # Mixed marked/unmarked lines or a partial marker are ambiguous.
            mode = "song" if marks and all(marks) and mapped != "dialogue" else "unknown"
        elif mapped is not None:
            mode = mapped
        elif rules["unmarked_dialogue"] and not re.search(r"[\[\]【】]",txt):
            mode = "dialogue"
        else:
            mode = "unknown"
        # Bracketed descriptions are not lexical evidence, even in a dialogue style.
        if re.fullmatch(r"(?:\s*[\[【（(][^\]】）)]+[\]】）)]\s*)+",txt):
            mode = "unknown" if mode != "non_dialogue" else mode
        out.append({**r,"text":txt,"normalized":normalized(txt),"mode":mode,
                    "mode_basis":"explicit_style_or_delimiter" if mode=="song" else
                                 "admitted_convention" if mode=="dialogue" else "conservative"})
    return out


def overlap(span, other):
    return max(0., min(span[1],other[1])-max(span[0],other[0]))


def coverage(span, cues):
    intervals = sorted((max(span[0],r["start"]), min(span[1],r["end"])) for r in cues
                       if overlap(span,(r["start"],r["end"])) > 0)
    total = 0.
    edge = span[0]
    for s,e in intervals:
        total += max(0.,e-max(s,edge))
        edge = max(edge,e)
    return total/(span[1]-span[0])


def groups(cues):
    result = []
    for r in sorted(cues,key=lambda x:(x["start"],x["end"],x["id"])):
        # Overlapping duplicate render layers or simultaneous cues do not
        # manufacture a lexical concatenation. Individual cues still match.
        if (result and result[-1][-1]["end"] <= r["start"]+.03
                and r["start"]-result[-1][-1]["end"] <= .5):
            result[-1].append(r)
        else:
            result.append([r])
    return result


def exact_matches(text, cues, span):
    # Complete normalized recognized occurrence must occur in one admitted cue
    # or consecutive same-mode cues. No fuzzy-only positives or short tokens.
    if len(text)<4:
        return []
    candidates = [[r] for r in cues] + [g for g in groups(cues) if len(g)>1]
    matched = {}
    for g in candidates:
        # Prefer minimal supporting subsequences; avoid credit from unrelated
        # neighboring lyrics merely increasing coverage.
        for i in range(len(g)):
            for j in range(i+1,len(g)+1):
                part=g[i:j]
                joined="".join(r["normalized"] for r in part)
                if text not in joined:
                    continue
                if len(part)>1 and (text in "".join(r["normalized"] for r in part[1:])
                                    or text in "".join(r["normalized"] for r in part[:-1])):
                    continue
                if coverage(span,part) >= COVERAGE:
                    matched[tuple(r["id"] for r in part)]=part
    return list(matched.values())


def align(row, cues, ordinary, same_language, editorial, *, shift=0.):
    start,end=row.get("source_start"),row.get("source_end")
    if (type(start) not in (int,float) or type(end) not in (int,float)
            or not math.isfinite(start) or not math.isfinite(end) or not 0<=start<end):
        return {"label":"other_or_unassessed","modality":"untimed","reference_ids":[]}
    span=(start+shift,end+shift)
    pad=(span[0]-PAD,span[1]+PAD)
    near=[r for r in cues if overlap(pad,(r["start"],r["end"]))>0]
    current=[r for r in near if overlap(span,(r["start"],r["end"]))>COMPETING]
    song=[r for r in near if r["mode"]=="song"]
    spoken=[r for r in near if r["mode"]=="dialogue"]
    txt=normalized(row["source_text"])
    sm=exact_matches(txt,song,span) if same_language else []
    dm=exact_matches(txt,spoken,span) if same_language else []
    # Display time is not an acoustic segmentation. This is intentionally a
    # conservative witness, with competing cues explicitly retained.
    speech_competes=any(r["mode"]=="dialogue" for r in current)
    unknown_competes=any(r["mode"]=="unknown" for r in current)
    song_competes=any(r["mode"]=="song" for r in current)
    ordinary_near=[r for r in ordinary if r["mode"]!="non_dialogue"
                   and overlap(pad,(r["start"],r["end"]))>0]
    modality="unresolved"
    label="other_or_unassessed"
    editorial_status="not_established"
    evidence=sorted({r["id"] for g in sm+dm for r in g})
    if dm and not sm:
        modality="dialogue_linked"
        label="dialogue"
    elif len(sm)==1 and not dm and not speech_competes and not unknown_competes:
        modality="song_linked"
        if ordinary_near:
            editorial_status="ordinary_track_content_present"
            label="mixed_or_uncertain"
        elif not ordinary:
            editorial_status="ordinary_track_unavailable"
        else:
            editorial_status="reference_omitted_song"
            # Positive region-level independent editorial assessment is
            # required in addition to paired-track omission.
            if any(set(r["id"] for r in g)<=set(ed["source_cue_ids"])
                   for g in sm for ed in editorial):
                editorial_status="reference_omitted_song_with_editorial_review"
                label="song_only_ineligible"
    elif sm or dm or speech_competes or (song_competes and unknown_competes):
        modality="conflicting_or_temporal_dialogue_witness"
        label="mixed_or_uncertain"
    elif song_competes:
        modality="song_temporal_only"
    similarity={}
    if same_language and txt:
        for mode in ("song","dialogue"):
            candidates=[r for r in near if r["mode"]==mode and r["normalized"]]
            similarity[mode]=sorted(
                ({"cue_id":r["id"],"ratio":round(SequenceMatcher(None,txt,r["normalized"],autojunk=False).ratio(),4)}
                 for r in candidates), key=lambda x:(-x["ratio"],x["cue_id"]))[:3]
    return {"label":label,"modality":modality,"editorial_status":editorial_status,
            "diagnostic_lexical_similarity":similarity,
            "reference_ids":evidence,"near_source_ids":[r["id"] for r in near],
            "ordinary_overlap_ids":[r["id"] for r in ordinary_near],
            "song_coverage":coverage(span,song),"dialogue_coverage":coverage(span,spoken),
            "speech_competes":speech_competes,"unknown_competes":unknown_competes,
            "temporal_song_ids":[r["id"] for r in song if overlap(span,(r["start"],r["end"]))>COMPETING],
            "temporal_dialogue_ids":[r["id"] for r in spoken if overlap(span,(r["start"],r["end"]))>COMPETING],
            "song_match_groups":[[r["id"] for r in g] for g in sm],
            "dialogue_match_groups":[[r["id"] for r in g] for g in dm]}


def assess(rows, cues, ordinary, same_language, editorial):
    results=[]
    for row in rows:
        primary=align(row,cues,ordinary,same_language,editorial)
        alternatives=[align(row,cues,ordinary,same_language,editorial,shift=s) for s in (-PAD,PAD)]
        stable=all(x["label"]==primary["label"] for x in alternatives)
        label=primary["label"]
        # Do not allow fragile timing to produce a positive exclusion label.
        if label=="song_only_ineligible" and not stable:
            label="mixed_or_uncertain"
        results.append({"occurrence_id":row["id"],"source_text":row["source_text"],
                        "interval":[row.get("source_start"),row.get("source_end")],
                        "primary":primary,"clock_sensitivity":alternatives,
                        "label_stable":stable,"label":label})
    return results


def summarize(ledger, assessments, arms):
    by_id={r["occurrence_id"]:r for r in assessments}
    if set(by_id)!={r["occurrence_id"] for r in ledger}:
        raise ValueError("Assessment/decision inventory mismatch")
    output={}
    for name in arms:
        excluded={r["occurrence_id"] for r in ledger if r["arms"][name]}
        positives={uid for uid,r in by_id.items() if r["label"]=="song_only_ineligible"}
        linked={uid for uid,r in by_id.items() if r["primary"]["modality"]=="song_linked"}
        dialogue={uid for uid,r in by_id.items() if r["label"]=="dialogue"}
        uncertain={uid for uid,r in by_id.items() if r["label"]=="mixed_or_uncertain"}
        output[name]={"excluded":sorted(excluded),"supported_editorial_projection":sorted(excluded&positives),
                      "linked_song_excluded":sorted(excluded&linked),
                      "linked_song_retained":sorted(linked-excluded),
                      "editorial_projection_retained":sorted(positives-excluded),
                      "dialogue_excluded":sorted(dialogue&excluded),
                      "uncertain_excluded":sorted(uncertain&excluded),
                      "exclusions_without_positive_editorial_evidence":sorted(excluded-positives),
                      "song_reference_omitted_excluded":sorted(uid for uid in excluded if
                          by_id[uid]["primary"].get("editorial_status","").startswith("reference_omitted_song")),
                      "reference_temporal_only_excluded":sorted(uid for uid in excluded if
                          by_id[uid]["primary"]["modality"]=="song_temporal_only"),
                      "temporal_dialogue_witness_excluded":sorted(uid for uid in excluded if
                          by_id[uid]["primary"].get("temporal_dialogue_ids"))}
    return {"labels":dict(Counter(r["label"] for r in assessments)),
            "modality":dict(Counter(r["primary"]["modality"] for r in assessments)),
            "arms":output}
