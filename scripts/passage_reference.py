"""A4 post-hoc many-to-many reference comparison; never imported by policy."""
from __future__ import annotations

from collections import defaultdict
from scripts import reference_modality as ref

MIN_OVERLAP=.05


def edit_distance(a,b):
    prior=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        current=[i]
        for j,d in enumerate(b,1):
            current.append(min(prior[j]+1,current[-1]+1,prior[j-1]+(c!=d)))
        prior=current
    return prior[-1]


def groups(rows,cues,same_language,shift=0.):
    # Graph components use actual interval intersections, not lexical search
    # or optimal offset fitting. Preserve every unmatched and ambiguous node.
    timed={r["id"]:r for r in rows if r.get("source_start") is not None and r.get("source_end") is not None}
    canonical={}
    aliases=defaultdict(list)
    for c in cues:
        if c["mode"]=="non_dialogue":
            continue
        k=(c["start"],c["end"],c["mode"],c["normalized"])
        if k not in canonical:
            canonical[k]=c
        aliases[canonical[k]["id"]].append(c["id"])
    cs={c["id"]:c for c in canonical.values()}
    parent={("n",r["id"]):("n",r["id"]) for r in rows}
    parent.update({("r",i):("r",i) for i in cs})
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for uid,r in timed.items():
        s,e=r["source_start"]+shift,r["source_end"]+shift
        for cid,c in cs.items():
            if ref.overlap((s,e),(c["start"],c["end"]))>MIN_OVERLAP:
                parent[root(("r",cid))]=root(("n",uid))
    components=defaultdict(lambda:{"n":[],"r":[]})
    for side,i in parent:
        components[root((side,i))][side].append(i)
    result=[]
    for g in components.values():
        n=sorted(g["n"],key=lambda i:(i not in timed,timed.get(i,{}).get("source_start",0),i))
        c=sorted(g["r"],key=lambda i:(cs[i]["start"],cs[i]["end"],i))
        ns=[timed[i] for i in n if i in timed]
        rs=[cs[i] for i in c]
        spans=[(r["source_start"]+shift,r["source_end"]+shift) for r in ns]
        rspan=[(r["start"],r["end"]) for r in rs]
        # Reject order ambiguity from simultaneous different lexical streams.
        concurrent=lambda s:any(ref.overlap(a,b)>MIN_OVERLAP for j,a in enumerate(s) for b in s[j+1:])
        modes=sorted({r["mode"] for r in rs})
        txt="".join(ref.normalized(r["source_text"]) for r in ns)
        target="".join(r["normalized"] for r in rs)
        unambiguous=bool(ns and rs and len(ns)==len(n) and len(modes)==1 and modes[0] in {"song","dialogue"}
                         and not concurrent(spans) and not concurrent(rspan))
        coverage=min((ref.coverage(s,rs) for s in spans),default=0.)
        inverse=min((ref.coverage(s,[{"start":a,"end":b} for a,b in spans]) for s in rspan),default=0.)
        lexical=bool(same_language and unambiguous and len(target)>=4 and txt==target
                     and coverage>=ref.COVERAGE and inverse>=ref.COVERAGE)
        result.append({"owners":n,"cue_ids":sorted(i for j in c for i in aliases[j]),
                       "canonical_cue_ids":c,"modes":modes,"native_text":txt,"reference_text":target,
                       "ordered_unambiguous":unambiguous,"native_min_coverage":coverage,
                       "reference_min_coverage":inverse,
                       "character_edits":edit_distance(txt,target) if same_language and unambiguous else None,
                       "reference_characters":len(target) if same_language and unambiguous else None,
                       "exact_complete_passage":lexical})
    return sorted(result,key=lambda r:(r["owners"],r["cue_ids"]))


def evaluate(rows,cues,ordinary,same_language,marks,strict):
    primary=groups(rows,cues,same_language)
    alternatives=[groups(rows,cues,same_language,s) for s in (-ref.PAD,ref.PAD)]
    stable_sets=[{(tuple(g["owners"]),tuple(g["cue_ids"])) for g in a if g["exact_complete_passage"]}
                 for a in alternatives]
    for g in primary:
        key=(tuple(g["owners"]),tuple(g["cue_ids"]))
        g["stable_exact_complete_passage"]=g["exact_complete_passage"] and all(key in x for x in stable_sets)
    strict_dialogue={r["occurrence_id"] for r in strict if r["label"]=="dialogue"}
    by_id={r["id"]:r for r in rows}
    out={}
    for name,ids in marks.items():
        ids=set(ids)
        pure=set()
        temporal=set()
        competing=set()
        for uid in ids:
            row=by_id[uid]
            if row.get("source_start") is None:
                continue
            span=(row["source_start"],row["source_end"])
            near=[c for c in cues if c["mode"]!="non_dialogue" and ref.overlap(span,(c["start"],c["end"]))>MIN_OVERLAP]
            if any(c["mode"]=="song" for c in near):
                temporal.add(uid)
                if all(c["mode"]=="song" for c in near):
                    pure.add(uid)
            if any(c["mode"] in {"dialogue","unknown"} for c in near):
                competing.add(uid)
        exact=[g for g in primary if g["stable_exact_complete_passage"] and g["modes"]==["song"]]
        complete=[g for g in exact if set(g["owners"])<=ids]
        # Group linkage is never silently projected into owner-level truth.
        out[name]={"proposed":sorted(ids),"strict_linked_dialogue":sorted(ids&strict_dialogue),
                   "dialogue_or_unknown_temporal_witness":sorted(competing),
                   "pure_song_temporal_witness":sorted(pure),"song_temporal_witness":sorted(temporal),
                   "unwitnessed_or_competing":sorted(ids-pure),
                   "stable_exact_song_passages_complete":complete,
                   "stable_exact_song_passages_partial":[g for g in exact if set(g["owners"])&ids and g not in complete]}
    return {"groups":primary,"clock_alternatives":alternatives,"arms":out,
            "ordinary_track_witness":[{"owners":g["owners"],"reference_cue_ids":g["cue_ids"],
                "ordinary_ids":sorted({c["id"] for c in ordinary if c["mode"]!="non_dialogue"
                    and any(ref.overlap((c["start"],c["end"]),(r["start"],r["end"]))>MIN_OVERLAP
                            for r in cues if r["id"] in g["cue_ids"])})}
                for g in primary if g["modes"]==["song"]],
            "note":"Passage edit distance is reference-relative, not acoustic CER; temporal agreement is not modality truth."}
