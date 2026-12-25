"""Application-managed series glossaries.

Two sources, both selected automatically from the media path:

* Operator glossaries in ``configs/glossaries`` that declare ``series`` and
  ``source_language``. They keep their existing operator authority.
* A series ledger the application accumulates from completed reviews: terms
  the review itself admitted (cross-referenced, ``supported``) and actually
  delivered. Entries are advisory interpretations from earlier episodes,
  never source evidence or operator authority. They only reach the review
  stage as advisory discourse terms, and an episode never receives its own
  prior contribution.

Each job freezes the advisory projection it used, so resume and replay bind
the exact terms, and harvesting a rerun replaces that episode's contribution.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import unicodedata
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from nvidia_transcribe.recording_context import digest

SCHEMA = "nemovox-series-glossary/v1"
SNAPSHOT_SCHEMA = "nemovox-series-glossary-snapshot/v1"
STATUS = "advisory_prior_series_rendering"
SNAPSHOT_NAME = "series-glossary.snapshot.json"
HARVEST_NAME = "series-glossary.harvest.json"
KINDS = ("entity", "title", "term")
MAX_TERMS = 64
# Declared before qualification (#137 G7). Names and titles (entity, title)
# are world-level by kind. A common or scenario term (term) is offered to
# other episodes only when it recurs: delivered in at least two episodes, or
# its source recurring within one episode on at least MIN_SOURCE_LINES lines
# that span at least MIN_SPREAD_S seconds (beyond one scene). Episode-local
# terms are still stored, so cross-episode recurrence can accumulate.
WORLD_KINDS = ("entity", "title")
# A name or title is written with a capital; an entity/title rendering with
# no capitalized word ("this genius") is a common phrase under any label and
# takes the term rule (#137 follow-up).
_CAPITALIZED = re.compile(r"(?<![\w'’])[A-Z]")
MIN_SOURCE_LINES = 2
MIN_SPREAD_S = 120.0
_SPEAKER_LABEL = re.compile(r"\bS\d{1,3}\b(['’]s\b)?")
HARVEST_STATUSES = ("completed", "completed_with_deferred_comparisons", "completed_with_deferred_evidence")

PROJECT = Path(__file__).resolve().parents[2]
_EPISODE = re.compile(r"^(?P<series>.+?)\s+-\s+S\d{1,3}E\d{1,4}\b", re.I)
_SEASON_DIR = re.compile(r"^(season|series)\s*\d+$|^specials?$", re.I)


def store_root() -> Path:
    configured = os.environ.get("NEMOVOX_SERIES_GLOSSARY_DIR")
    return Path(configured) if configured else PROJECT / "outputs" / "series-glossaries"


def operator_root() -> Path:
    return PROJECT / "configs" / "glossaries"


def _key(title: str) -> str:
    text = unicodedata.normalize("NFKC", title).casefold()
    text = re.sub(r"\(\d{4}\)", " ", text)
    return re.sub(r"[^\w]+", "-", text).strip("-")


def identify(media_path: str | Path | None, source_language: str | None) -> dict[str, Any] | None:
    """Series identity from Plex-style naming; ``None`` when not recognisable."""
    if not media_path or not source_language or source_language == "auto":
        return None
    path = Path(str(media_path))
    match = _EPISODE.match(path.stem)
    if match:
        title, method = match.group("series").strip(), "episode_filename"
    elif _SEASON_DIR.match(path.parent.name) and path.parent.parent.name:
        title, method = path.parent.parent.name.strip(), "season_folder"
    else:
        return None
    key = _key(title)
    if not key:
        return None
    return {"series": title, "key": key, "source_language": source_language, "method": method}


def select_operator_glossary(identity: dict[str, Any] | None, root: Path | None = None) -> Path | None:
    """An operator glossary whose declared series/language matches, if exactly one does."""
    if identity is None:
        return None
    import yaml
    found = []
    for path in sorted((root or operator_root()).glob("*")):
        if path.suffix.lower() not in (".yaml", ".yml", ".json") or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
            data = yaml.safe_load(text) if path.suffix.lower() != ".json" else json.loads(text)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if (isinstance(data, dict) and isinstance(data.get("series"), str)
                and _key(data["series"]) == identity["key"]
                and data.get("source_language") == identity["source_language"]):
            found.append(path)
    return found[0] if len(found) == 1 else None


def _path(identity: dict[str, Any], root: Path | None = None) -> Path:
    return (root or store_root()) / f"{identity['key']}.{identity['source_language']}.json"


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _load(path: Path, identity: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA, "series": identity["series"], "key": identity["key"],
                "source_language": identity["source_language"], "episodes": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("schema") != SCHEMA or data.get("key") != identity["key"]
            or data.get("source_language") != identity["source_language"]
            or not isinstance(data.get("episodes"), dict)):
        raise ValueError("Incompatible series glossary store")
    return data


def clean_sense(sense: str) -> str:
    """Episode-local speaker labels mean nothing in another episode."""
    return " ".join(_SPEAKER_LABEL.sub(lambda m: "a speaker's" if m.group(1) else "a speaker", sense or "").split())


def recurrence(rows: list[dict[str, Any]], source: str) -> dict[str, Any]:
    starts = [r["source_start"] for r in rows if source in (r.get("source_text") or "")
              and isinstance(r.get("source_start"), (int, float))]
    lines = sum(source in (r.get("source_text") or "") for r in rows)
    spread = round(max(starts) - min(starts), 3) if starts else 0.0
    return {"source_lines": lines, "spread_s": spread,
            "recurring": lines >= MIN_SOURCE_LINES and spread >= MIN_SPREAD_S}


def _caption_literals_for_row(row: dict[str, Any], *, for_spelling: bool = False) -> list[str]:
    """Observed source-language dialogue caption literals bound to *row*."""
    found: list[str] = []
    ev = row.get("translation_review_evidence")
    if isinstance(ev, dict) and ev.get("status") == "observed":
        for item in ev.get("visible_text") or ():
            if (isinstance(item, dict) and item.get("text_kind") == "dialogue_caption"
                    and item.get("source_language_match") is not False
                    and not (for_spelling and item.get("advisory_conflict"))):
                lit = str(item.get("literal_text") or "").strip()
                if lit and lit not in found:
                    found.append(lit)
    return found


def _supported_same_reading_spelling(source: str, contract: dict[str, Any],
                                     rows: list[dict[str, Any]]) -> str | None:
    """Return a caption-supported same-reading spelling when characters differ."""
    from nvidia_transcribe.recognition_hints import han_readings
    from nvidia_transcribe.source_track import _same_reading
    src_readings = han_readings(source)
    if not src_readings:
        return None
    # 1. Check admitted same_reading_orthography units in source_track dispositions
    dispositions = ((contract.get("source_quality") or {}).get("source_track") or {}).get("dispositions") or []
    candidate = source
    for disp in dispositions:
        if disp.get("status") != "admitted":
            continue
        for unit in disp.get("units") or ():
            if unit.get("decision") == "same_reading_orthography":
                nat, trk = str(unit.get("native") or ""), str(unit.get("track") or "")
                if nat and trk and nat in candidate:
                    candidate = candidate.replace(nat, trk)
    if candidate != source and han_readings(candidate) == src_readings:
        return candidate
    # 2. Check observed dialogue captions on rows containing *source* for a same-length same-reading span
    n = len(source)
    for row in rows:
        if source not in (row.get("source_text") or ""):
            continue
        for cap in _caption_literals_for_row(row, for_spelling=True):
            if source in cap:
                return None
            for i in range(0, max(0, len(cap) - n + 1)):
                span = cap[i:i + n]
                if _same_reading(source, span, "zh") and han_readings(span) == src_readings:
                    return span
    return None


def _row_contradicts_term(row: dict[str, Any], source: str) -> bool:
    """True when *row* has an observed caption reading that omits *source*."""
    from nvidia_transcribe.source_track import contradicts_term

    if contradicts_term(row, source):
        return True
    caps = _caption_literals_for_row(row)
    if not caps:
        return False
    return source in (row.get("source_text") or "") and not any(source in cap for cap in caps)


def harvestable(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Admitted, supported, delivered review and harmonized terms of one completed episode."""
    from nvidia_transcribe.source_track import contradicts_term

    review = contract.get("translation_review") or {}
    # A deferred comparison or supplementary evidence leaves the affected rows
    # on their earlier allocation; every term is still checked against the
    # delivered row. A review with errors contributes nothing.
    if review.get("status") not in HARVEST_STATUSES:
        return []
    rows = {row.get("id"): row for row in contract.get("utterances", [])}
    delivered = list(rows.values())
    counts: Counter = Counter()
    meta: dict[tuple[str, str], dict[str, str]] = {}
    for term in review.get("discourse_terms") or []:
        info = term.get("interpretation") or {}
        source, english = term.get("source", ""), term.get("english", "")
        row = rows.get(term.get("accepted_target_id"))
        if (term.get("status") != "advisory_translation_interpretation" or info.get("kind") not in KINDS
                or info.get("confidence") != "supported" or len(source.strip()) < 2 or not english.strip()
                or row is None or source not in (row.get("source_text") or "")
                or contradicts_term(row, source)
                or not re.search(r"(?<!\w)" + re.escape(english.casefold()) + r"(?!\w)",
                                 (row.get("translated_text") or "").casefold())):
            continue
        supported = _supported_same_reading_spelling(source, contract, delivered)
        if _row_contradicts_term(row, source) and supported is None:
            continue
        saved_source = supported or source
        counts[(saved_source, english)] += 1
        meta[(saved_source, english)] = {"kind": info["kind"], "sense": clean_sense(info.get("sense", ""))}
    # Terms the within-episode consistency pass harmonized recur by
    # construction: the rendering is delivered on the anchor and edited lines.
    for group in (review.get("term_consistency") or {}).get("harmonized") or []:
        source, english = group.get("source_term", ""), group.get("preferred", "")
        if len(source.strip()) < 2 or not english.strip():
            continue
        matching_rows = [
            r for r in delivered
            if source in (r.get("source_text") or "") and re.search(
                r"(?<!\w)" + re.escape(english.casefold()) + r"(?!\w)",
                (r.get("translated_text") or "").casefold(),
            ) is not None and not contradicts_term(r, source)
        ]
        if not matching_rows:
            continue
        supported = _supported_same_reading_spelling(source, contract, delivered)
        if all(_row_contradicts_term(r, source) for r in matching_rows) and supported is None:
            continue
        saved_source = supported or source
        counts[(saved_source, english)] = max(counts[(saved_source, english)], len(matching_rows))
        meta.setdefault((saved_source, english), {"kind": "term", "sense": clean_sense(group.get("sense", ""))})
    return [{"source": s, "english": e, "occurrences": n, **meta[(s, e)], **recurrence(delivered, s)}
            for (s, e), n in sorted(counts.items())]


def audit_stored_terms(
    identity: dict[str, Any],
    contract: dict[str, Any],
    *,
    exclude_episode_id: str | None = None,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Report previously stored glossary terms contradicted or superseded by *contract*.

    Never rewrites existing stored episodes automatically; returns affected
    entries so the operator can decide.
    """
    path = _path(identity, root)
    if not path.exists():
        return []
    data = _load(path, identity)
    delivered = list(contract.get("utterances") or [])
    affected: list[dict[str, Any]] = []
    for ep_id, ep_doc in sorted(data.get("episodes", {}).items()):
        if exclude_episode_id is not None and ep_id == exclude_episode_id:
            continue
        for term in ep_doc.get("terms") or ():
            src = str(term.get("source") or "")
            if len(src) < 2:
                continue
            supported = _supported_same_reading_spelling(src, contract, delivered)
            if supported is not None:
                affected.append({
                    "episode_id": ep_id,
                    "source": src,
                    "english": term.get("english", ""),
                    "reason": "same_reading_spelling_superseded",
                    "supported_source": supported,
                })
            elif any(_row_contradicts_term(r, src) for r in delivered):
                affected.append({
                    "episode_id": ep_id,
                    "source": src,
                    "english": term.get("english", ""),
                    "reason": "contradicted_by_caption_reading",
                })
    return affected


def harvest(identity: dict[str, Any], episode: dict[str, str], contract: dict[str, Any],
            root: Path | None = None) -> dict[str, Any]:
    """Replace this episode's contribution with its delivered admitted terms."""
    path = _path(identity, root)
    terms = harvestable(contract)
    affected = audit_stored_terms(identity, contract, exclude_episode_id=episode["id"], root=root)
    with _locked(path):
        data = _load(path, identity)
        previous = data["episodes"].get(episode["id"])
        data["episodes"][episode["id"]] = {"name": episode["name"], "terms": terms,
                                           "order": previous["order"] if previous else len(data["episodes"])}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    return {"schema": SCHEMA, "series_key": identity["key"], "episode": episode["id"],
            "terms": len(terms), "store": str(path),
            **({"affected_stored_terms": affected} if affected else {})}


# A capital "A" or "An" before a capital is part of a name ("A Lai", "An Ran").
_ARTICLE = re.compile(r"^(?:[Tt][Hh][Ee]|an?|An?(?=\s+[^A-Z]))\s+")
_EDGE = ".,!?;:…—–-'\"“”‘’ "


def surface(english: str) -> str:
    """Presentation form shared by trivially different renderings of one term."""
    text = english.strip().strip(_EDGE)
    return _ARTICLE.sub("", text).strip(_EDGE)


def select(identity: dict[str, Any], episode_id: str, root: Path | None = None) -> list[dict[str, Any]]:
    """Established renderings from other episodes as advisory ledger records."""
    path = _path(identity, root)
    if not path.exists():
        return []
    with _locked(path):
        data = _load(path, identity)
    tally: dict[str, dict[str, dict[str, Any]]] = {}
    for eid, item in data["episodes"].items():
        if eid == episode_id:
            continue
        for term in item["terms"]:
            english = surface(term["english"])
            if not english:
                continue
            # Count an episode once per rendering even if it used trivial variants.
            slot = tally.setdefault(term["source"], {}).setdefault(english.casefold(), {
                "english": english, "seen": set(), "recurring": False,
                "episodes": 0, "occurrences": 0, "first": item["order"], "kind": term["kind"],
                "sense": clean_sense(term["sense"])})
            slot["recurring"] = slot["recurring"] or bool(term.get("recurring"))
            if eid not in slot["seen"]:
                slot["seen"].add(eid)
                slot["episodes"] += 1
            slot["occurrences"] += term["occurrences"]
            slot["first"] = min(slot["first"], item["order"])
    records = []
    for source, renderings in tally.items():
        ranked = sorted(renderings.items(), key=lambda kv: (-kv[1]["episodes"], -kv[1]["occurrences"], kv[1]["first"], kv[0]))
        qualified = [kv for kv in ranked if kv[1]["episodes"] >= 2 or kv[1]["recurring"]
                     or kv[1]["kind"] in WORLD_KINDS and _CAPITALIZED.search(kv[1]["english"])]
        if not qualified:
            continue
        best = qualified[0][1]
        english = best["english"]
        ranked = [qualified[0], *[kv for kv in ranked if kv is not qualified[0]]]
        records.append({
            "source": source, "english": english, "reference_ids": [], "accepted_target_id": None,
            "accepted_target_ids": [], "caption_evidence_ids": [], "status": STATUS,
            "evidence_status": "advisory_prior_episode_interpretation_not_source_evidence",
            "interpretation": {"kind": best["kind"], "sense": best["sense"], "referent": "",
                               "basis": f"Delivered in {best['episodes']} earlier episode(s) of this series",
                               "confidence": "supported", "source_alternative": "", "mentions": []},
            "series_support": {"episodes": best["episodes"], "occurrences": best["occurrences"],
                               "alternatives": [{"english": v["english"], "episodes": v["episodes"]} for _, v in ranked[1:4]]}})
    records.sort(key=lambda r: (-r["series_support"]["episodes"], -r["series_support"]["occurrences"], r["source"]))
    return records[:MAX_TERMS]


def freeze(out_dir: Path, identity: dict[str, Any] | None, episode: dict[str, str] | None,
           *, enabled: bool, root: Path | None = None) -> dict[str, Any] | None:
    """Freeze, or reuse on resume, the advisory projection one job consumes."""
    path = Path(out_dir) / SNAPSHOT_NAME
    if path.exists():
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        if (snapshot.get("schema") != SNAPSHOT_SCHEMA or snapshot.get("sha256") != digest(snapshot["terms"])
                or snapshot.get("identity") != identity or snapshot.get("episode") != episode
                or snapshot.get("enabled") != enabled):
            raise ValueError("Series glossary snapshot does not match this job; use a fresh output directory")
        return snapshot
    if identity is None or episode is None:
        return None
    terms = select(identity, episode["id"], root) if enabled else []
    snapshot = {"schema": SNAPSHOT_SCHEMA, "identity": identity, "episode": episode,
                "enabled": enabled, "terms": terms, "sha256": digest(terms)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1), encoding="utf-8")
    return snapshot


def episode_of(source: dict[str, Any] | None) -> dict[str, str] | None:
    source = source or {}
    sha, path = source.get("content_sha256"), source.get("path")
    if not isinstance(sha, str) or not sha or not path:
        return None
    return {"id": sha, "name": Path(str(path)).name}
