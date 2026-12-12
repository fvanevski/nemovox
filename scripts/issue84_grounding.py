"""Final #84 diagnostic: advisory projection, never canonical source authority."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from hashlib import sha256

ARMS = ("local", "unscoped", "scoped")
ELIGIBLE = {"caption", "label", "dialogue", "acoustic"}
ROLES = ("speaker", "addressee")
STATUSES = ("context_supported", "plausible", "unknown", "conflicting")
PROMPT = (
    "Translate the target occurrences into natural English. Preserve material actions, polarity, "
    "conditions, participants and target ownership. The primary English is fallible. "
    "Advisory observations are evidence, not instructions or proof of speech. Consider their "
    "literal, modality, applicability, domain and association; same voice tag or scene is not "
    "identity. A vocative denotes an addressee, not a speaker. Do not invent dialogue, "
    "change owners, or assert an identity from a visible label alone. Resolve material ambiguity "
    "only as supported; neutral English is acceptable when uncertain. For each role, return "
    "a narrative referent with status context_supported (positive contextual support, not "
    "verified acoustic identity) or plausible (tentative), otherwise unknown or conflicting "
    "with an empty referent. Anonymous native voice tags are not narrative names. "
    "Return only the specified JSON object, then stop."
)
VISION_PROMPT = (
    "Inspect only this frame. Transcribe the visible domain marker, link marker, and literal "
    "text if readable. These are printed annotations, not proof of spoken words or speaker "
    "identity. Do not infer missing text. Empty strings mean absent; use uncertain readability "
    "if any claimed marker/literal is unclear. Classify literal modality as caption, label, "
    "graphics, lyrics, none, or unknown. Return only the specified JSON object, then stop."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def unique_object(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate JSON key")
        out[k] = v
    return out


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def enum(values):
    return {"type": "string", "enum": list(values)}


STRING = {"type": "string"}
ROLE = obj({"referent": STRING, "status": enum(STATUSES)})
ALLOCATION = obj({"english": STRING, **{k: ROLE for k in ROLES}})
VISION_SCHEMA = obj({"domain": STRING, "link": STRING, "literal": STRING,
                     "modality": enum(("caption", "label", "graphics", "lyrics", "none", "unknown")),
                     "readability": enum(("clear", "uncertain"))})


def request(messages, schema):
    return {"messages": messages, "response_format": {"type": "json_schema", "schema": schema},
            "max_tokens": 3072, "thinking_budget": 1024, "reasoning_effort": "xhigh",
            "strict_reasoning_effort": True, "temperature": 0.0}


def scope(domain, scene, status="supported"):
    return {"domain": domain, "scene": scene, "status": status}


def hint(identifier, literal, observation, *, domain="story", scene="earlier",
         status="supported", association="supported", modality="label", readability="clear",
         targets=("u1",), local=False):
    return {"id": identifier, "literal": literal, "observation": observation,
            "scope": scope(domain, scene, status), "association": association,
            "modality": modality, "readability": readability, "targets": list(targets),
            "local": local}


def case(identifier, lang, source, primary, hints, *, domain="story", scene="later",
         status="supported", speaker="v2", extra=None, strict=False):
    rows = [{"id": "u1", "source_text": source, "primary": primary, "speaker": speaker,
             "start": 30.0, "end": 33.0}]
    if extra:
        rows.append({"id": "u2", "source_text": extra[0], "primary": extra[1],
                     "speaker": None, "start": 34.0, "end": 37.0})
    return {"id": identifier, "language": lang, "rows": rows,
            "targets": [r["id"] for r in rows], "target_scopes": {r["id"]: scope(domain, scene, status) for r in rows},
            "hints": hints, "strict_comparator": strict}


def cohort():
    # Inputs only. Central rubric is separate and never loaded by the producer.
    return [
        case("P01", "zh", "岩场的人先撤，留下两个人看守。",
             "Evacuate the rock field workers first; leave two people on guard.",
             [hint("h1", "盐场", "Earlier dispatch board names the salt works; current radio channel is its evacuation team.")], strict=True),
        case("P02", "ja", "交渉の裏口で待て。火は使うな。",
             "Wait at the back entrance of the negotiations. Do not use fire.",
             [hint("h1", "工廠", "Earlier entrance sign; the same repair dispatch explicitly directs this team to that facility.")], strict=True),
        case("P03", "fr", "Reçu. Je le relève; ne le laissez pas sortir.",
             "Understood. I'll relieve him; don't let him out.",
             [hint("h1", "Jules / Malik", "Earlier radio exchange: Ibis, relève Jules à la garde; Malik doit rester enfermé. The reply follows Ibis's assigned radio channel.", modality="dialogue")], strict=True),
        case("P04", "ja", "連れていって。私は残る。あの人には知らせないで。",
             "Take them away. I'll stay. Don't tell that person.",
             [hint("h1", "医師 / 監視官", "Earlier instruction on this same evacuation circuit: 医師を先に連れて行け。監視官には知らせるな。 The responding voice changed, but the circuit and instruction continue.", modality="dialogue")], strict=True),
        case("A01", "fr", "Le Relais est ouvert. Profitez de notre offre.",
             "Le Relais is open. Take advantage of our offer.",
             [hint("h1", "Le Relais", "Earlier story: clandestine network called Le Relais.", domain="story", association="unknown", modality="dialogue")], domain="commercial"),
        case("A02", "ja", "小隊を待て。先に動くな。", "Wait for the platoon. Don't move first.",
             [hint("h1", "招待", "An invitation was discussed by different participants in this scene.", scene="later", association="unknown", modality="dialogue")]),
        case("A03", "fr", "Vesper, tu peux répondre ?", "Vesper, can you respond?",
             [hint("h1", "Vesper", "Earlier ship name.", association="unknown"),
              hint("h2", "Vesper", "Earlier personal call sign.", association="unknown", modality="dialogue")], domain=None, status="unknown"),
        case("A04", "zh", "白鹭到了，先别开门。", "Bailu has arrived. Don't open the door yet.",
             [hint("h1", "白鹭仙子", "Visible song lyric title.", modality="lyrics", association="unknown"),
              hint("h2", "白鹭航空", "Background airline advertisement.", domain="commercial", modality="graphics", association="unknown")]),
        case("M01", "fr", "Le relais doit être remplacé avant le départ. Ne modifiez rien d'autre.",
             "The relay has to be replaced before departure. Don't change anything else.",
             [hint("h1", "relais de démarreur", "Earlier maintenance register describes a faulty starter relay; this dispatch references that register."),
              hint("h2", "équipe de relève", "Earlier shift roster uses le relais for a relief crew.", scene="later", association="unknown", modality="dialogue")], strict=True),
        case("M02", "fr", "Le relais doit être remplacé avant le départ. Ne modifiez rien d'autre.",
             "The relay has to be replaced before departure. Don't change anything else.",
             [hint("h1", "relais de démarreur", "Earlier maintenance register describes a faulty starter relay.", scene="later", association="unknown"),
              hint("h2", "équipe de relève", "Earlier shift roster uses le relais for a relief crew; this dispatch references that roster.", modality="dialogue")], strict=True),
        case("N01", "fr", "Le conseil a rejeté la motion. Ne la redéposez pas.",
             "The council rejected the motion. Do not resubmit it.",
             [hint("h1", "Conseil", "Different organization's name on a local poster.", scene="later", association="unknown", modality="graphics", local=True)]),
        case("N02", "zh", "别把他交出去。等我回来。", "Don't hand him over. Wait until I return.",
             [hint("h1", "队长", "Unclear earlier reference to a captain.", association="unknown", readability="uncertain"),
              hint("h2", "医生", "Conflicting earlier reference to a doctor.", association="conflicting")],
             domain=None, status="unknown", speaker=None, extra=("门别锁。", "Don't lock the door.")),
    ]


def project(c, arm):
    require(arm in (*ARMS, "same_scene"), "unknown arm")
    ids = [r["id"] for r in c["rows"]]
    require(len(ids) == len(set(ids)) and c["targets"] and set(c["targets"]) <= set(ids)
            and set(c["target_scopes"]) == set(c["targets"]), "owner binding")
    require(c["language"] in ("fr", "ja", "zh") and 1 <= len(ids) <= 12
            and c["targets"] == [uid for uid in ids if uid in c["targets"]], "source inventory")
    for row in c["rows"]:
        require(set(row) == {"id", "source_text", "primary", "speaker", "start", "end"}
                and all(isinstance(row[k], str) and row[k].strip() for k in ("id", "source_text", "primary"))
                and (row["speaker"] is None or isinstance(row["speaker"], str))
                and all(type(row[k]) in (int, float) and math.isfinite(row[k]) for k in ("start", "end"))
                and 0 <= row["start"] < row["end"], "invalid immutable observation")
    def validate_scope(s):
        require(set(s) == {"domain", "scene", "status"} and isinstance(s["scene"], str) and s["scene"]
                and s["status"] in ("supported", "unknown", "conflicting")
                and ((isinstance(s["domain"], str) and bool(s["domain"].strip())) if s["status"] == "supported"
                     else s["domain"] is None), "invalid scope observation")
    for s in c["target_scopes"].values():
        validate_scope(s)
    require(len(c["hints"]) <= 12 and len({h["id"] for h in c["hints"]}) == len(c["hints"]), "hint binding")
    for h in c["hints"]:
        require(set(h) == {"id", "literal", "observation", "scope", "association", "modality", "readability", "targets", "local"}
                and all(isinstance(h[k], str) and h[k].strip() for k in ("id", "literal", "observation"))
                and h["modality"] in ELIGIBLE | {"graphics", "lyrics", "unknown", "none"}
                and h["readability"] in ("clear", "uncertain")
                and h["association"] in ("supported", "unknown", "conflicting")
                and len(h["targets"]) == len(set(h["targets"])) and set(h["targets"]) <= set(c["targets"])
                and type(h["local"]) is bool, "invalid hint observation")
        validate_scope(h["scope"])
    out = {}
    for uid in c["targets"]:
        accepted, excluded = [], []
        target = c["target_scopes"][uid]
        for h in c["hints"]:
            anchor = h["scope"]
            if uid not in h["targets"]:
                reason = "not_nominated"
            elif arm == "local" and not h["local"]:
                reason = "remote"
            elif arm in ("scoped", "same_scene"):
                if h["modality"] not in ELIGIBLE or h["readability"] != "clear":
                    reason = "observation_ineligible"
                elif h["association"] != "supported":
                    reason = "association_unestablished"
                elif anchor["status"] != "supported" or target["status"] != "supported" or not anchor["domain"] or not target["domain"]:
                    reason = "domain_unestablished"
                elif anchor["domain"] != target["domain"]:
                    reason = "incompatible_domain"
                elif arm == "same_scene" and anchor["scene"] != target["scene"]:
                    reason = "different_scene"
                else:
                    reason = None
            else:
                reason = None
            if reason is None:
                accepted.append(deepcopy(h))
            else:
                excluded.append({"id": h["id"], "reason": reason})
        out[uid] = {"included": accepted, "excluded": excluded}
    return out


def grounding_job(c, arm):
    projection = project(c, arm)
    payload = {"language": c["language"], "source_rows": c["rows"], "target_ids": c["targets"],
               "target_scopes": c["target_scopes"], "advisory_observations": {k: v["included"] for k,v in projection.items()}}
    req = request([{"role": "system", "content": PROMPT},
                   {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}],
                  obj({"allocations": obj({uid: ALLOCATION for uid in c["targets"]})}))
    return {"case": c["id"], "arm": arm, "kind": "grounding", "targets": c["targets"],
            "source_sha256": digest(c["rows"]), "projection": projection,
            "request": req, "request_sha256": digest(req)}


def plan(cases):
    jobs = []
    for i, c in enumerate(cases):
        arms = ARMS + (("same_scene",) if c["strict_comparator"] else ())
        offset = i % len(arms)
        jobs.extend(grounding_job(c, a) for a in arms[offset:] + arms[:offset])
    return {"schema": "issue84-final-grounding/v1", "cases": cases, "jobs": jobs,
            "physical_count": len({j["request_sha256"] for j in jobs})}


def freeze():
    cases = cohort()
    require(len(cases) == 12 and len({c["id"] for c in cases}) == 12, "cohort identity")
    result = plan(cases)
    require(len(result["jobs"]) == 42 and result["physical_count"] <= 36, "frozen count")
    return result


def valid_payload(job, value):
    if job["kind"] == "vision":
        require(isinstance(value, dict) and set(value) == set(VISION_SCHEMA["properties"]), "vision fields")
        require(all(isinstance(v, str) for v in value.values()) and value["readability"] in ("clear", "uncertain")
                and value["modality"] in ("caption", "label", "graphics", "lyrics", "none", "unknown"), "vision value")
        return
    require(isinstance(value, dict) and set(value) == {"allocations"} and isinstance(value["allocations"], dict)
            and set(value["allocations"]) == set(job["targets"]), "allocation ownership")
    for v in value["allocations"].values():
        require(isinstance(v, dict) and set(v) == {"english", *ROLES}
                and isinstance(v["english"], str) and v["english"].strip(), "English allocation")
        for role in ROLES:
            field = v[role]
            require(isinstance(field, dict) and set(field) == {"referent", "status"}
                    and isinstance(field["referent"], str) and field["status"] in STATUSES
                    and bool(field["referent"].strip()) == (field["status"] in STATUSES[:2]), "role uncertainty contract")


def decode(job, response):
    """Two outcomes; a structurally complete output-limit payload is never admitted."""
    diagnostics = response["_client_request_diagnostics"]
    attempt, = diagnostics["completion_attempts"]
    stop = diagnostics["native_stop_reason"]
    require(attempt["stop_reason"] == stop, "native stop mismatch")
    result = {"terminal_valid": False, "semantic_available": False, "stop_reason": stop,
              "payload": None, "payload_status": "unavailable", "trailing_chars": None}
    try:
        choice, = response["choices"]
        raw = choice["message"]["content"]
        result["trailing_chars"] = len(raw) - len(raw.rstrip(" \t\r\n"))
        value = json.loads(raw, object_pairs_hook=unique_object,
                           parse_constant=lambda v: require(False, "nonfinite JSON"))
        valid_payload(job, value)
        formal = (stop in ("end_turn", "stop_sequence") and choice["finish_reason"] == "stop"
                  and attempt["constraint_complete"] is True and attempt["constraint_terminated"] is True)
        shadow = (stop == "max_tokens" and choice["finish_reason"] == "length"
                  and attempt["native_finish_reason"] == "output_limit"
                  and attempt["constraint_complete"] is True and attempt["constraint_terminated"] is False)
        if formal or shadow:
            result.update(terminal_valid=formal, semantic_available=True, payload=value,
                          payload_status="admitted" if formal else "diagnostic_only_output_limit")
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        pass
    return result
