"""Native specialist request contracts; no model/server loading.

These are preparation for separately admitted exact runtimes, not generic
production adapters. Actual runtime transports remain gated by manifest review.
"""
from __future__ import annotations

import math

from scripts.capability_eval import require, allocation
from nvidia_transcribe.connected_units import hypothesis_text


def source_text(req):
    require(req["direction"] in {"zh-en","ja-en","fr-en"}, "unsupported_direction")
    return hypothesis_text([{"source_text":o["source"]} for o in req["owners"]])


def hy_mt3_request(req, model):
    require(req["task"] in {"direct","contextual"}, "translation_only")
    text = source_text(req)
    # Publisher's native instruction format; examples here are translation
    # demonstrations, not a claim of equivalence to PLaMo source-only context.
    prefix = ""
    if req["task"] == "contextual":
        require(bool(req.get("examples")), "context_examples_required")
        prefix = "Reference the following translations:\n" + "\n".join(
            e["source"] + " translates to " + e["target"] for e in req["examples"]) + "\n"
    prompt = prefix + "Translate the following text into English. Note that you should only output the translated result without any additional explanation:\n" + text
    return {"model":model, "messages":[{"role":"user","content":prompt}],
            "temperature":0, "max_tokens":128, "n":1, "stream":False}


def plamo_request(req, model):
    require(req["task"] in {"direct","contextual"}, "translation_only")
    source = source_text(req)
    lang = {"zh-en":"zh-hans","ja-en":"ja","fr-en":"fr"}[req["direction"]]
    tag, msg, key, val = "<|plamo:tag|>", "<|plamo:msg|>", "<|plamo:key|>", "<|plamo:val|>"
    def safe(text):
        require(isinstance(text,str) and text.strip() and "<|plamo:" not in text, "pfml3_control_token")
        return text
    def segment(kind, code, text):
        return tag + kind + key + "lang" + val + code + msg + safe(text)
    prompt = tag + "dataset" + msg + "translation"
    if req["task"] == "contextual":
        require(bool(req.get("examples")), "context_examples_required")
        for ex in req["examples"]:
            prompt += segment("input",lang,ex["source"]) + segment("output","en",ex["target"])
    prompt += segment("input",lang,source) + tag + "output" + key + "lang" + val + "en" + msg
    return {"model":model,"prompt":prompt,"temperature":0,"max_tokens":128,"n":1,
            "stream":False,"stop":[tag,"<|plamo:bos|>"]}


def parse_translation(req, response, model, *, chat):
    require(response.get("model")==model and isinstance(response.get("choices"),list)
            and len(response["choices"])==1, "translation_response_identity")
    choice=response["choices"][0]
    require(choice.get("finish_reason")=="stop", "translation_not_complete")
    result=choice.get("message",{}).get("content") if chat else choice.get("text")
    require(isinstance(result,str) and bool(result.strip())
            and "<|plamo:" not in result, "translation_response_shape")
    return {"owners":[o["id"] for o in req["owners"]], "text":result.strip()}


def metricx_request(req):
    require(req["task"]=="scalar_qe", "qe_only")
    owners=[o["id"] for o in req["owners"]]
    allocation(req["hypothesis"], owners)
    source=source_text(req)
    candidate=" ".join(o["english"] for o in req["hypothesis"])
    # Upstream metricx24.predict QE prefix, no reference. At execution the
    # admitted tokenizer must check <=1536 including EOS, remove EOS exactly
    # as upstream; never silently truncate or load a generic MT5 generator.
    return {"input":"source: "+source+" candidate: "+candidate,
            "max_input_length":1536,"remove_eos":True,"score_direction":"lower_better"}


def metricx_result(req, score):
    require(type(score) in (int,float) and math.isfinite(score) and 0 <= score <= 25,
            "metricx_score_range")
    return {"owners":[o["id"] for o in req["owners"]],
            "score":score,"direction":"lower_better"}
