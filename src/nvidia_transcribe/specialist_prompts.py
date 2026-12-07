"""Native specialist prompt construction, with no evaluation dependencies."""
from nvidia_transcribe.selected_models import require, LANGUAGES

def source_text(req):
    require(req["direction"] in {x+"-en" for x in LANGUAGES},"unsupported_direction")
    owners=req["owners"]
    require(len(owners)==1 and isinstance(owners[0]["source"],str) and owners[0]["source"].strip(),"one_mt_request_owner")
    return owners[0]["source"]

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



def native_request(adapter,req,model,cap):
    require(adapter in ("hy_mt3_worker","plamo_worker"),"unsupported_specialist_adapter")
    native=(hy_mt3_request(req,model) if adapter=="hy_mt3_worker" else plamo_request(req,model))
    return {**native,"max_tokens":cap}

def tokenized(adapter,req,model,cap,tokenizer):
    native=native_request(adapter,req,model,cap)
    if adapter=="hy_mt3_worker":
        ids=tokenizer.apply_chat_template(native["messages"],add_generation_prompt=True,tokenize=True,return_dict=False)
        stop=[]
    else:
        ids=tokenizer.encode(native["prompt"],add_special_tokens=True)
        stop=native["stop"]
    require(isinstance(ids,list) and ids and all(type(x) is int and x>=0 for x in ids),"invalid_mt_tokenization")
    return native,ids,stop
