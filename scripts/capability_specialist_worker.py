"""Isolated single-GPU specialist worker; authored requests only.

MetricX: one decoder start token, logit 250089, clipped to [0,25],
as google-research/metricx fc4978eb064670f7cc33e93ea4f52d38396b8ae6.
Uses standard MT5 module state layout and logits, never text generation.
"""
from __future__ import annotations
import argparse
import importlib.metadata as md
import json
from pathlib import Path
import sys
import time
from scripts.capability_eval import require, read_private, write_private, digest
from scripts.capability_specialist_contracts import hy_mt3_request, plamo_request, metricx_request

def translation_payload(req, arm, tokenizer, max_tokens=128):
    if arm=="hy-mt3-fp8":
        native=hy_mt3_request(req,arm)
        ids=tokenizer.apply_chat_template(native["messages"],add_generation_prompt=True,
                                          tokenize=True,return_dict=False)
        stop=[]
    else:
        native=plamo_request(req,arm)
        ids=tokenizer.encode(native["prompt"],add_special_tokens=True)
        stop=native["stop"]
    # Bind the recorded request to the actual SamplingParams budget, not the
    # historical template default. Token IDs and stop strings stay unchanged.
    native={**native,"max_tokens":max_tokens}
    require(isinstance(ids,list) and ids and all(type(x) is int for x in ids)
            and len(ids)+max_tokens<=2048,"translation_context_overflow")
    return native,ids,stop

def translation_engine_kwargs(payload):
    """Bind the causal intervention to the admitted settings; no hidden fallback."""
    s=payload["settings"]
    if "profile" in payload:
        from scripts.capability_c4_runtime import profile
        p=profile(payload["profile"])
        require(p["model"]==payload["arm"] and p["settings"]==s,"c4_profile_settings")
        require(p["model"]!="metricx-bf16","translation_arm")
        trust=p["model"]=="plamo-nvfp4"
        require(not trust or payload["publisher_code_approved"] is True,"plamo_code_not_approved")
        path=payload["model_path"]
        return {"model":path,"tokenizer":path,"trust_remote_code":trust,
                "tensor_parallel_size":1,"quantization":"compressed-tensors",
                "dtype":"bfloat16","generation_config":"vllm",
                **{k:v for k,v in s.items() if k not in {"temperature","max_tokens"}}}
    require(s=={"temperature":0,"max_tokens":128,"max_model_len":2048,
               "max_num_seqs":4,"gpu_memory_utilization":0.65,"cpu_offload_gb":0,
               "enforce_eager":True},"translation_settings")
    arm=payload["arm"]
    require(arm in {"hy-mt3-fp8","plamo-nvfp4"},"translation_arm")
    trust=arm=="plamo-nvfp4"
    require(not trust or payload["publisher_code_approved"] is True,"plamo_code_not_approved")
    path=payload["model_path"]
    return {"model":path,"tokenizer":path,"trust_remote_code":trust,
            "tensor_parallel_size":1,"max_model_len":s["max_model_len"],
            "max_num_seqs":s["max_num_seqs"],"gpu_memory_utilization":s["gpu_memory_utilization"],
            "cpu_offload_gb":s["cpu_offload_gb"],"quantization":"compressed-tensors",
            "dtype":"bfloat16","generation_config":"vllm","enforce_eager":s["enforce_eager"]}

def translation(payload, torch):
    from vllm import LLM, SamplingParams
    arm=payload["arm"]
    path=payload["model_path"]
    # An explicit opt-in to only pinned reviewed publisher files; no external
    # repository loading, persistent server, emulation or CPU offload.
    engine_kwargs=translation_engine_kwargs(payload)
    if "profile" in payload:
        from scripts.capability_c4_runtime import profile, prove_rope
        p=profile(payload["profile"])
        if p["id"].startswith(("c5-","c6-","c7-")) and p["backend"]=="docker":
            from scripts.capability_c5_runtime import verify_bootstrap_runtime
            verify_bootstrap_runtime(payload)
        rope=prove_rope(path,engine_kwargs["max_model_len"]) if p.get("rope_fix") else None
        from scripts.capability_c4_runtime import runtime_identity
        # A graph-initialization failure must still leave actual pre-inference
        # source/runtime proof in the owned private worker directory.
        write_private(Path(payload["preflight_path"]),
                      {"input_sha256":digest(payload),"runtime_identity":runtime_identity(payload["packages"]),
                       "rope_proof":rope,"submitted_settings":payload["settings"]})
    else:
        rope=None
    config=json.loads((Path(path)/"config.json").read_text())
    quant=config.get("quantization_config")
    require(isinstance(quant,dict) and quant.get("quant_method")=="compressed-tensors",
            "quantization_contract")
    from vllm.model_executor.models import ModelRegistry
    arch=config.get("architectures")
    require(isinstance(arch,list) and any(a in ModelRegistry.get_supported_archs() for a in arch),
            "native_architecture_unsupported")
    started=time.monotonic()
    llm=LLM(**engine_kwargs)
    load_s=time.monotonic()-started
    tokenizer=llm.get_tokenizer()
    entries=[translation_payload(item["request"],arm,tokenizer,payload["settings"]["max_tokens"]) for item in payload["items"]]
    prompts=[{"prompt_token_ids":ids} for _,ids,_ in entries]
    params=[SamplingParams(temperature=payload["settings"]["temperature"],
                           max_tokens=payload["settings"]["max_tokens"],n=1,stop=stop or None,
                           skip_special_tokens=True,include_stop_str_in_output=False)
            for _,_,stop in entries]
    t=time.monotonic()
    if payload.get("profile","").startswith(("c5-","c6-","c7-")):
        write_private(Path(payload["generation_marker"]),{"input_sha256":digest(payload),"submitted":len(prompts)})
    out=llm.generate(prompts,params,use_tqdm=False)
    wall=time.monotonic()-t
    require(len(out)==len(entries),"translation_result_coverage")
    rows=[]
    for item,(native,ids,_),output in zip(payload["items"],entries,out,strict=True):
        require(list(output.prompt_token_ids)==ids and len(output.outputs)==1,"native_prompt_binding")
        completion=output.outputs[0]
        rows.append({"id":item["id"],"native_request":native,"prompt_ids_sha256":digest(ids),
                     "input_tokens":len(ids),"output_tokens":len(completion.token_ids),
                     "text":completion.text,"finish_reason":completion.finish_reason,
                     "stop_reason":completion.stop_reason,"native_request_id":output.request_id,
                     "cache_tokens":getattr(output,"num_cached_tokens",None)})
    return {"rows":rows,"batch_load_s":load_s,"batch_infer_s":wall,
            "architecture":arch,"quantization_config_sha256":digest(quant),
            "configured_cpu_offload_gb":engine_kwargs["cpu_offload_gb"],
            "submitted_engine_kwargs":{k:v for k,v in engine_kwargs.items() if k not in {"model","tokenizer"}},
            "rope_proof":rope,"kernel_route":None,"offload":None,
            "peak_alloc_mib":None,"device":"cuda:0","compute_capability":"12.0"}

def qe_token_ids(tokenizer, native):
    ids=tokenizer(native["input"],add_special_tokens=True,truncation=False)["input_ids"]
    require(isinstance(ids,list) and 1<len(ids)<=native["max_input_length"]
            and ids[-1]==tokenizer.eos_token_id,"metricx_input_length_or_eos")
    return ids[:-1]

def verify_metricx_tokenizer(tokenizer, sp, native_inputs):
    """Authenticate the actual fixed output index, not a spelling proxy.

    The original mT5 SentencePiece model contains the sentinel pieces. HF
    may expose a leading U+2581 marker. Only the two exact representations
    are admissible, and both must map back to their fixed indices.
    """
    require(tokenizer.vocab_size==250100 and len(tokenizer)==250100
            and sp.get_piece_size()==250100, "metricx_vocab_identity")
    require((tokenizer.pad_token_id,tokenizer.eos_token_id,tokenizer.unk_token_id)==(0,1,2)
            and (sp.pad_id(),sp.eos_id(),sp.unk_id())==(0,1,2),"metricx_special_ids")
    pieces={}
    for i in range(100):
        index=250099-i
        expected="<extra_id_%d>" % i
        hf=tokenizer.convert_ids_to_tokens(index)
        raw=sp.id_to_piece(index)
        require(hf in {expected,"▁"+expected} and raw in {expected,"▁"+expected}
                and tokenizer.convert_tokens_to_ids(hf)==index
                and sp.piece_to_id(raw)==index,"metricx_regression_token")
        pieces[str(index)]={"hf":hf,"sentencepiece":raw}
    # Ordinary QE inputs have no sentinel literals. Check the actual full
    # authored workload against the original SentencePiece encoding.
    for native in native_inputs:
        ids=qe_token_ids(tokenizer,native)
        require(ids==sp.encode(native["input"],out_type=int)
                and all(type(x) is int and 0<=x<250100 for x in ids),
                "metricx_input_tokenization_mismatch")
    return {"vocab_size":250100,"score_token_id":250089,
            "score_piece":pieces["250089"],"sentinel_mapping_sha256":digest(pieces),
            "input_encoding_checks":len(native_inputs),"pad_eos_unk":[0,1,2]}

def qe(payload, torch):
    require(payload["settings"]=={"batch_size":4,"max_input_length":1536,
                                  "dtype":"bfloat16","score_token_id":250089},
            "metricx_settings")
    from transformers import AutoTokenizer, MT5ForConditionalGeneration
    path=payload["model_path"]
    config=json.loads((Path(path)/"config.json").read_text())
    require(config.get("model_type")=="mt5" and not config.get("auto_map"),"metricx_config")
    started=time.monotonic()
    tokenizer=AutoTokenizer.from_pretrained(payload["tokenizer_path"],local_files_only=True,
                                            trust_remote_code=False)
    import sentencepiece as spm
    sp=spm.SentencePieceProcessor(model_file=str(Path(payload["tokenizer_path"])/"spiece.model"))
    entries=[metricx_request(x["request"]) for x in payload["items"]]
    token_proof=verify_metricx_tokenizer(tokenizer,sp,entries)
    if "profile" in payload:
        from scripts.capability_c4_runtime import runtime_identity
        write_private(Path(payload["preflight_path"]),
                      {"input_sha256":digest(payload),"runtime_identity":runtime_identity(payload["packages"]),
                       "tokenizer_proof":token_proof,"submitted_settings":payload["settings"]})
    model,info=MT5ForConditionalGeneration.from_pretrained(
        path,local_files_only=True,use_safetensors=False,weights_only=True,
        trust_remote_code=False,dtype=torch.bfloat16,output_loading_info=True)
    require(not any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),
            "metricx_state_dict_mismatch")
    require(model.config.decoder_start_token_id==0 and model.config.vocab_size>250089,
            "metricx_decoder_identity")
    # Do not use auto device_map; explicit single device and dtype.
    model=model.to(device="cuda:0",dtype=torch.bfloat16).eval()
    require(all(p.device.type=="cuda" and p.device.index==0 and p.dtype==torch.bfloat16
                for p in model.parameters()),"metricx_actual_device_dtype")
    torch.cuda.synchronize()
    load=time.monotonic()-started
    torch.cuda.reset_peak_memory_stats()
    ids=[qe_token_ids(tokenizer,x) for x in entries]
    rows=[]
    started=time.monotonic()
    if payload.get("profile","").startswith("c8-"):
        write_private(Path(payload["generation_marker"]),{"input_sha256":digest(payload),"submitted":len(ids)})
    with torch.inference_mode():
        for offset in range(0,len(ids),4):
            chunk=ids[offset:offset+4]
            width=max(map(len,chunk))
            x=torch.tensor([r+[tokenizer.pad_token_id]*(width-len(r)) for r in chunk],
                           device="cuda:0",dtype=torch.long)
            mask=torch.tensor([[1]*len(r)+[0]*(width-len(r)) for r in chunk],
                              device="cuda:0",dtype=torch.long)
            decoder=torch.zeros((len(chunk),1),dtype=torch.long,device="cuda:0")
            # Upstream uses a single dummy decoder step and the vocabulary
            # projection; MT5 forward includes tied-embedding rescaling.
            output=model(input_ids=x,attention_mask=mask,decoder_input_ids=decoder,
                         use_cache=False,return_dict=True).logits
            require(tuple(output.shape)==(len(chunk),1,model.config.vocab_size),
                    "metricx_logits_shape")
            raw=output[:,0,250089].float()
            require(bool(torch.isfinite(raw).all().item()),"metricx_nonfinite")
            scores=raw.clamp(0,25).cpu().tolist()
            raw_scores=raw.cpu().tolist()
            for j,(value,raw_value) in enumerate(zip(scores,raw_scores,strict=True)):
                i=offset+j
                rows.append({"id":payload["items"][i]["id"],"native_request":entries[i],
                             "prompt_ids_sha256":digest(ids[i]),"input_tokens":len(ids[i]),
                             "raw_score":raw_value,"score":value})
    torch.cuda.synchronize()
    return {"rows":rows,"batch_load_s":load,"batch_infer_s":time.monotonic()-started,
            "peak_alloc_mib":torch.cuda.max_memory_allocated()/2**20,
            "model_class":type(model).__name__,"score_token_id":250089,"dtype":"bfloat16",
            "tokenizer_proof":token_proof,
            "device":"cuda:0","compute_capability":"12.0","kernel_route":None,"offload":False}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    payload=read_private(args.input)
    require(payload["arm"] in {"hy-mt3-fp8","plamo-nvfp4","metricx-bf16"},"worker_arm")
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count()==1
            and torch.cuda.get_device_capability(0)==(12,0),"actual_sm120")
    result=qe(payload,torch) if payload["arm"]=="metricx-bf16" else translation(payload,torch)
    result["submitted_settings"]=payload["settings"]
    result["runtime"]={k:md.version(k) for k in payload["packages"]}
    result["torch_cuda"]=torch.version.cuda
    if "profile" in payload:
        from scripts.capability_c4_runtime import runtime_identity
        result["runtime_identity"]=runtime_identity(payload["packages"])
    result["input_sha256"]=digest(payload)
    write_private(args.output,result)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
