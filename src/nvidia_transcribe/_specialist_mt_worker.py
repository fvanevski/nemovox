"""One local, batch-oriented specialist MT worker. Invoked under an owned lease."""
from __future__ import annotations
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import time

from nvidia_transcribe.selected_models import (MT, PACKAGES, WORKER_PYTHON, admit_mt, assert_unchanged,
    digest, file_sha, private_read, require)
from nvidia_transcribe.specialist_prompts import tokenized
from nvidia_transcribe.specialist_cache import configure_cache, CACHE_ROOT, installed_vllm, prepare_stable_overlay
from nvidia_transcribe.specialist_profiles import execution_settings, execution_identity

def write_private(path,doc):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False)
        f.flush();os.fsync(f.fileno())

def run(payload,root):
    adapter=payload["adapter"];spec=MT[adapter]
    profile=payload.get("diagnostic_graph_mode")
    s=execution_settings(adapter,profile)
    require(sys.executable==WORKER_PYTHON and payload["worker_python"]==WORKER_PYTHON,
            "selected_worker_interpreter")
    require(payload["identity"]==execution_identity(adapter,profile)
            and payload["settings"]==s,"selected_worker_settings")
    versions={k:md.version(k) for k in PACKAGES}
    require(versions==PACKAGES,"selected_worker_packages")
    identity=admit_mt(adapter,payload["checkpoint_path"],payload["metadata_path"])
    cache_receipt=configure_cache(adapter,versions,root,settings=s)
    # Use the exact previously tested private backport when needed; do not
    # modify installed packages or silently select eager execution.
    overlay=None;rope=None
    if spec["rope_fix"]:
        from nvidia_transcribe.specialist_rope import prove_rope
        dest,overlay=prepare_stable_overlay(CACHE_ROOT,installed_vllm(),cache_receipt["vllm_package_sha256"])
        if dest:
            sys.path.insert(0,str(dest))
            os.environ["PYTHONPATH"]=str(dest)+os.pathsep+os.environ["PYTHONPATH"]
        rope=prove_rope(payload["checkpoint_path"],s["max_model_len"])
        require(rope["base_sha256"]==overlay["base_sha256"] and rope["utils_sha256"]==overlay["utils_sha256"],
                "selected_rope_identity")
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count()==1
            and torch.cuda.get_device_capability(0)==(12,0) and torch.version.cuda=="13.0",
            "selected_cuda_identity")
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models import ModelRegistry
    path=payload["checkpoint_path"]
    config=json.loads((Path(path)/"config.json").read_text())
    quant=config.get("quantization_config")
    arch=config.get("architectures")
    require(isinstance(quant,dict) and quant.get("quant_method")=="compressed-tensors"
            and isinstance(arch,list) and any(a in ModelRegistry.get_supported_archs() for a in arch),
            "selected_native_architecture")
    settings={k:v for k,v in s.items() if k not in {"temperature","max_tokens"}}
    started=time.monotonic()
    llm=LLM(model=path,tokenizer=path,trust_remote_code=spec["publisher_code"],
            tensor_parallel_size=1,quantization="compressed-tensors",dtype="bfloat16",
            generation_config="vllm",**settings)
    load_s=time.monotonic()-started
    compilation=llm.llm_engine.vllm_config.compilation_config
    effective_graph={"mode":compilation.cudagraph_mode.name,
                     "capture_sizes":list(compilation.cudagraph_capture_sizes or [])}
    if profile is not None:
        require(effective_graph["mode"]==profile and effective_graph["capture_sizes"]==s["compilation_config"]["cudagraph_capture_sizes"],
                "selected_diagnostic_effective_graph")
    tokenizer=llm.get_tokenizer()
    rows={};entries=[]
    items=payload["items"]
    require(isinstance(items,list) and len({x["id"] for x in items})==len(items)>0,"selected_request_coverage")
    for item in items:
        req=item["request"]
        native,ids,stop=tokenized(adapter,req,spec["id"],s["max_tokens"],tokenizer)
        row={"id":item["id"],"request_sha256":digest(req),"native_request_sha256":digest(native),
             "prompt_ids_sha256":digest(ids),"input_tokens":len(ids),"output_tokens":None,
             "cache_tokens":None,"finish_reason":None,"stop_reason":None,"text":None}
        if len(ids)+s["max_tokens"]>s["max_model_len"]:
            rows[item["id"]]={**row,"state":"context_overflow"}
        else:
            entries.append((item,row,ids,stop))
    t=time.monotonic()
    if entries:
        out=llm.generate([{"prompt_token_ids":ids} for _,_,ids,_ in entries],
            [SamplingParams(temperature=s["temperature"],max_tokens=s["max_tokens"],n=1,
                stop=stop or None,skip_special_tokens=True,include_stop_str_in_output=False)
                for _,_,_,stop in entries],use_tqdm=False)
        require(len(out)==len(entries),"selected_native_output_coverage")
        for (item,row,ids,_),response in zip(entries,out,strict=True):
            require(list(response.prompt_token_ids)==ids and len(response.outputs)==1,"selected_native_prompt_binding")
            completion=response.outputs[0];text=completion.text;finish=completion.finish_reason
            require(isinstance(text,str) and finish in {"stop","length"} and len(completion.token_ids)<=s["max_tokens"],
                    "selected_native_output_shape")
            state=("length" if finish=="length" else "invalid_text" if not text.strip() or "<|plamo:" in text or not completion.token_ids else "succeeded")
            rows[item["id"]]={**row,"state":state,"finish_reason":finish,"stop_reason":completion.stop_reason,
                "text":text.strip(),"output_tokens":len(completion.token_ids),
                "cache_tokens":getattr(response,"num_cached_tokens",None)}
    infer_s=time.monotonic()-t
    assert_unchanged(identity)
    return {"schema":"specialist-worker/v1","input_sha256":digest(payload),
            "identity":payload["identity"],"settings":s,"packages":versions,
            "device":"cuda:0","compute_capability":"12.0","torch_cuda":torch.version.cuda,
            "worker_sha256":file_sha(__file__),"python_sha256":file_sha(sys.executable),
            "quantization_sha256":digest(quant),"architecture":arch,"rope_proof":rope,"overlay":overlay,
            "compiler_cache":cache_receipt,"effective_graph":effective_graph,
            "diagnostic_graph_mode":profile,
            "batch_load_s":load_s,"batch_infer_s":infer_s,
            "rows":[rows[x["id"]] for x in items]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();payload=private_read(a.input)
    write_private(a.output,run(payload,a.input.parent))

if __name__=="__main__":
    main()
