"""Exact-preimage Hunyuan dynamic-RoPE graph backport from #59.

Apache-2.0 upstream vLLM PR #58064. Private process-local overlay only.
"""
import hashlib
import importlib.util
import shutil
from pathlib import Path
from nvidia_transcribe.selected_models import require, file_sha

OLD_BASE="9f045173f372ab49b05adeb2d480084fbb2933a4"
OLD_UTILS="a39dd8f73b753062798e5476e6cbaa2c1bc7432a"
UPSTREAM="9fcb574bb95bedd1418cbc445b2ddbc992619d6d"

def git_blob(data):
    return hashlib.sha1(("blob %d\0"%len(data)).encode()+data).hexdigest()

def replace_once(s,old,new):
    require(s.count(old)==1,"upstream_patch_anchor")
    return s.replace(old,new,1)

# Scoped adaptation of vLLM PR #58064, Apache-2.0, copyright vLLM contributors.
# The exact v0.32.0 two-file preimages are required before applying.
def patch_sources(base,utils):
    require(git_blob(base)==OLD_BASE and git_blob(utils)==OLD_UTILS,"upstream_patch_preimage")
    b=base.decode()
    u=utils.decode()
    b=replace_once(b,"    can_enable_torch_compile,\n","    can_enable_torch_compile,\n    disable_noop_dynamic_rope,\n")
    b=replace_once(b,"        self.pipeline_parallel()\n","        self.pipeline_parallel()\n        disable_noop_dynamic_rope(self.model.get_decoder(), vllm_config)\n")
    # Use exact preimage digest plus function boundary; docstring backticks
    # differ from the displayed excerpt. Replace only this final function.
    marker='def can_enable_torch_compile(vllm_config: "VllmConfig") -> bool:'
    require(u.count(marker)==1,"upstream_patch_function")
    start=u.index(marker)
    require(u[start:].strip().endswith('return all(rp["rope_type"] != "dynamic" for rp in iter_rope_parameters(text_config))'),"upstream_patch_tail")
    u=u[:start]+'''def dynamic_rope_update_is_noop(vllm_config: "VllmConfig") -> bool:
    text_config = vllm_config.model_config.hf_config.get_text_config()
    max_position_embeddings = getattr(text_config, "max_position_embeddings", None)
    return max_position_embeddings is not None and vllm_config.model_config.max_model_len <= max_position_embeddings


def can_enable_torch_compile(vllm_config: "VllmConfig") -> bool:
    text_config = vllm_config.model_config.hf_config.get_text_config()
    rope_types = {rp["rope_type"] for rp in iter_rope_parameters(text_config)}
    if "dynamic" not in rope_types:
        return True
    return "longrope" not in rope_types and dynamic_rope_update_is_noop(vllm_config)


def disable_noop_dynamic_rope(model: nn.Module, vllm_config: "VllmConfig") -> None:
    if not dynamic_rope_update_is_noop(vllm_config):
        return
    for module in model.modules():
        rope_type = getattr(module, "rope_type", None)
        if not hasattr(module, "max_seq_len_cached") or rope_type is None:
            continue
        if isinstance(rope_type, dict):
            module.rope_type = {
                k: "default" if v == "dynamic" else v for k, v in rope_type.items()
            }
        elif rope_type == "dynamic":
            module.rope_type = "default"
'''
    compile(b,"base.py","exec")
    compile(u,"utils.py","exec")
    return b.encode(),u.encode()

def vllm_sources(pkg):
    root=Path(pkg)/"model_executor/models/transformers"
    return root/"base.py",root/"utils.py"

def has_fix(base,utils):
    return (b"disable_noop_dynamic_rope(" in base and
            b"def disable_noop_dynamic_rope(" in utils and
            b"def dynamic_rope_update_is_noop(" in utils)

def host_overlay(root):
    spec=importlib.util.find_spec("vllm")
    require(spec is not None and spec.origin,"vllm_package")
    pkg=Path(spec.origin).resolve().parent
    a,b=vllm_sources(pkg)
    x,y=a.read_bytes(),b.read_bytes()
    if has_fix(x,y):
        return None,{"mode":"installed_helper","base_sha256":file_sha(a),"utils_sha256":file_sha(b)}
    px,py=patch_sources(x,y)
    # Private package copy; never write to the installed venv. Existing
    # extensions and package data copied; original distribution metadata stays.
    size=sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file())
    require(shutil.disk_usage(root).free>=22*2**30+size,"overlay_storage")
    dest=root/"overlay"
    dest.mkdir(mode=0o700)
    shutil.copytree(pkg,dest/"vllm",ignore=shutil.ignore_patterns("__pycache__",".git"))
    pa,pb=vllm_sources(dest/"vllm")
    pa.write_bytes(px);pb.write_bytes(py)
    require(a.read_bytes()==x and b.read_bytes()==y,"installed_source_drift")
    return dest,{"mode":"private_upstream_backport","upstream_head":UPSTREAM,
                 "original_base_blob":git_blob(x),"original_utils_blob":git_blob(y),
                 "base_sha256":file_sha(pa),"utils_sha256":file_sha(pb)}

def prove_rope(model_path,max_len):
    import torch
    from types import SimpleNamespace
    from transformers import AutoConfig,HunYuanDenseV1Config
    from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import HunYuanDenseV1RotaryEmbedding
    from vllm.model_executor.models.transformers import utils,base
    require(has_fix(Path(base.__file__).read_bytes(),Path(utils.__file__).read_bytes()),"upstream_rope_fix_absent")
    def vc(config,bound):
        return SimpleNamespace(model_config=SimpleNamespace(hf_config=config,max_model_len=bound))
    actual=AutoConfig.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    actual_text=actual.get_text_config()
    limit=getattr(actual_text,"max_position_embeddings",None)
    require(type(limit) is int and max_len<=limit
            and utils.dynamic_rope_update_is_noop(vc(actual,max_len))
            and utils.can_enable_torch_compile(vc(actual,max_len)),"actual_rope_bound")
    tiny=HunYuanDenseV1Config(hidden_size=64,num_attention_heads=4,num_hidden_layers=1,
                             head_dim=16,max_position_embeddings=128,
                             rope_parameters={"rope_type":"dynamic","factor":4.0,"rope_theta":1e4,"alpha":1e3})
    m=HunYuanDenseV1RotaryEmbedding(tiny)
    x=torch.zeros(1,8,64);pos=torch.arange(120,128)[None,:]
    expected=m(x,pos)
    before=m.inv_freq.clone()
    utils.disable_noop_dynamic_rope(m,vc(tiny,128))
    original=torch.max
    def no_sync(*a,**k):
        raise AssertionError("dynamic rope update still syncs")
    try:
        torch.max=no_sync
        got=m(x,pos)
    finally:
        torch.max=original
    require(torch.equal(before,m.inv_freq) and all(torch.equal(e,g) for e,g in zip(expected,got,strict=True)),
            "rope_numerical_drift")
    require(not utils.dynamic_rope_update_is_noop(vc(tiny,129))
            and not utils.can_enable_torch_compile(vc(tiny,129)),"rope_overflow_guard")
    return {"base_sha256":file_sha(base.__file__),"utils_sha256":file_sha(utils.__file__),
            "max_model_len":max_len,"max_position_embeddings":limit,
            "tiny_hunyuan_frequency_and_output_equal":True,"overflow_guard":True}


