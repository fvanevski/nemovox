"""C4 private runtime admission and isolated execution primitives."""
from __future__ import annotations
import hashlib
import importlib.metadata as md
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
from scripts.capability_eval import require, digest, private_root, write_private, read_private
from scripts.capability_adapters import file_sha

ROOT=Path(__file__).resolve().parents[1]
CONTRACT=ROOT/"docs/capability-evaluation/ISSUE_59_C4_CONTRACT.json"
OLD_BASE="9f045173f372ab49b05adeb2d480084fbb2933a4"
OLD_UTILS="a39dd8f73b753062798e5476e6cbaa2c1bc7432a"
UPSTREAM="9fcb574bb95bedd1418cbc445b2ddbc992619d6d"
IMAGE_TAGS=("vllm/vllm-openai:latest","vllm/vllm-openai:nightly")
C2_CACHE=Path("/workspace/nemovox-issue59-c2.t67hvzER/plamo-nvfp4/worker-7i1bsfhx/home/cache/vllm/flashinfer_autotune_cache/0.7.0.post1/120f/010ab276609df416b3982a3649e704f160672464cbe5015962fcf26d0b08a814/autotune_configs_dp0_rank0.json")
CACHE_REL=Path("vllm/flashinfer_autotune_cache/0.7.0.post1/120f/010ab276609df416b3982a3649e704f160672464cbe5015962fcf26d0b08a814/autotune_configs_dp0_rank0.json")

def c4_contract():
    return json.loads(CONTRACT.read_text(encoding="utf-8"))

def profile(name):
    if name == "c7-plamo-decision-cap256":
        from scripts.capability_c7_runtime import c7_contract
        from copy import deepcopy
        p=deepcopy(next(p for p in c7_contract()["natural_profiles"] if p["id"]=="c7-plamo-native-dev"))
        p["id"]=name
        p["settings"]["max_tokens"]=256
        return p
    if name.startswith("c7-"):
        from scripts.capability_c7_runtime import c7_contract
        c=c7_contract()
        return next(p for p in c["profiles"]+c["natural_profiles"] if p["id"]==name)
    if name.startswith("c6-"):
        from scripts.capability_c6_runtime import c6_contract
        return next(p for p in c6_contract()["profiles"] if p["id"]==name)
    if name.startswith("c5-"):
        from scripts.capability_c5_runtime import c5_contract
        return next(p for p in c5_contract()["profiles"] if p["id"]==name)
    return next(p for p in c4_contract()["profiles"] if p["id"]==name)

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

def runtime_identity(packages):
    result={"python":sys.version,"packages":{k:md.version(k) for k in packages},
            "python_sha256":file_sha(sys.executable)}
    if "vllm" in packages:
        spec=importlib.util.find_spec("vllm")
        require(spec and spec.origin,"vllm_origin")
        a,b=vllm_sources(Path(spec.origin).resolve().parent)
        result.update(vllm_base_sha256=file_sha(a),vllm_utils_sha256=file_sha(b))
    return result

def docker_output(*args,timeout=30):
    return subprocess.check_output(["docker",*args],text=True,timeout=timeout).strip()

def image_record(tag):
    require(tag in IMAGE_TAGS,"image_tag_not_approved")
    raw=json.loads(docker_output("image","inspect",tag))
    require(len(raw)==1 and tag in (raw[0].get("RepoTags") or []),"local_image_tag")
    r=raw[0]
    require(re.fullmatch(r"sha256:[a-f0-9]{64}",r["Id"]) and r.get("Os")=="linux","local_image_identity")
    return {"tag":tag,"id":r["Id"],"repo_digests":r.get("RepoDigests") or [],
            "architecture":r["Architecture"],"created":r["Created"]}

def snapshot_images(path):
    rows={}
    for tag in IMAGE_TAGS:
        try:
            rows[tag]=image_record(tag)
        except (OSError,subprocess.SubprocessError,ValueError,KeyError):
            rows[tag]={"tag":tag,"unavailable":True}
    write_private(path,{"schema":"nemovox-c4-local-images/v1","images":rows})

def pinned_image(path,tag):
    snap=read_private(path)
    require(snap["schema"]=="nemovox-c4-local-images/v1" and set(snap["images"])==set(IMAGE_TAGS),
            "image_snapshot")
    record=snap["images"][tag]
    require(not record.get("unavailable") and record["tag"]==tag,"local_image_unavailable")
    if tag==IMAGE_TAGS[1]:
        stable=snap["images"][IMAGE_TAGS[0]]
        require(stable.get("id")!=record["id"],"duplicate_local_image")
    # No retag/pull; same ID currently reachable from the admitted tag.
    require(image_record(tag)==record,"image_snapshot_drift")
    return record

def container_args(record,root,assets,env,name):
    require(re.fullmatch(r"sha256:[a-f0-9]{64}",record["id"]),"container_image_id")
    args=["docker","create","--pull=never","--name",name,"--label","nemovox.issue59.c4="+name,
          "--network=none","--read-only","--cap-drop=ALL","--security-opt=no-new-privileges",
          "--user",f"{os.getuid()}:{os.getgid()}","--gpus","device=0","--shm-size=4g",
          "--tmpfs","/tmp:rw,nosuid,nodev,size=4g","--init","--workdir",str(ROOT),
          "--entrypoint","python"]
    for path,ro in [(ROOT,True),(root,False),*[(Path(a),True) for a in assets]]:
        s=str(path)
        require("," not in s and path.resolve()==path,"mount_path")
        args+=["--mount",f"type=bind,src={s},dst={s}"+(",readonly" if ro else "")]
    for key,value in env.items():
        if key not in {"PATH","LD_LIBRARY_PATH","CUDA_HOME","LANG","LC_ALL"}:
            args+=["--env",key+"="+value]
    return args+[record["id"],"-B","-m","scripts.capability_specialist_worker",
                 "--input",str(root/"input.json"),"--output",str(root/"output.json")]

def owned_container(record,root,assets,env,log,timeout=1200):
    name="nemovox-c4-"+uuid.uuid4().hex
    cid=None
    try:
        cid=subprocess.check_output(container_args(record,root,assets,env,name),text=True,timeout=60).strip()
        require(re.fullmatch(r"[a-f0-9]{64}",cid),"container_id")
        info=json.loads(docker_output("container","inspect",cid))[0]
        require(info["Id"]==cid and info["Image"]==record["id"]
                and info["Config"]["Labels"]["nemovox.issue59.c4"]==name,"container_binding")
        with log.open("xb") as f:
            result=subprocess.run(["docker","start","-a",cid],stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
        require(result.returncode==0,"specialist_container_exit")
        end=json.loads(docker_output("container","inspect",cid))[0]
        require(not end["State"]["Running"] and end["State"]["ExitCode"]==0,"container_exit_state")
    finally:
        # A timeout during create can leave a named container; use only the
        # unique name/label created by this invocation. Never prune.
        try:
            info=json.loads(docker_output("container","inspect",cid or name))[0]
        except subprocess.CalledProcessError:
            info=None
        if info is not None:
            require(info["Config"]["Labels"].get("nemovox.issue59.c4")==name
                    and info["Image"]==record["id"] and (cid is None or info["Id"]==cid),
                    "container_cleanup_identity")
            docker_output("rm","-f",info["Id"],timeout=60)
            require(not docker_output("ps","-aq","--no-trunc","--filter","label=nemovox.issue59.c4="+name),
                    "container_release_unverified")
    return {"image":record,"container_id":cid,"removed":True}

def seed_plamo_cache(home,driver):
    require(driver=="620.73.04","cache_driver_drift")
    require(file_sha(sys.executable)=="93a93f4c8af5ae6f127fb0310f923d5fab89eb7257a0b801eec2e44b3f199840",
            "cache_interpreter_drift")
    p=C2_CACHE
    require(p.resolve()==p and p.is_file() and not p.is_symlink(),"c2_cache_missing")
    st=p.stat()
    require(st.st_uid==os.getuid() and not st.st_mode & 0o022 and st.st_nlink==1
            and 0<st.st_size<=32*2**20,"c2_cache_identity")
    raw=p.read_bytes()
    value=json.loads(raw)
    require(isinstance(value,(dict,list)) and bool(value),"c2_cache_json")
    target=home/"cache"/CACHE_REL
    target.parent.mkdir(parents=True,exist_ok=False)
    fd=os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(raw)
    require(file_sha(target)==hashlib.sha256(raw).hexdigest(),"cache_copy_identity")
    return {"source":str(p),"relative_path":str(CACHE_REL),"sha256":file_sha(target),
            "bytes":len(raw),"prior_content_hash_available":False,
            "scope":"autotune JSON only; no compiled executable cache"}
