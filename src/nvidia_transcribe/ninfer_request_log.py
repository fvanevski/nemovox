"""Bounded incremental reader for the observed NInfer schema-v33 native log.

A log projection is authoritative only within a fresh, exclusively owned
session, for the single start/done pair appended after the actual POST.
No fabricated provider echo, cache, or native session history.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from nvidia_transcribe.ninfer_native_contract import private_stat, require, sha, identity, integer

SCHEMA = 33
ARTIFACT = "ninfer_serve_request_log"
MAX_SEGMENT = 64 * 1024 * 1024
EVENTS = {"startup_config","server_start","throughput","request_start","request_done"}


def unique(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,"ninfer_log_duplicate_key")
        d[k]=v
    return d


def parse(raw):
    return json.loads(raw,object_pairs_hook=unique,
                      parse_constant=lambda _: require(False,"ninfer_nonfinite_json"))


def project(start,done,response_id):
    """Use actual v33 raw paths; do not infer unreported effective effort."""
    require(start["event"]=="request_start" and done["event"]=="request_done"
            and start["server_instance_id"]==done["server_instance_id"]
            and integer(start["timestamp_unix_ms"]) and integer(done["timestamp_unix_ms"])
            and start["timestamp_unix_ms"]<=done["timestamp_unix_ms"],
            "ninfer_log_pair_identity")
    req=done["request"]
    require(isinstance(req,dict) and start["request"]==req
            and req["response_id"]==response_id
            and identity(req["http_request_id"]) and integer(req["request_id"])
            and integer(req["engine_request_id"])
            and type(done["generation"]["engine_request_id"]) is int
            and done["generation"]["engine_request_id"]==req["engine_request_id"],
            "ninfer_log_request_binding")
    result=done["result"]
    return {**{k:req[k] for k in ("response_id","http_request_id","requested_output_tokens",
        "requested_output_tokens_source","requested_reasoning_effort","enable_thinking")},
        "thinking_budget_request":req["thinking_budget"],
        "thinking_budget_result":result["thinking_budget"],
        "sampling":{"temperature":req["sampling"]["temperature"]},
        **{k:result[k] for k in ("prompt_tokens","prefix_cache_hit_tokens","completion_tokens",
            "computed_prefill_tokens","model_thinking_tokens","thinking_control_tokens",
            "thinking_control_applied","finish_reason")},
        "constraint":{k:done["constraint"][k] for k in ("complete","terminated")}}


class NativeLogCursor:
    def __init__(self,path,guard,*,wait_s=5.0):
        self.path=Path(path)
        self.guard=guard
        self.wait_s=wait_s
        self.offset=0
        self.file_identity=None
        self.server_instance_id=None
        self.seen_response_ids=set()
        self.seen_http_ids=set()
        self.seen_request_ids=set()
        self.seen_engine_ids=set()
        self.startup_events=[]
        deadline=time.monotonic()+wait_s
        while True:
            for row,_ in self.read_new():
                require(row["event"] not in ("request_start","request_done"),"ninfer_nonfresh_log")
                if row["event"]!="throughput":
                    self.startup_events.append(row["event"])
            require(len(self.startup_events)<=2,"ninfer_log_startup_duplicate")
            if self.startup_events==["startup_config","server_start"]:
                break
            require(time.monotonic()<deadline,"ninfer_log_startup_missing")
            time.sleep(.05)

    def read_new(self):
        self.guard()
        fd=os.open(self.path,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,"rb") as f:
            st=os.fstat(f.fileno())
            key=(st.st_dev,st.st_ino)
            require(private_stat(st) and (self.file_identity is None or self.file_identity==key)
                    and self.offset<=st.st_size<=self.offset+MAX_SEGMENT,
                    "ninfer_log_file_identity")
            self.file_identity=key
            f.seek(self.offset)
            data=f.read(st.st_size-self.offset)
            require(len(data)==st.st_size-self.offset,"ninfer_log_read_length")
            end=data.rfind(b"\n")+1
            self.offset+=end
        later=self.path.lstat()
        require(private_stat(later) and (later.st_dev,later.st_ino)==key
                and later.st_size>=st.st_size,"ninfer_log_replaced")
        rows=[]
        for raw in data[:end].splitlines(keepends=True):
            row=parse(raw)
            require(isinstance(row,dict) and row.get("artifact_type")==ARTIFACT
                    and type(row.get("schema_version")) is int and row["schema_version"]==SCHEMA
                    and identity(row.get("server_instance_id"))
                    and integer(row.get("timestamp_unix_ms"))
                    and row.get("event") in EVENTS,"ninfer_log_envelope")
            if self.server_instance_id is None:
                self.server_instance_id=row["server_instance_id"]
            require(row["server_instance_id"]==self.server_instance_id,"ninfer_log_session_changed")
            rows.append((row,raw))
        self.guard()
        return rows

    def assert_idle(self):
        require(all(row["event"]=="throughput" for row,_ in self.read_new()),
                "ninfer_unexpected_inter_request_activity")

    def terminal(self,response_id):
        require(identity(response_id) and response_id not in self.seen_response_ids,
                "ninfer_duplicate_response_id")
        start=done=None
        deadline=time.monotonic()+self.wait_s
        while True:
            for row,raw in self.read_new():
                event=row["event"]
                if event=="throughput":
                    continue
                if event=="request_start":
                    require(start is None and done is None,"ninfer_multiple_request_starts")
                    start=(row,raw)
                elif event=="request_done":
                    require(start is not None and done is None,"ninfer_unmatched_request_done")
                    done=(row,raw)
                else:
                    require(False,"ninfer_log_session_restarted")
            if done is not None:
                break
            require(time.monotonic()<deadline,"ninfer_native_terminal_missing")
            time.sleep(.05)
        projected=project(start[0],done[0],response_id)
        req=done[0]["request"]
        for k,seen in (("http_request_id",self.seen_http_ids),("request_id",self.seen_request_ids),
                       ("engine_request_id",self.seen_engine_ids)):
            require(req[k] not in seen,"ninfer_duplicate_request_identity")
            seen.add(req[k])
        self.seen_response_ids.add(response_id)
        return projected,{"server_instance_id":self.server_instance_id,
                          "native_log_sha256":sha(done[1]),"native_start_sha256":sha(start[1]),
                          "native_request_id":req["request_id"],"engine_request_id":req["engine_request_id"]}
