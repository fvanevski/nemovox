import json
import tomllib
import pytest
from scripts.qualify_native_error_recovery import kwargs_from_wire, non_speculative, wire
from nvidia_transcribe.ninfer_messages_client import wire_body, wire_bytes

def test_non_spec_derivative_only_changes_speculation():
    original='[engine]\ndevice = 0\n[speculative]\nbackend = "dflash2"\ndraft_tokens = 7\nproposal_head = "full"\nlength_policy = "adaptive"\n[server]\nport = 18082\n'
    result=tomllib.loads(non_speculative(original))
    expected=tomllib.loads(original);expected["speculative"]={"backend":"none"}
    assert result==expected
    with pytest.raises(ValueError):non_speculative(original.replace('"dflash2"','"mtp"'))

def test_exact_wire_roundtrip_and_no_drift():
    body,_=wire_body([{"role":"system","content":"rules"},{"role":"user","content":"例"}],
        8192,1024,"xhigh",{"type":"json_schema","schema":{"type":"object"}},0.)
    raw=wire_bytes(body)
    assert wire(kwargs_from_wire(raw))==raw
    with pytest.raises(ValueError,match="roundtrip"):kwargs_from_wire(json.dumps(body).encode())
