"""Regression for a closing native HTTP connection at selected-unit release."""
from types import SimpleNamespace
import subprocess

import pytest

from nvidia_transcribe import owned_model_unit as units, resource_lifecycle as lifecycle
from nvidia_transcribe.specialist_runtime import _cleanup


@pytest.mark.parametrize("case", [
    "clear", "drains", "busy", "inspection_error", "inspection_timeout",
    "inspection_unavailable", "invocation_changed", "group_changed",
    "port_remains", "worker_without_port",
])
def test_selected_release_waits_only_for_verified_natural_drain(tmp_path, monkeypatch, case):
    # Exercise the real release, ownership validation, socket predicate, and
    # cleanup/journal sequencing, without a GPU or a real systemd mutation.
    unit = object.__new__(units.OwnedUnit)
    unit.unit = "nemovox-qwen4-" + "a" * 32 + ".service"
    unit.description = "Nemovox owned " + unit.unit
    unit.argv = ["engine", "--config", "private.toml"]
    unit.group = "/owned/" + unit.unit
    unit.invocation = "b" * 32
    unit.submitted = True
    unit.journal = tmp_path / "selected.json"
    unit.journal.write_text("retained ownership evidence")
    clock = [0.0]
    probes = []
    stops = []
    events = []

    def sleep(seconds):
        assert 0 < seconds <= .1
        clock[0] += seconds

    monkeypatch.setattr(units, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=sleep))

    def state(name):
        assert name == unit.unit
        if stops:
            return {"LoadState": "not-found"}
        invocation = ("c" * 32 if case == "invocation_changed" and probes
                      else "b" * 32)
        group = ("/different/" + unit.unit if case == "group_changed" and probes
                 else "/owned/" + unit.unit)
        return {"LoadState": "loaded", "Transient": "yes",
                "Description": unit.description, "KillMode": "control-group",
                "InvocationID": invocation, "ControlGroup": group,
                "ActiveState": "active", "MainPID": "123"}

    monkeypatch.setattr(units, "unit_state", state)
    monkeypatch.setattr(units, "unit_argv", lambda name: unit.argv)

    def inspect(args, **kwargs):
        assert args == ["ss", "-Htn", "state", "established", "( sport = :8001 )"]
        assert kwargs["timeout"] == 5
        probes.append(clock[0])
        if case == "inspection_timeout":
            clock[0] += 5
            raise subprocess.TimeoutExpired(args, 5)
        if case == "inspection_unavailable":
            raise FileNotFoundError("ss")
        if case == "inspection_error":
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="error")
        busy = (case in {"busy", "invocation_changed", "group_changed"}
                or (case == "drains" and len(probes) <= 2))
        return subprocess.CompletedProcess(args, 0, stdout="connected" if busy else "")

    monkeypatch.setattr(lifecycle.subprocess, "run", inspect)

    def ctl(*args, **kwargs):
        assert args == ("stop", unit.unit)
        assert kwargs["timeout"] == 60
        if case == "drains":
            assert len(probes) == 3
        stops.append(args)
        events.append("stop")

    monkeypatch.setattr(units, "ctl", ctl)
    monkeypatch.setattr(units, "members", lambda group: [])
    monkeypatch.setattr(units, "listeners", lambda port: ["remaining"] if case == "port_remains" else [])

    def finish(group):
        assert stops and unit.journal.exists()
        events.append("finish")
        return {"gpu_restored": True}

    sampler = SimpleNamespace(
        finish_sampling=lambda: events.append("finish_sampling"),
        capture_release_boundary=lambda group: events.append("capture"),
        finish=finish,
    )
    port = None if case == "worker_without_port" else 8001
    failures = {
        "busy": "selected_external_clients",
        "inspection_error": "selected_external_clients",
        "inspection_timeout": "selected_external_clients",
        "inspection_unavailable": "selected_external_clients",
        "invocation_changed": "selected_unit_invocation_changed",
        "group_changed": "selected_unit_cgroup_changed",
        "port_remains": "selected_port_not_released",
    }
    if case in failures:
        with pytest.raises(lifecycle.ResourceLifecycleError) as error:
            _cleanup(unit, sampler, tmp_path, port=port)
        assert error.value.status == "selected_release_unverified"
        assert str(error.value.__cause__) == failures[case]
        assert unit.journal.exists()
        assert bool(stops) == (case == "port_remains")
        assert "finish" not in events
    else:
        assert _cleanup(unit, sampler, tmp_path, port=port) == {"gpu_restored": True}
        assert events == ["finish_sampling", "capture", "stop", "finish"]
        assert not unit.journal.exists()
    if case == "clear":
        assert probes == [0.0]
        assert clock[0] == 0.0
    elif case == "drains":
        assert probes == pytest.approx([0.0, .1, .2])
    elif case == "worker_without_port":
        assert not probes and clock[0] == 0.0
    elif case in {"invocation_changed", "group_changed", "inspection_timeout"}:
        assert len(probes) == 1
    elif case in {"busy", "inspection_error", "inspection_unavailable"}:
        assert len(probes) > 1
        assert clock[0] == pytest.approx(3.0)


@pytest.mark.parametrize("schema,port,expected", [
    ("nemovox-selected-unit/v1",None,8001),
    ("nemovox-selected-unit/v2",18082,18082),
    ("nemovox-selected-unit/v2",8001,None),
    ("nemovox-selected-unit/v2",None,None),
    ("nemovox-selected-unit/v1",18082,None),
])
def test_orphan_recovery_never_retargets_historical_endpoint(tmp_path,monkeypatch,schema,port,expected):
    import json
    from pathlib import Path
    from nvidia_transcribe import selected_gpu
    name="nemovox-qwen4-"+"a"*32+".service"
    path=tmp_path/"journal.json"
    doc={"schema":schema,"unit":name,"description":"Nemovox owned "+name,
         "argv":["engine","--config","private.toml"],"cwd":str(tmp_path),
         "group":"/owned/"+name,"invocation":"b"*32,"owner_pid":123,
         "owner_start":"100","boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    if port is not None:doc["port"]=port
    path.write_text(json.dumps(doc))
    path.chmod(0o600)
    monkeypatch.setattr(units,"process_start",lambda _:None)
    calls=[]
    monkeypatch.setattr(units.OwnedUnit,"release",lambda self,port=None:calls.append(port))
    monkeypatch.setattr(selected_gpu,"sample",lambda group:{"owned_pids":[]})
    monkeypatch.setattr(selected_gpu,"released_sample",lambda group,pids:None)
    if expected is None:
        with pytest.raises(ValueError,match="selected_journal_port"):
            units.recover_selected(path)
        assert not calls and path.exists()
    else:
        assert units.recover_selected(path)
        assert calls==[expected] and not path.exists()
