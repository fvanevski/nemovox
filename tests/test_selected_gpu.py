"""Shared GPU capacity and strictly owned release regressions."""
from types import SimpleNamespace

import pytest

from nvidia_transcribe import selected_gpu as gpu
from nvidia_transcribe import specialist_runtime as runtime


def telemetry(monkeypatch, *, free=29022, compute=""):
    def capture(argv):
        if argv[1].startswith("--query-gpu"):
            return f"{32607-free}, {free}, 32607"
        return compute
    monkeypatch.setattr(gpu, "capture", capture)


@pytest.mark.parametrize("compute", [
    "11, /usr/bin/kwin_wayland, 350\n22, text-embeddings-router, 1726",
    "33, Plex Transcoder, 512\n44, player, [N/A]",
    "",
])
def test_capacity_admits_unrelated_workloads(monkeypatch, compute):
    telemetry(monkeypatch, compute=compute)
    monkeypatch.setattr(gpu, "member", lambda *args: pytest.fail("Unowned startup has no group"))
    monkeypatch.setattr(gpu, "process_start", lambda *args: pytest.fail("No unrelated identity inspection"))
    sampler = gpu.SampledGPU(27000)
    assert sampler.before["free_mib"] == 29022
    assert sampler.before["nonowned_compute_count"] == len(compute.splitlines())
    assert sampler.before["owned_mib"] == 0


@pytest.mark.parametrize("minimum", [24000, 27000])
def test_insufficient_capacity_still_blocks(monkeypatch, minimum):
    telemetry(monkeypatch, free=minimum-1, compute="11, embeddings, 1726")
    with pytest.raises(ValueError, match="selected_gpu_capacity"):
        gpu.SampledGPU(minimum)
    telemetry(monkeypatch, free=minimum, compute="11, embeddings, 1726")
    assert gpu.SampledGPU(minimum).before["free_mib"] == minimum


def test_owned_accounting_and_unknown_external_memory(monkeypatch):
    telemetry(monkeypatch, free=2000, compute="11, worker, 25000\n22, external, [N/A]\n33, player, 512")
    monkeypatch.setattr(gpu, "member", lambda pid, group: pid == 11 and group == "/owned")
    monkeypatch.setattr(gpu, "process_start", lambda pid: "100" if pid == 11 else pytest.fail("External PID"))
    row = gpu.sample("/owned")
    assert row["owned_mib"] == 25000 and row["owned_pids"] == {11: "100"}
    assert row["nonowned_known_mib"] == 512
    assert row["nonowned_memory_unknown_count"] == 1
    assert row["nonowned_compute_count"] == 2
    telemetry(monkeypatch, compute="11, worker, [N/A]")
    with pytest.raises(ValueError, match="selected_owned_gpu_memory_unknown"):
        gpu.sample("/owned")


def test_release_allows_external_churn_but_next_acquisition_checks_capacity(monkeypatch):
    telemetry(monkeypatch, free=29022, compute="22, embeddings, 1726")
    sampler = gpu.SampledGPU(27000)
    monkeypatch.setattr(gpu, "member", lambda pid, group: pid == 11)
    monkeypatch.setattr(gpu, "process_start", lambda pid: "100")
    telemetry(monkeypatch, free=2000, compute="11, worker, 25000\n22, embeddings, 1726")
    sampler.capture_release_boundary("/owned")
    telemetry(monkeypatch, free=26000, compute="33, plex, 3500\n22, embeddings, 1726")
    monkeypatch.setattr(gpu, "members", lambda group: [])
    receipt = sampler.finish("/owned")
    assert receipt["gpu_restored"] is True
    assert receipt["device_free_delta_mib"] == 26000-29022
    assert receipt["after_nonowned_compute_count"] == 2
    assert receipt["sampled_owned_peak_mib"] == 25000
    with pytest.raises(ValueError, match="selected_gpu_capacity"):
        gpu.SampledGPU(27000)


def test_release_requires_empty_group(monkeypatch):
    monkeypatch.setattr(gpu, "members", lambda group: [11])
    with pytest.raises(ValueError, match="selected_unit_members_remaining"):
        gpu.released_sample("/owned", {})


@pytest.mark.parametrize("current_start", ["100", None])
def test_release_waits_for_observed_owned_context(monkeypatch, current_start):
    monkeypatch.setattr(gpu, "members", lambda group: [])
    monkeypatch.setattr(gpu, "member", lambda *args: False)
    monkeypatch.setattr(gpu, "process_start", lambda pid: current_start)
    telemetry(monkeypatch, compute="11, residual, 512")
    times = iter([0, 31])
    monkeypatch.setattr(gpu.time, "monotonic", lambda: next(times))
    with pytest.raises(ValueError, match="selected_owned_gpu_context_remaining"):
        gpu.released_sample("/owned", {11: "100"})


def test_release_accepts_verified_pid_reuse(monkeypatch):
    monkeypatch.setattr(gpu, "members", lambda group: [])
    monkeypatch.setattr(gpu, "member", lambda *args: False)
    monkeypatch.setattr(gpu, "process_start", lambda pid: "200")
    telemetry(monkeypatch, compute="11, new-player, 512")
    assert gpu.released_sample("/owned", {11: "100"})["nonowned_compute_count"] == 1


def test_cleanup_still_releases_owned_unit_on_telemetry_error():
    from nvidia_transcribe.resource_lifecycle import ResourceLifecycleError

    events = []
    def fail(group):
        events.append("capture")
        raise ValueError("unavailable telemetry")
    sampler = SimpleNamespace(finish_sampling=lambda: events.append("stop_sampling"),
                              capture_release_boundary=fail,
                              finish=lambda group: pytest.fail("Cannot claim release proof"))
    unit = SimpleNamespace(group="/owned",
                           release=lambda **kw: events.append(("release", kw)),
                           finalize=lambda: pytest.fail("Journal must be retained"))
    with pytest.raises(ResourceLifecycleError) as exc:
        runtime._cleanup(unit, sampler, None, port=18081)
    assert exc.value.status == "selected_release_unverified"
    assert events == ["stop_sampling", "capture", ("release", {"port": 18081})]


def test_invalid_device_telemetry_still_blocks(monkeypatch):
    monkeypatch.setattr(gpu, "capture", lambda argv: "100, 200, 0")
    with pytest.raises(ValueError, match="selected_gpu_telemetry"):
        gpu.SampledGPU(24000)


@pytest.mark.parametrize("release_verified", [True, False])
def test_orphan_release_uses_owned_evidence_not_global_baseline(tmp_path, monkeypatch, release_verified):
    import json
    from pathlib import Path
    from nvidia_transcribe import owned_model_unit as units

    unit_name = "nemovox-basalt-" + "a"*32 + ".service"
    group = "/user.slice/" + unit_name
    journal = tmp_path / "selected.json"
    journal.write_text(json.dumps({
        "schema": "nemovox-selected-unit/v1", "unit": unit_name,
        "description": "Nemovox owned " + unit_name, "argv": ["engine", "--config", "private"],
        "cwd": "/workspace", "group": group, "invocation": "b"*32,
        "owner_pid": 12345, "owner_start": "old",
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "baseline": {"free_mib": 30000, "protected": {"99": {"historical": True}}},
    }))
    journal.chmod(0o600)
    events = []
    monkeypatch.setattr(units, "process_start", lambda pid: None)
    def before(actual_group):
        assert actual_group == group
        events.append("sample")
        return {"owned_pids": {11: "100"}}
    monkeypatch.setattr(gpu, "sample", before)
    def release(self, port=None):
        assert self.unit == unit_name and self.group == group
        assert self.invocation == "b"*32 and port == 18081
        events.append("release")
    monkeypatch.setattr(units.OwnedUnit, "release", release)
    def verify(actual_group, observed):
        assert actual_group == group and observed == {11: "100"}
        events.append("verify")
        if not release_verified:
            raise ValueError("selected_owned_gpu_context_remaining")
        return {"free_mib": 26000}
    monkeypatch.setattr(gpu, "released_sample", verify)
    if release_verified:
        assert units.recover_selected(journal) is True
        assert not journal.exists()
    else:
        with pytest.raises(ValueError, match="selected_owned_gpu_context_remaining"):
            units.recover_selected(journal)
        assert journal.exists()
    assert events == ["sample", "release", "verify"]
