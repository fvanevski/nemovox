"""Capacity-based single-GPU admission and owned-allocation release evidence.

Other workloads are observations, not ownership claims or admission denials.
The caller's cooperative lease and exact transient-unit checks are mandatory.
"""
from __future__ import annotations

import csv
import threading
import time

from nvidia_transcribe.owned_model_unit import capture, member, members, process_start
from nvidia_transcribe.selected_models import require


def _start(pid):
    # Only used for previously observed owned PIDs, to distinguish reuse.
    try:
        return process_start(pid)
    except (OSError, ValueError, IndexError):
        return None


def sample(group=None):
    def query(arg):
        return capture(["nvidia-smi", arg, "--format=csv,noheader,nounits"])

    device = list(csv.reader(query("--query-gpu=memory.used,memory.free,memory.total").splitlines()))
    require(len(device) == 1 and len(device[0]) == 3, "selected_single_gpu_sample")
    used, free, total = [int(v.strip()) for v in device[0]]
    require(total > 0 and 0 <= used <= total and 0 <= free <= total,
            "selected_gpu_telemetry")
    owned = external = unknown = count = 0
    compute_pids = set()
    owned_pids = {}
    for row in csv.reader(query("--query-compute-apps=pid,process_name,used_gpu_memory").splitlines()):
        require(len(row) == 3, "selected_compute_sample")
        pid = int(row[0].strip())
        require(pid > 0 and pid not in compute_pids, "selected_compute_pid")
        compute_pids.add(pid)
        value = row[2].strip()
        if group and member(pid, group):
            require(value.isdigit(), "selected_owned_gpu_memory_unknown")
            owned += int(value)
            owned_pids[pid] = _start(pid)
        else:
            count += 1
            if value.isdigit():
                external += int(value)
            else:
                # Device-wide free memory remains authoritative for capacity.
                unknown += 1
    return {"used_mib": used, "free_mib": free, "total_mib": total,
            "owned_mib": owned, "nonowned_known_mib": external,
            "nonowned_compute_count": count, "nonowned_memory_unknown_count": unknown,
            "compute_pids": sorted(compute_pids), "owned_pids": owned_pids}


def released_sample(group, observed_owned):
    """Require group emptiness and disappearance of observed owned GPU contexts.

    A reused numeric PID is not the original process. An unreadable identity
    cannot establish reuse; wait for the stale driver entry to disappear.
    Unrelated allocations and global free-memory drift do not veto release.
    This is sampled process-level evidence, not exact allocator accounting.
    """
    deadline = time.monotonic() + 30
    while True:
        require(not members(group), "selected_unit_members_remaining")
        after = sample(group)
        remaining = []
        for pid in after["compute_pids"]:
            if pid not in observed_owned:
                continue
            old_start = observed_owned[pid]
            new_start = _start(pid)
            if old_start is None or new_start is None or old_start == new_start:
                remaining.append(pid)
        if not after["owned_pids"] and not remaining:
            return after
        require(time.monotonic() < deadline, "selected_owned_gpu_context_remaining")
        time.sleep(.5)


class SampledGPU:
    """Samples device and owned allocation, not an allocator peak guarantee."""

    def __init__(self, min_free):
        self.before = sample()
        require(self.before["free_mib"] >= min_free, "selected_gpu_capacity")
        self.minimum_free = min_free
        self.rows = [self.before]
        self.error = None
        self.stop = threading.Event()
        self.thread = None

    def start(self, unit):
        def run():
            while not self.stop.is_set():
                try:
                    self.rows.append(sample(unit.group))
                except Exception as exc:
                    self.error = type(exc).__name__
                    return
                self.stop.wait(1.0)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def check(self):
        require(self.error is None, "selected_gpu_sample_failure")

    def finish_sampling(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=30)
        require(self.thread is None or not self.thread.is_alive(), "selected_gpu_sampler_not_stopped")

    def capture_release_boundary(self, group):
        self.rows.append(sample(group))

    def finish(self, group):
        self.finish_sampling()
        observed_owned = {}
        for row in self.rows:
            for pid, start in row["owned_pids"].items():
                if pid not in observed_owned or start is not None:
                    observed_owned[pid] = start
        after = released_sample(group, observed_owned)
        self.check()
        return {"gpu_restored": True,
                "gpu_release_basis": "owned_unit_released_and_observed_gpu_contexts_absent",
                "minimum_free_mib": self.minimum_free,
                "before_free_mib": self.before["free_mib"],
                "after_free_mib": after["free_mib"],
                "device_free_delta_mib": after["free_mib"] - self.before["free_mib"],
                "before_nonowned_known_mib": self.before["nonowned_known_mib"],
                "after_nonowned_known_mib": after["nonowned_known_mib"],
                "before_nonowned_compute_count": self.before["nonowned_compute_count"],
                "after_nonowned_compute_count": after["nonowned_compute_count"],
                "max_nonowned_memory_unknown_count": max(
                    row["nonowned_memory_unknown_count"] for row in [*self.rows, after]),
                "sampled_owned_peak_mib": max(row["owned_mib"] for row in self.rows),
                "sampled_device_peak_mib": max(row["used_mib"] for row in self.rows),
                "sample_count": len(self.rows), "sample_errors": 0}
