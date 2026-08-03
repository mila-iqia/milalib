#!/usr/bin/env python3
"""Fake slurm-job-exporter HTTP server: simulates http://localhost:9200/metrics.

slurm-job-exporter (https://github.com/guilbaults/slurm-job-exporter) runs on
each compute node and exposes, for every job currently running on that node,
job-scoped memory/CPU/GPU metrics labeled by ``slurmjobid`` -- unlike
dcgm-exporter (which reports every physical GPU) or the central Prometheus
server queried by prometheus_sim.py (which needs a PromQL query), this exporter
takes no query at all: /metrics always dumps every job it currently knows
about, and callers filter client-side by their own $SLURM_JOB_ID. See
slurm_job_metrics (repo root) for a real capture this is modeled on.

Per-GPU series reuse the same activity-driven approach as exporter_sim.py: one
smooth 0-1 "act" curve per job drives every correlated GPU percent metric
(utilization, sm_occupancy, tensor/fp64/fp32/fp16 ratios), each with its own
per-job ratio and jitter so they aren't perfectly proportional. The one true
counter here (slurm_job_core_usage_total) is a closed-form monotonic function
of wall-clock time -- like prometheus_sim.py's cpu counters -- so no
server-side mutable state is needed.

GPU count follows $MILASIM_GPU_MAPPING (shared with prometheus_sim.py /
dcgmi_dmon_sim.py / nvidia_smi_sim.py -- see fake_gpu_identity's docstring)
capping every simulated job's GPU count to that mapping's length. There's no
analogous *_smi tool for CPU core allocation, so $MILASIM_CPU_MAPPING (same
range syntax real_cpu_mapping parses, e.g. "32-35" or "2,3,5-9") plays the same
role for the cpuset cores -- every simulated job's core list, capped/replaced
the same way, so it can be lined up with whatever Runner.filemap is told the
cgroup cpuset file contains in a given test.

Usage:
    python3 slurm_exporter_sim.py --port 9200
    curl -s http://localhost:9200/metrics
"""

import argparse
import hashlib
import math
import os
import random
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import fake_gpu_identity

ACCOUNTS = ["mila", "rrg-bengioy-ad", "def-bengioy_gpu"]
USERS = ["alice", "bob", "carol", "dave", "erin"]
GPU_TYPES = ["Quadro RTX 8000", "NVIDIA V100-SXM2-32GB", "NVIDIA A100-SXM4-40GB"]
GPU_MEM_BYTES = {
    "Quadro RTX 8000": 48 * 2**30,
    "NVIDIA V100-SXM2-32GB": 32 * 2**30,
    "NVIDIA A100-SXM4-40GB": 40 * 2**30,
}
GPU_TDP_W = {
    "Quadro RTX 8000": 260.0,
    "NVIDIA V100-SXM2-32GB": 300.0,
    "NVIDIA A100-SXM4-40GB": 400.0,
}

DEFAULT_DEMO_JOB_IDS = ["100001", "100002"]


# ---------------------------------------------------------------------------
# Deterministic fake data (same recipe as prometheus_sim.py / exporter_sim.py)
# ---------------------------------------------------------------------------


def seeded_rng(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _hash_unit_float(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def format_value(v):
    return repr(float(v))


def _wave_params(seed, job_id, key, lo, hi):
    rng = seeded_rng(seed, "wave", job_id, key)
    span = hi - lo
    return {
        "lo": lo,
        "hi": hi,
        "base": rng.uniform(lo + 0.2 * span, hi - 0.2 * span),
        "amp1": rng.uniform(0, 0.3 * span),
        "freq1": 2 * math.pi / rng.uniform(180, 2400),
        "phase1": rng.uniform(0, 2 * math.pi),
    }


def _wave_value(params, seed, job_id, key, t):
    v = params["base"] + params["amp1"] * math.sin(params["freq1"] * t + params["phase1"])
    j = (
        (_hash_unit_float(seed, "jitter", job_id, key, math.floor(t / 5)) - 0.5)
        * 0.05
        * (params["hi"] - params["lo"])
    )
    return _clamp(v + j, params["lo"], params["hi"])


def cpu_mapping():
    """Parse $MILASIM_CPU_MAPPING into a list of physical core ids, or None if
    unset -- same range syntax (e.g. "32-35", "2,3,5-9") real_cpu_mapping
    parses from the cgroup cpuset file."""
    raw = os.environ.get("MILASIM_CPU_MAPPING")
    if not raw:
        return None
    cores = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            cores.extend(range(int(lo), int(hi) + 1))
        else:
            cores.append(int(token))
    return sorted(set(cores))


class JobProfile:
    def __init__(self, seed, job_id):
        self.seed = seed
        self.job_id = job_id
        rng = seeded_rng(seed, "profile", job_id)
        self.account = rng.choice(ACCOUNTS)
        self.user = rng.choice(USERS)
        self.gpu_type = rng.choice(GPU_TYPES)
        self.gpu_mem_bytes = GPU_MEM_BYTES[self.gpu_type]
        self.tdp_w = GPU_TDP_W[self.gpu_type]

        self.num_gpus = rng.choice([1, 1, 1, 2])
        gpu_ids = fake_gpu_identity.gpu_mapping()
        if gpu_ids is not None:
            self.num_gpus = len(gpu_ids)

        start = rng.randint(0, 32)
        self.cores = list(range(start, start + rng.choice([2, 4, 8])))
        cores_override = cpu_mapping()
        if cores_override is not None:
            self.cores = cores_override

        self.mem_limit_bytes = rng.choice([16, 32, 64, 128]) * 2**30
        self.process_count = rng.randint(1, 30)
        self.threads_running = rng.randint(0, 2)
        self.threads_sleeping = rng.randint(5, 200)

        self.act_params = _wave_params(seed, job_id, "act", 0.05, 0.95)
        self.util_mem_ratio = rng.uniform(0.2, 0.9)
        self.sm_occupancy_ratio = rng.uniform(0.3, 0.9)
        self.tensor_ratio = rng.uniform(0.0, 0.3)
        self.fp64_ratio = rng.uniform(0.0, 0.02)
        self.fp32_ratio = rng.uniform(0.0, 0.2)
        self.fp16_ratio = rng.uniform(0.0, 0.15)
        self.pcie_tx_scale = 10 ** rng.uniform(6, 8)
        self.pcie_rx_scale = self.pcie_tx_scale * rng.uniform(1.0, 6.0)
        self.core_rate_ns_per_s = rng.uniform(0.05, 0.9) * 1e9

    def act(self, t):
        return _wave_value(self.act_params, self.seed, self.job_id, "act", t)

    def common_labels(self, job_id):
        return {"account": self.account, "slurmjobid": job_id, "user": self.user}


def _mem_gauge(seed, job_id, key, t, lo, hi):
    params = _wave_params(seed, job_id, key, lo, hi)
    return _wave_value(params, seed, job_id, key, t)


# ---------------------------------------------------------------------------
# Metric families
# ---------------------------------------------------------------------------

# (metric name, help text, gauge|counter)
SIMPLE_MEMORY_METRICS = [
    ("slurm_job_memory_usage", "Memory used by a job"),
    ("slurm_job_memory_limit", "Memory limit of a job"),
    ("slurm_job_memory_cache", "bytes of page cache memory"),
    ("slurm_job_memory_rss", "bytes of anonymous and swap cache memory"),
    ("slurm_job_memory_rss_huge", "bytes of anonymous transparent hugepages"),
    ("slurm_job_memory_mapped_file", "bytes of mapped file"),
    ("slurm_job_memory_active_file", "bytes of file-backed memory on active LRU list"),
    ("slurm_job_memory_inactive_file", "bytes of file-backed memory on inactive LRU list"),
]

# GPU percent metrics driven by JobProfile.act(); (name, help, profile ratio attr or None)
GPU_PERCENT_METRICS = [
    ("slurm_job_utilization_gpu", "Percent of time a kernel was executing on the GPU", None),
    (
        "slurm_job_utilization_gpu_memory",
        "Percent of time GPU memory was being accessed",
        "util_mem_ratio",
    ),
    (
        "slurm_job_sm_occupancy_gpu",
        "Ratio of number of warps resident on an SM",
        "sm_occupancy_ratio",
    ),
    ("slurm_job_tensor_gpu", "Ratio of cycles the tensor pipe is active", "tensor_ratio"),
    ("slurm_job_fp64_gpu", "Ratio of cycles the fp64 pipe is active", "fp64_ratio"),
    ("slurm_job_fp32_gpu", "Ratio of cycles the fp32 pipe is active", "fp32_ratio"),
    ("slurm_job_fp16_gpu", "Ratio of cycles the fp16 pipe is active", "fp16_ratio"),
]


def render_metrics(seed, job_ids, t):
    lines = []

    def emit(name, help_text, kind, rows):
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, value in rows:
            label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
            lines.append(f"{name}{{{label_str}}} {format_value(value)}")

    profiles = {job_id: JobProfile(seed, job_id) for job_id in job_ids}

    for name, help_text in SIMPLE_MEMORY_METRICS:
        rows = []
        for job_id, profile in profiles.items():
            value = _mem_gauge(seed, job_id, name, t, 0.0, float(profile.mem_limit_bytes))
            rows.append((profile.common_labels(job_id), value))
        emit(name, help_text, "gauge", rows)

    # Real slurm-job-exporter sometimes has no current sample for this one
    lines.append("# HELP slurm_job_memory_max Maximum memory used by a job")
    lines.append("# TYPE slurm_job_memory_max gauge")
    lines.append("# HELP slurm_job_memory_unevictable bytes of memory that cannot be reclaimed")
    lines.append("# TYPE slurm_job_memory_unevictable gauge")
    for job_id, profile in profiles.items():
        labels = profile.common_labels(job_id)
        label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
        lines.append(f"slurm_job_memory_unevictable{{{label_str}}} 0.0")

    rows = []
    for job_id, profile in profiles.items():
        for core in profile.cores:
            labels = {**profile.common_labels(job_id), "core": str(core)}
            value = profile.core_rate_ns_per_s * t
            rows.append((labels, value))
    emit(
        "slurm_job_core_usage_total",
        "Cpu usage of cores allocated to a job",
        "counter",
        rows,
    )

    emit(
        "slurm_job_process_count",
        "Number of processes in a job",
        "gauge",
        [
            (profile.common_labels(job_id), profile.process_count)
            for job_id, profile in profiles.items()
        ],
    )

    rows = []
    for job_id, profile in profiles.items():
        rows.append(
            ({**profile.common_labels(job_id), "state": "running"}, profile.threads_running)
        )
        rows.append(
            ({**profile.common_labels(job_id), "state": "sleeping"}, profile.threads_sleeping)
        )
    emit("slurm_job_threads_count", "Number of threads in a job", "gauge", rows)

    def gpu_labels(profile, job_id, gpu):
        return {**profile.common_labels(job_id), "gpu": str(gpu), "gpu_type": profile.gpu_type}

    emit(
        "slurm_job_memory_total_gpu",
        "Memory available on a GPU",
        "gauge",
        [
            (gpu_labels(profile, job_id, gpu), float(profile.gpu_mem_bytes))
            for job_id, profile in profiles.items()
            for gpu in range(profile.num_gpus)
        ],
    )

    rows = []
    for job_id, profile in profiles.items():
        for gpu in range(profile.num_gpus):
            act = profile.act(t)
            rows.append((gpu_labels(profile, job_id, gpu), act * profile.gpu_mem_bytes))
    emit("slurm_job_memory_usage_gpu", "Memory used by a job on a GPU", "gauge", rows)

    rows = []
    for job_id, profile in profiles.items():
        for gpu in range(profile.num_gpus):
            act = profile.act(t)
            power_w = 20.0 + (profile.tdp_w - 20.0) * act
            rows.append((gpu_labels(profile, job_id, gpu), power_w * 1000.0))
    emit("slurm_job_power_gpu", "Power used by a job on a GPU in mW", "gauge", rows)

    for name, help_text, ratio_attr in GPU_PERCENT_METRICS:
        rows = []
        for job_id, profile in profiles.items():
            for gpu in range(profile.num_gpus):
                act = profile.act(t)
                ratio = getattr(profile, ratio_attr) if ratio_attr else 1.0
                rows.append((gpu_labels(profile, job_id, gpu), act * ratio * 100.0))
        emit(name, help_text, "gauge", rows)

    for name, help_text, scale_attr in [
        ("slurm_job_pcie_gpu", "PCIe tx/rx bytes per second", None),
        ("slurm_job_nvlink_gpu", "Nvlink tx/rx bytes per second", None),
    ]:
        rows = []
        for job_id, profile in profiles.items():
            for gpu in range(profile.num_gpus):
                act = profile.act(t)
                if name == "slurm_job_pcie_gpu":
                    tx = act * profile.pcie_tx_scale
                    rx = act * profile.pcie_rx_scale
                else:
                    tx = rx = 0.0
                rows.append(({**gpu_labels(profile, job_id, gpu), "direction": "TX"}, tx))
                rows.append(({**gpu_labels(profile, job_id, gpu), "direction": "RX"}, rx))
        emit(name, help_text, "gauge", rows)

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "FakeSlurmJobExporter/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/metrics":
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"only /metrics is implemented\n")
            return

        body = render_metrics(self.server.seed, self.server.job_ids, time.time()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[fake-slurm-job-exporter] {fmt % args}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9200)
    parser.add_argument(
        "--seed",
        default=None,
        help="Changes the whole fake data universe. Defaults to $MILASIM_SEED (itself 0).",
    )
    parser.add_argument(
        "--job-ids",
        default=None,
        help=(
            "Comma-separated job ids to simulate. Defaults to $MILASIM_SLURM_JOB_IDS, "
            f"itself defaulting to {','.join(DEFAULT_DEMO_JOB_IDS)}"
        ),
    )
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else os.environ.get("MILASIM_SEED", "0")
    job_ids_raw = (
        args.job_ids if args.job_ids is not None else os.environ.get("MILASIM_SLURM_JOB_IDS")
    )
    job_ids = (
        [j for j in job_ids_raw.split(",") if j] if job_ids_raw else list(DEFAULT_DEMO_JOB_IDS)
    )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.seed = seed
    server.job_ids = job_ids

    print(f"Fake slurm-job-exporter listening on http://{args.host}:{args.port}/metrics")
    print(f"Simulating jobs: {', '.join(job_ids)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
