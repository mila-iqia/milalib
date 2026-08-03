#!/usr/bin/env python3
"""Fake dcgm-exporter HTTP server: simulates http://localhost:9400/metrics.

dcgm-exporter (https://github.com/NVIDIA/dcgm-exporter) is the lower-level
per-GPU metrics source: slurm-job-exporter and Prometheus itself scrape it
to get the DCGM_FI_DEV_* / DCGM_FI_PROF_* series that eventually become the
slurm_job_* metrics simulated by prometheus_sim.py. This script reproduces
its /metrics endpoint in the Prometheus text exposition format, modeled on
the real capture in metrics-sample (8x Quadro RTX 8000).

Unlike prometheus_sim.py, this endpoint has no query language and no
history: a real GPU exporter just reports *current* instantaneous values,
so every request recomputes each metric from the wall-clock time of that
request. Every GPU has one shared, smoothly-varying "activity" curve
(see GpuProfile.act) that drives its correlated metrics (clocks, temp,
power, utilization, profiling ratios all rise and fall together, like on
real hardware) plus per-metric jitter so they aren't all perfectly
proportional. Counters (energy, PCIe replay, throttling violations) keep
running state on the server (incremented since the last request, floored
at zero) so they only ever increase, seeded with a large deterministic
"as if it had been running for a while" backfill so magnitudes look like
metrics-sample rather than starting at zero.

GPU UUIDs and PCI bus IDs come from fake_gpu_identity, the module
dcgmi_dmon_sim.py's `discovery -l` and nvidia_smi_sim.py also use. This
script reads --seed/--num-gpus rather than those tools'
FAKE_DCGMI_SEED/FAKE_DCGMI_NGPUS env vars directly, but falls back to those
env vars when the flags aren't passed -- so setting FAKE_DCGMI_SEED=1
FAKE_DCGMI_NGPUS=8 in the environment is enough to get matching UUIDs from
all three tools, or pass --seed/--num-gpus explicitly here to override. Note
this means the UUIDs are no longer the literal ones metrics-sample happened
to capture (they're now derived from the seed instead) -- everything else
about metrics-sample's shape (metric catalogue, ranges, counters) is
unaffected.

Usage:
    python3 exporter_sim.py --port 9400
    curl -s http://localhost:9400/metrics
"""

import argparse
import hashlib
import math
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import fake_gpu_identity

# ---------------------------------------------------------------------------
# GPU model tables
# ---------------------------------------------------------------------------

GPU_FB_MIB = {
    "Quadro RTX 8000": 49152,
    "NVIDIA V100-SXM2-32GB": 32768,
    "NVIDIA A100-SXM4-40GB": 40960,
    "NVIDIA A100-SXM4-80GB": 81920,
    "NVIDIA RTX A6000": 49152,
    "NVIDIA H100-80GB-HBM3": 81920,
}
GPU_TDP_W = {
    "Quadro RTX 8000": 260.0,
    "NVIDIA V100-SXM2-32GB": 300.0,
    "NVIDIA A100-SXM4-40GB": 400.0,
    "NVIDIA A100-SXM4-80GB": 400.0,
    "NVIDIA RTX A6000": 300.0,
    "NVIDIA H100-80GB-HBM3": 700.0,
}

XID_TABLE = {
    13: "Graphics Engine Exception",
    43: "GPU stopped processing",
    48: "Double Bit ECC Error",
    79: "GPU has fallen off the bus",
}


# ---------------------------------------------------------------------------
# Deterministic helpers (same recipe as prometheus_sim.py / dcgmi_dmon_sim.py)
# ---------------------------------------------------------------------------


def seeded_rng(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _hash_unit_float(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def format_int(v):
    return str(round(v))


def format_float6(v):
    return f"{v:.6f}"


def _wave_params(seed, gpu, key, lo, hi):
    rng = seeded_rng(seed, "wave", gpu, key)
    span = hi - lo
    return {
        "lo": lo,
        "hi": hi,
        "base": rng.uniform(lo + 0.2 * span, hi - 0.2 * span),
        "amp1": rng.uniform(0, 0.3 * span),
        "freq1": 2 * math.pi / rng.uniform(180, 2400),
        "phase1": rng.uniform(0, 2 * math.pi),
        "amp2": rng.uniform(0, 0.15 * span),
        "freq2": 2 * math.pi / rng.uniform(2400, 9000),
        "phase2": rng.uniform(0, 2 * math.pi),
    }


def _wave_value(params, t):
    v = (
        params["base"]
        + params["amp1"] * math.sin(params["freq1"] * t + params["phase1"])
        + params["amp2"] * math.sin(params["freq2"] * t + params["phase2"])
    )
    return _clamp(v, params["lo"], params["hi"])


def _jitter(seed, gpu, key, t, amp, bucket_seconds=5.0):
    bucket = math.floor(t / bucket_seconds)
    return (_hash_unit_float(seed, "jitter", gpu, key, bucket) - 0.5) * 2 * amp


# ---------------------------------------------------------------------------
# Per-GPU fake profile
# ---------------------------------------------------------------------------

ACTIVITY_ENVELOPES = {
    "idle": (0.0, 0.05),
    "light": (0.02, 0.3),
    "busy": (0.35, 0.9),
    "bursty": (0.0, 1.0),
}

VIOLATION_METRICS = {
    "DCGM_FI_DEV_POWER_VIOLATION": {
        "p_active": 0.9,
        "c0_range": (1e12, 3e14),
        "rate_range": (1e3, 3e5),
    },
    "DCGM_FI_DEV_THERMAL_VIOLATION": {
        "p_active": 0.5,
        "c0_range": (1e9, 6e11),
        "rate_range": (1, 2e4),
    },
    "DCGM_FI_DEV_SYNC_BOOST_VIOLATION": {
        "p_active": 0.05,
        "c0_range": (1, 1e6),
        "rate_range": (1, 100),
    },
    "DCGM_FI_DEV_BOARD_LIMIT_VIOLATION": {
        "p_active": 0.05,
        "c0_range": (1, 1e6),
        "rate_range": (1, 100),
    },
    "DCGM_FI_DEV_LOW_UTIL_VIOLATION": {
        "p_active": 0.9,
        "c0_range": (7e14, 1.4e15),
        "rate_range": (1e4, 5e5),
    },
    "DCGM_FI_DEV_RELIABILITY_VIOLATION": {
        "p_active": 0.05,
        "c0_range": (1, 1e6),
        "rate_range": (1, 50),
    },
}


class GpuProfile:
    def __init__(self, seed, index, uuid, pci_bus_id, device, model, xid_error_rate):
        self.seed = seed
        self.index = index
        self.uuid = uuid
        self.pci_bus_id = pci_bus_id
        self.device = device
        self.model = model
        self.fb_total_mib = GPU_FB_MIB.get(model, GPU_FB_MIB["Quadro RTX 8000"])
        self.tdp_w = GPU_TDP_W.get(model, GPU_TDP_W["Quadro RTX 8000"])
        self.idle_w = self.tdp_w * 0.12

        rng = seeded_rng(seed, "profile", index)
        kind = rng.choices(["idle", "light", "busy", "bursty"], weights=[3, 3, 3, 1])[0]
        lo, hi = ACTIVITY_ENVELOPES[kind]
        self.act_params = _wave_params(seed, index, "act", lo, hi)

        self.fb_reserved_mib = max(64, int(self.fb_total_mib * rng.uniform(0.008, 0.015)))
        self.fb_ctx_mib = max(128, int(self.fb_total_mib * rng.uniform(0.003, 0.02)))
        self.fb_alloc_frac = rng.uniform(0.1, 0.9)

        self.uses_tensor = rng.random() < 0.3
        self.uses_fp64 = rng.random() < 0.15
        self.uses_fp16 = rng.random() < 0.25
        self.sm_active_ratio = rng.uniform(0.1, 0.35)
        self.sm_occupancy_ratio = rng.uniform(0.02, 0.15)
        self.dram_active_ratio = rng.uniform(0.15, 0.5)
        self.tensor_ratio = rng.uniform(0.1, 0.6)
        self.fp64_ratio = rng.uniform(0.001, 0.05)
        self.fp32_ratio = rng.uniform(0.01, 0.15)
        self.fp16_ratio = rng.uniform(0.05, 0.4)
        self.pcie_tx_scale = 10 ** rng.uniform(6, 9.2)
        self.pcie_rx_scale = self.pcie_tx_scale * rng.uniform(1.0, 8.0)

        self.xid_active = rng.random() < xid_error_rate
        self.xid_code = rng.choice(list(XID_TABLE)) if self.xid_active else None

        self.violations = {}
        for name, spec in VIOLATION_METRICS.items():
            active = rng.random() < spec["p_active"]
            self.violations[name] = {
                "active": active,
                "c0": rng.uniform(*spec["c0_range"]) if active else 0.0,
                "rate": rng.uniform(*spec["rate_range"]) if active else 0.0,
                "value": None,  # filled in on first snapshot
            }
        replay_active = rng.random() < 0.15
        self.replay = {
            "active": replay_active,
            "rate": rng.uniform(1e-9, 1e-6) if replay_active else 0.0,
            "value": 0.0,
        }
        self.energy_mj = rng.uniform(1e11, 4e11)

        self.last_t = None  # set on first snapshot, used to accumulate counters

    def act(self, t):
        return _wave_value(self.act_params, t)

    def advance_counters(self, t):
        """Accumulate energy/violation/replay counters over elapsed wall-clock
        time since the last request -- O(1) per request regardless of uptime."""
        if self.last_t is None:
            dt = 0.0
        else:
            dt = max(0.0, t - self.last_t)
        self.last_t = t

        power_w = self.idle_w + (self.tdp_w - self.idle_w) * self.act(t)
        self.energy_mj += max(0.0, power_w) * dt * 1000.0

        act_now = self.act(t)
        for spec in self.violations.values():
            if not spec["active"]:
                spec["value"] = spec["c0"]
                continue
            rate = spec["rate"] * (0.3 + 0.7 * act_now)
            spec["c0"] += rate * dt
            spec["value"] = spec["c0"]

        if self.replay["active"]:
            self.replay["value"] += self.replay["rate"] * dt


# ---------------------------------------------------------------------------
# Metric catalogue, in the exact order metrics-sample uses
# ---------------------------------------------------------------------------

METRIC_DEFS = [
    ("DCGM_FI_DEV_SM_CLOCK", "SM clock frequency (in MHz).", "gauge"),
    ("DCGM_FI_DEV_MEM_CLOCK", "Memory clock frequency (in MHz).", "gauge"),
    ("DCGM_FI_DEV_MEMORY_TEMP", "Memory temperature (in C).", "gauge"),
    ("DCGM_FI_DEV_GPU_TEMP", "GPU temperature (in C).", "gauge"),
    ("DCGM_FI_DEV_POWER_USAGE", "Power draw (in W).", "gauge"),
    (
        "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",
        "Total energy consumption since boot (in mJ).",
        "counter",
    ),
    ("DCGM_FI_DEV_PCIE_REPLAY_COUNTER", "Total number of PCIe retries.", "counter"),
    ("DCGM_FI_DEV_GPU_UTIL", "GPU utilization (in %).", "gauge"),
    ("DCGM_FI_DEV_MEM_COPY_UTIL", "Memory utilization (in %).", "gauge"),
    ("DCGM_FI_DEV_ENC_UTIL", "Encoder utilization (in %).", "gauge"),
    ("DCGM_FI_DEV_DEC_UTIL", "Decoder utilization (in %).", "gauge"),
    ("DCGM_FI_DEV_XID_ERRORS", "Value of the last XID error encountered.", "gauge"),
    (
        "DCGM_FI_DEV_POWER_VIOLATION",
        "Throttling duration due to power constraints (in us).",
        "counter",
    ),
    (
        "DCGM_FI_DEV_THERMAL_VIOLATION",
        "Throttling duration due to thermal constraints (in us).",
        "counter",
    ),
    (
        "DCGM_FI_DEV_SYNC_BOOST_VIOLATION",
        "Throttling duration due to sync-boost constraints (in us).",
        "counter",
    ),
    (
        "DCGM_FI_DEV_BOARD_LIMIT_VIOLATION",
        "Throttling duration due to board limit constraints (in us).",
        "counter",
    ),
    (
        "DCGM_FI_DEV_LOW_UTIL_VIOLATION",
        "Throttling duration due to low utilization (in us).",
        "counter",
    ),
    (
        "DCGM_FI_DEV_RELIABILITY_VIOLATION",
        "Throttling duration due to reliability constraints (in us).",
        "counter",
    ),
    ("DCGM_FI_DEV_FB_FREE", "Framebuffer memory free (in MiB).", "gauge"),
    ("DCGM_FI_DEV_FB_USED", "Framebuffer memory used (in MiB).", "gauge"),
    ("DCGM_FI_DEV_FB_RESERVED", "Framebuffer memory reserved (in MiB).", "gauge"),
    ("DCGM_FI_DEV_VGPU_LICENSE_STATUS", "vGPU License status", "gauge"),
    ("DCGM_FI_PROF_GR_ENGINE_ACTIVE", "Ratio of time the graphics engine is active.", "gauge"),
    ("DCGM_FI_PROF_SM_ACTIVE", "The ratio of cycles an SM has at least 1 warp assigned.", "gauge"),
    ("DCGM_FI_PROF_SM_OCCUPANCY", "The ratio of number of warps resident on an SM.", "gauge"),
    (
        "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        "Ratio of cycles the tensor (HMMA) pipe is active.",
        "gauge",
    ),
    (
        "DCGM_FI_PROF_DRAM_ACTIVE",
        "Ratio of cycles the device memory interface is active sending or receiving data.",
        "gauge",
    ),
    ("DCGM_FI_PROF_PIPE_FP64_ACTIVE", "Ratio of cycles the fp64 pipes are active.", "gauge"),
    ("DCGM_FI_PROF_PIPE_FP32_ACTIVE", "Ratio of cycles the fp32 pipes are active.", "gauge"),
    ("DCGM_FI_PROF_PIPE_FP16_ACTIVE", "Ratio of cycles the fp16 pipes are active.", "gauge"),
    (
        "DCGM_FI_PROF_PCIE_TX_BYTES",
        (
            "The rate of data transmitted over the PCIe bus - including both protocol headers and "
            "data payloads - in bytes per second."
        ),
        "gauge",
    ),
    (
        "DCGM_FI_PROF_PCIE_RX_BYTES",
        (
            "The rate of data received over the PCIe bus - including both protocol headers and "
            "data payloads - in bytes per second."
        ),
        "gauge",
    ),
]


def compute_metric(name, profile, t):
    """Returns (formatted_value, extra_labels) or None to omit this GPU's line."""
    act = profile.act(t)
    idx = profile.index

    if name == "DCGM_FI_DEV_SM_CLOCK":
        v = 300 + (1980 - 300) * act
        return format_int(v), None
    if name == "DCGM_FI_DEV_MEM_CLOCK":
        v = 405 + (6500 - 405) * act
        return format_int(v), None
    if name == "DCGM_FI_DEV_MEMORY_TEMP":
        v = 25 + (80 - 25) * act + _jitter(profile.seed, idx, name, t, 2)
        return format_int(max(0, v)), None
    if name == "DCGM_FI_DEV_GPU_TEMP":
        v = 28 + (85 - 28) * act + _jitter(profile.seed, idx, name, t, 2)
        return format_int(_clamp(v, 20, 95)), None
    if name == "DCGM_FI_DEV_POWER_USAGE":
        v = (
            profile.idle_w
            + (profile.tdp_w - profile.idle_w) * act
            + _jitter(profile.seed, idx, name, t, profile.tdp_w * 0.03)
        )
        return format_float6(max(0.0, v)), None
    if name == "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION":
        return format_int(profile.energy_mj), None
    if name == "DCGM_FI_DEV_PCIE_REPLAY_COUNTER":
        return format_int(profile.replay["value"]), None
    if name == "DCGM_FI_DEV_GPU_UTIL":
        v = act * 100 + _jitter(profile.seed, idx, name, t, 4)
        return format_int(_clamp(v, 0, 100)), None
    if name == "DCGM_FI_DEV_MEM_COPY_UTIL":
        v = act * profile.dram_active_ratio * 100 + _jitter(profile.seed, idx, name, t, 2)
        return format_int(_clamp(v, 0, 100)), None
    if name == "DCGM_FI_DEV_ENC_UTIL":
        v = act * 10 if act > 0.8 else 0
        return format_int(_clamp(v, 0, 100)), None
    if name == "DCGM_FI_DEV_DEC_UTIL":
        v = act * 8 if act > 0.8 else 0
        return format_int(_clamp(v, 0, 100)), None
    if name == "DCGM_FI_DEV_XID_ERRORS":
        if not profile.xid_active:
            return None
        code = profile.xid_code
        return format_int(code), {"err_code": str(code), "err_msg": XID_TABLE[code]}
    if name in VIOLATION_METRICS:
        return format_int(profile.violations[name]["value"]), None
    if name == "DCGM_FI_DEV_FB_FREE":
        usable = profile.fb_total_mib - profile.fb_reserved_mib
        used = profile.fb_ctx_mib + act * (usable - profile.fb_ctx_mib) * profile.fb_alloc_frac
        return format_int(max(0.0, usable - used)), None
    if name == "DCGM_FI_DEV_FB_USED":
        usable = profile.fb_total_mib - profile.fb_reserved_mib
        used = profile.fb_ctx_mib + act * (usable - profile.fb_ctx_mib) * profile.fb_alloc_frac
        return format_int(max(0.0, used)), None
    if name == "DCGM_FI_DEV_FB_RESERVED":
        return format_int(profile.fb_reserved_mib), None
    if name == "DCGM_FI_DEV_VGPU_LICENSE_STATUS":
        return format_int(0), None
    if name == "DCGM_FI_PROF_GR_ENGINE_ACTIVE":
        v = act * 0.9 + _jitter(profile.seed, idx, name, t, 0.02)
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_SM_ACTIVE":
        v = act * profile.sm_active_ratio + _jitter(profile.seed, idx, name, t, 0.01)
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_SM_OCCUPANCY":
        v = act * profile.sm_occupancy_ratio + _jitter(profile.seed, idx, name, t, 0.005)
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE":
        v = act * profile.tensor_ratio if profile.uses_tensor else 0.0
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_DRAM_ACTIVE":
        v = act * profile.dram_active_ratio + _jitter(profile.seed, idx, name, t, 0.01)
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_PIPE_FP64_ACTIVE":
        v = act * profile.fp64_ratio if profile.uses_fp64 else 0.0
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_PIPE_FP32_ACTIVE":
        v = act * profile.fp32_ratio + _jitter(profile.seed, idx, name, t, 0.005)
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_PIPE_FP16_ACTIVE":
        v = act * profile.fp16_ratio if profile.uses_fp16 else 0.0
        return format_float6(_clamp(v, 0, 1)), None
    if name == "DCGM_FI_PROF_PCIE_TX_BYTES":
        v = (
            act
            * profile.pcie_tx_scale
            * (0.7 + 0.3 * _hash_unit_float(profile.seed, idx, name, math.floor(t / 5)))
        )
        return format_int(max(0.0, v)), None
    if name == "DCGM_FI_PROF_PCIE_RX_BYTES":
        v = (
            act
            * profile.pcie_rx_scale
            * (0.7 + 0.3 * _hash_unit_float(profile.seed, idx, name, math.floor(t / 5)))
        )
        return format_int(max(0.0, v)), None
    raise ValueError(f"no generator for {name}")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def format_labels(profile, hostname, extra=None):
    parts = [
        f'gpu="{profile.index}"',
        f'UUID="{profile.uuid}"',
        f'pci_bus_id="{profile.pci_bus_id}"',
        f'device="{profile.device}"',
        f'modelName="{profile.model}"',
        f'Hostname="{hostname}"',
    ]
    if extra:
        parts.extend(f'{k}="{v}"' for k, v in extra.items())
    return ",".join(parts)


def render_metrics(gpus, hostname, t, lock):
    lines = []
    with lock:
        for profile in gpus:
            profile.advance_counters(t)
        for name, help_text, mtype in METRIC_DEFS:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {mtype}")
            for profile in gpus:
                result = compute_metric(name, profile, t)
                if result is None:
                    continue
                value, extra = result
                lines.append(f"{name}{{{format_labels(profile, hostname, extra)}}} {value}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# GPU descriptor construction
# ---------------------------------------------------------------------------


def build_gpus(seed, num_gpus, gpu_type, hostname, xid_error_rate):
    gpus = []
    for i in range(num_gpus):
        uuid = fake_gpu_identity.gpu_uuid(i, seed)
        pci_bus_id = fake_gpu_identity.gpu_pci_bus_id(i, seed)
        device = f"nvidia{i}"
        gpus.append(GpuProfile(seed, i, uuid, pci_bus_id, device, gpu_type, xid_error_rate))
    return gpus


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "FakeDCGMExporter/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path != "/metrics":
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"only /metrics is implemented\n")
            return

        body = render_metrics(
            self.server.gpus, self.server.hostname, time.time(), self.server.lock
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[fake-dcgm-exporter] {fmt % args}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9400)
    parser.add_argument(
        "--seed",
        default=None,
        help=(
            "Changes the whole fake data universe; same seed -> same data. "
            "Defaults to $FAKE_DCGMI_SEED (itself defaulting to 0) so this "
            "can share a seed with dcgmi_dmon_sim.py/nvidia_smi_sim.py."
        ),
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Defaults to $FAKE_DCGMI_NGPUS (itself defaulting to 8)",
    )
    parser.add_argument("--gpu-type", default="Quadro RTX 8000")
    parser.add_argument("--hostname", default="127.0.0.1", help="Value of the Hostname label")
    parser.add_argument(
        "--xid-error-rate",
        type=float,
        default=0.05,
        help="Probability any given GPU has an active XID error",
    )
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else fake_gpu_identity.seed_value()
    if seed is None:
        seed = 0
    num_gpus = (
        args.num_gpus if args.num_gpus is not None else fake_gpu_identity.num_gpus(default=8)
    )

    gpus = build_gpus(seed, num_gpus, args.gpu_type, args.hostname, args.xid_error_rate)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.gpus = gpus
    server.hostname = args.hostname
    server.lock = threading.Lock()

    print(f"Fake dcgm-exporter listening on http://{args.host}:{args.port}/metrics")
    print(f"Simulating {num_gpus}x {args.gpu_type}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
