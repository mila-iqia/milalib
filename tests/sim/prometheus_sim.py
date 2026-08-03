#!/usr/bin/env python3
"""Fake Prometheus HTTP server for testing code that queries job metrics.

Serves GET/POST /api/v1/query (the only endpoint SARC's PrometheusConnect
client and the fetch_job_gpu_util.sh curl command use) and answers with
synthetic, schema-correct data for slurm-job-exporter-style metrics —
see results.json for a real capture this was modeled on, and
prometheus_queries.md for the two query shapes it needs to understand:

  - a range-vector literal evaluated as an instant query, batched across
    jobs/metrics, e.g. (slurm_job_core_usage{slurmjobid=~"^1|2$"}[3h]);
    answered as resultType "matrix" (one "values" list per series).
  - a plain instant-vector selector, e.g.
    slurm_job_utilization_gpu_memory{cluster="mila"}; answered as
    resultType "vector" (one "value" pair per series).

Every (job id, metric, series) combination maps to a smooth deterministic
curve keyed off the absolute unix timestamp, so re-querying the same job
returns consistent-looking data across requests and process restarts (real
Prometheus's historical samples are immutable too) -- see seeded_rng() and
_hash_unit_float() below. --seed changes the whole fake universe at once.

Job IDs are not pre-registered: any slurmjobid appearing in a query (e.g.
$SLURM_JOB_ID) gets its own deterministically-generated fake GPU/CPU/node
profile on first sight. Only /api/v1/query is implemented; query_range and
the rest of the HTTP API are out of scope since nothing in this project
uses them.

Per-GPU series (slurm_job_utilization_gpu and friends) are indexed 0..N-1
per job, N normally being a random pick per job (1, 2, or 4). If
$SLURM_GPU_MAPPING is set (see fake_gpu_identity.py, shared with
dcgmi_dmon_sim.py/nvidia_smi_sim.py), every job is capped to N = len(that
mapping) instead -- modeling that under a Slurm cgroup a job only ever sees
the GPUs it was actually allocated. The "gpu" label stays 0..N-1 (matching
nvidia-smi's cgroup-local numbering), not the underlying dcgmi IDs in the
mapping.

Usage:
    python3 prometheus_sim.py --port 9090
    curl -sG http://localhost:9090/api/v1/query \\
        --data-urlencode 'query=slurm_job_utilization_gpu{slurmjobid="12345"}[1h]'
"""

import argparse
import hashlib
import math
import random
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from json import dumps as json_dumps
from urllib.parse import parse_qs, urlparse

from . import fake_gpu_identity

# ---------------------------------------------------------------------------
# Metric catalogue (mirrors sarc/scraping/series.py's slurm_job_metric_names)
# ---------------------------------------------------------------------------

METRICS = {
    "slurm_job_core_usage": "cpu_counter",
    "slurm_job_core_usage_total": "cpu_counter_total",
    "slurm_job_fp16_gpu": "gpu_percent",
    "slurm_job_fp32_gpu": "gpu_percent",
    "slurm_job_fp64_gpu": "gpu_percent",
    "slurm_job_memory_active_file": "mem_gauge_bytes",
    "slurm_job_memory_cache": "mem_gauge_bytes",
    "slurm_job_memory_inactive_file": "mem_gauge_bytes",
    "slurm_job_memory_limit": "mem_gauge_bytes_constant",
    "slurm_job_memory_mapped_file": "mem_gauge_bytes",
    "slurm_job_memory_max": "mem_gauge_bytes",
    "slurm_job_memory_rss": "mem_gauge_bytes",
    "slurm_job_memory_rss_huge": "mem_gauge_bytes",
    "slurm_job_memory_unevictable": "mem_gauge_bytes",
    "slurm_job_memory_usage": "mem_gauge_bytes",
    "slurm_job_memory_usage_gpu": "gpu_gauge_bytes",
    "slurm_job_nvlink_gpu": "gpu_throughput",
    "slurm_job_nvlink_gpu_total": "gpu_throughput",
    "slurm_job_pcie_gpu": "gpu_throughput",
    "slurm_job_pcie_gpu_total": "gpu_throughput",
    "slurm_job_power_gpu": "gpu_power",
    "slurm_job_process_count": "node_count",
    "slurm_job_sm_occupancy_gpu": "gpu_percent",
    "slurm_job_states": "state_enum",
    "slurm_job_tensor_gpu": "gpu_percent",
    "slurm_job_threads_count": "node_count",
    "slurm_job_utilization_gpu": "gpu_percent",
    "slurm_job_utilization_gpu_memory": "gpu_percent",
}

GPU_MEM_BYTES = {
    "Quadro RTX 8000": 48 * 2**30,
    "NVIDIA V100-SXM2-32GB": 32 * 2**30,
    "NVIDIA A100-SXM4-40GB": 40 * 2**30,
    "NVIDIA A100-SXM4-80GB": 80 * 2**30,
    "NVIDIA RTX A6000": 48 * 2**30,
    "NVIDIA H100-80GB-HBM3": 80 * 2**30,
}
ACCOUNTS = ["mila", "rrg-bengioy-ad", "def-bengioy_gpu"]
USERS = ["alice", "bob", "carol", "dave", "erin"]

DEFAULT_DEMO_JOB_IDS = ["100001", "100002"]
STEP_SECONDS = 30.0
MAX_POINTS = 20000


# ---------------------------------------------------------------------------
# Deterministic fake data
# ---------------------------------------------------------------------------


def seeded_rng(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _hash_unit_float(*parts):
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def format_value(v, integer=False):
    if integer:
        return str(int(round(v)))
    v = round(v, 4)
    if v == int(v):
        return str(int(v))
    return f"{v:.4f}".rstrip("0").rstrip(".")


class JobProfile:
    """Deterministic fake node/GPU/account profile for one job id."""

    def __init__(self, seed, job_id):
        rng = seeded_rng(seed, "profile", job_id)
        self.account = rng.choice(ACCOUNTS)
        self.user = rng.choice(USERS)
        self.instance = f"cn-c{rng.randint(1, 60):03d}"
        self.gpu_type = rng.choice(list(GPU_MEM_BYTES))
        self.gpu_mem_bytes = GPU_MEM_BYTES[self.gpu_type]
        self.num_gpus = rng.choice([1, 1, 1, 2, 2, 4])
        # Under a Slurm cgroup, a job only ever sees the GPUs it was
        # allocated -- same subtlety fake_gpu_identity's $SLURM_GPU_MAPPING
        # models for nvidia-smi. Every job here is capped to that many GPUs
        # (indexed 0.. like nvidia-smi's local numbering, not the underlying
        # dcgmi IDs in the mapping) rather than its own random pick above.
        mapping = fake_gpu_identity.gpu_mapping()
        if mapping is not None:
            self.num_gpus = len(mapping)
        self.num_cores = rng.choice([4, 8, 8, 16, 32])
        self.mem_limit_bytes = rng.choice([16, 32, 64, 128, 256]) * 2**30

    def common_labels(self, job_id):
        return {
            "job": "slurm_jobs",
            "slurmjobid": job_id,
            "account": self.account,
            "user": self.user,
            "instance": self.instance,
        }


def _gauge_params(seed, job_id, metric, idx, lo, hi):
    rng = seeded_rng(seed, "gauge", job_id, metric, idx)
    span = hi - lo
    return {
        "lo": lo,
        "hi": hi,
        "base": rng.uniform(lo + 0.1 * span, hi - 0.1 * span),
        "amp1": rng.uniform(0, 0.3 * span),
        "freq1": 2 * math.pi / rng.uniform(120, 1800),
        "phase1": rng.uniform(0, 2 * math.pi),
        "amp2": rng.uniform(0, 0.15 * span),
        "freq2": 2 * math.pi / rng.uniform(1800, 7200),
        "phase2": rng.uniform(0, 2 * math.pi),
        "jitter": 0.05 * span,
    }


def _eval_gauge(params, seed, job_id, metric, idx, t):
    v = (
        params["base"]
        + params["amp1"] * math.sin(params["freq1"] * t + params["phase1"])
        + params["amp2"] * math.sin(params["freq2"] * t + params["phase2"])
    )
    bucket = math.floor(t / STEP_SECONDS)
    j = (
        (_hash_unit_float(seed, "jitter", job_id, metric, idx, bucket) - 0.5)
        * 2
        * params["jitter"]
    )
    return _clamp(v + j, params["lo"], params["hi"])


def _counter_params(seed, job_id, metric, idx, scale=1.0):
    rng = seeded_rng(seed, "counter", job_id, metric, idx)
    base = rng.uniform(0.05, 0.6) * scale
    return {
        "base": base,
        "amp1": rng.uniform(0, 0.5 * base),
        "freq1": 2 * math.pi / rng.uniform(120, 1800),
        "phase1": rng.uniform(0, 2 * math.pi),
        "amp2": rng.uniform(0, 0.25 * base),
        "freq2": 2 * math.pi / rng.uniform(1800, 7200),
        "phase2": rng.uniform(0, 2 * math.pi),
        "c0": rng.uniform(0, 1e13),
    }


def _eval_counter(params, t):
    # Antiderivative of base + amp1*sin(freq1*t+phase1) + amp2*sin(freq2*t+phase2),
    # a rate curve kept strictly positive by construction (amp1+amp2 < base) so this
    # closed form is monotonic in t without needing to sum over any query's history.
    integral = (
        params["base"] * t
        - (params["amp1"] / params["freq1"]) * math.cos(params["freq1"] * t + params["phase1"])
        - (params["amp2"] / params["freq2"]) * math.cos(params["freq2"] * t + params["phase2"])
    )
    return params["c0"] + integral * 1e9  # nanoseconds, like /proc/stat core counters


def build_timestamps(seed, job_id, end_ts, range_seconds, step):
    frac = _hash_unit_float(seed, "frac", job_id)
    end_bucket = math.floor(end_ts / step) * step + frac
    start_bucket = end_bucket - range_seconds
    n = int(range_seconds / step) + 1
    return [round(start_bucket + i * step, 3) for i in range(n)]


def build_series_for_metric(seed, job_id, metric_name, kind, profile, timestamps, extra_labels):
    common = {**profile.common_labels(job_id), **extra_labels, "__name__": metric_name}
    series = []

    def gauge_series(lo, hi, idx, extra=None, integer=False):
        params = _gauge_params(seed, job_id, metric_name, idx, lo, hi)
        values = [
            [t, format_value(_eval_gauge(params, seed, job_id, metric_name, idx, t), integer)]
            for t in timestamps
        ]
        labels = {**common, **(extra or {})}
        series.append((labels, values))

    if kind == "gpu_percent":
        for gpu in range(profile.num_gpus):
            gauge_series(0.0, 100.0, gpu, {"gpu": str(gpu), "gpu_type": profile.gpu_type})
    elif kind == "gpu_power":
        for gpu in range(profile.num_gpus):
            gauge_series(20.0, 350.0, gpu, {"gpu": str(gpu), "gpu_type": profile.gpu_type})
    elif kind == "gpu_gauge_bytes":
        for gpu in range(profile.num_gpus):
            gauge_series(
                0.0,
                float(profile.gpu_mem_bytes),
                gpu,
                {"gpu": str(gpu), "gpu_type": profile.gpu_type},
                integer=True,
            )
    elif kind == "gpu_throughput":
        for gpu in range(profile.num_gpus):
            gauge_series(
                0.0, 2.5e10, gpu, {"gpu": str(gpu), "gpu_type": profile.gpu_type}, integer=True
            )
    elif kind == "cpu_counter":
        for core in range(profile.num_cores):
            params = _counter_params(seed, job_id, metric_name, core)
            values = [
                [t, format_value(_eval_counter(params, t), integer=True)] for t in timestamps
            ]
            series.append(({**common, "core": str(core)}, values))
    elif kind == "cpu_counter_total":
        params = _counter_params(seed, job_id, metric_name, "total", scale=profile.num_cores)
        values = [[t, format_value(_eval_counter(params, t), integer=True)] for t in timestamps]
        series.append((dict(common), values))
    elif kind == "mem_gauge_bytes":
        gauge_series(0.0, float(profile.mem_limit_bytes), "mem", integer=True)
    elif kind == "mem_gauge_bytes_constant":
        values = [[t, format_value(profile.mem_limit_bytes, integer=True)] for t in timestamps]
        series.append((dict(common), values))
    elif kind == "node_count":
        hi = 32.0 if "process" in metric_name else 256.0
        gauge_series(1.0, hi, "count", integer=True)
    elif kind == "state_enum":
        values = [[t, "1"] for t in timestamps]
        series.append(({**common, "state": "RUNNING"}, values))

    return series


# ---------------------------------------------------------------------------
# PromQL-ish expression parsing (just enough for the two query shapes SARC
# and fetch_job_gpu_util.sh actually generate: an optional metric name, a
# `{label matchers}` set, an optional `[range]`, an optional `offset X`, all
# optionally wrapped in one layer of parens.)
# ---------------------------------------------------------------------------

EXPR_RE = re.compile(
    r"^\s*\(?\s*"
    r"(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)?\s*"
    r"(?:\{(?P<labels>[^}]*)\})?\s*"
    r"(?:\[(?P<range>[^\]]+)\])?\s*"
    r"(?:offset\s+(?P<offset>\d+(?:\.\d+)?[a-zA-Z]+))?\s*"
    r"\)?\s*$"
)
LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*(=~|!~|!=|=)\s*"((?:[^"\\]|\\.)*)"')
UNIT_SECONDS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "y": 365 * 86400}


def duration_to_seconds(spec):
    total = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)([a-zA-Z]+)", spec):
        total += float(num) * UNIT_SECONDS[unit]
    return total


def split_alternation(pattern):
    """`^a|b$` or `^(a|b)$` -> ["a", "b"] if it's a plain literal alternation, else None."""
    v = pattern
    if v.startswith("^"):
        v = v[1:]
    if v.endswith("$"):
        v = v[:-1]
    if v.startswith("(") and v.endswith(")"):
        v = v[1:-1]
    parts = v.split("|")
    if all(re.fullmatch(r"[A-Za-z0-9_.:-]+", p) for p in parts):
        return parts
    return None


def parse_expr(expr):
    m = EXPR_RE.match(expr.strip())
    if not m:
        return None
    labels = LABEL_RE.findall(m.group("labels")) if m.group("labels") else []
    range_seconds = duration_to_seconds(m.group("range")) if m.group("range") else None
    offset_seconds = duration_to_seconds(m.group("offset")) if m.group("offset") else 0.0
    return {
        "name": m.group("name"),
        "labels": labels,
        "range_seconds": range_seconds,
        "offset_seconds": offset_seconds,
    }


def resolve_metric_names(op, value):
    if op == "=":
        return [value] if value in METRICS else []
    if op == "=~":
        alts = split_alternation(value)
        if alts is not None:
            return [a for a in alts if a in METRICS]
        try:
            pattern = re.compile(value)
        except re.error:
            return []
        return [name for name in METRICS if pattern.fullmatch(name)]
    # !=, !~: not used by any query in this project; best-effort "match anything".
    return list(METRICS)


def resolve_job_ids(matcher):
    if matcher is None:
        return list(DEFAULT_DEMO_JOB_IDS)
    op, value = matcher
    if op == "=":
        return [value]
    if op == "=~":
        alts = split_alternation(value)
        return alts if alts is not None else [value.strip("^$")]
    return list(DEFAULT_DEMO_JOB_IDS)


def resolve_label_value(op, value):
    if op == "=~":
        alts = split_alternation(value)
        return alts[0] if alts else value.strip("^$")
    return value


def parse_time_param(raw):
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    from datetime import datetime

    return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()


# ---------------------------------------------------------------------------
# Query execution
# ---------------------------------------------------------------------------


def success(result_type, result):
    return 200, {"status": "success", "data": {"resultType": result_type, "result": result}}


def error(status_code, error_type, message):
    return status_code, {"status": "error", "errorType": error_type, "error": message}


def run_query(seed, expr, eval_time):
    parsed = parse_expr(expr)
    if parsed is None:
        return error(400, "bad_data", f"could not parse expression: {expr!r}")

    name_matcher = ("=", parsed["name"]) if parsed["name"] else None
    slurmjobid_matcher = None
    other_labels = []
    for key, op, value in parsed["labels"]:
        if key == "__name__":
            name_matcher = (op, value)
        elif key == "slurmjobid":
            slurmjobid_matcher = (op, value)
        else:
            other_labels.append((key, op, value))

    if name_matcher is None:
        return error(400, "bad_data", "query has no metric name / __name__ matcher")

    metric_names = resolve_metric_names(*name_matcher)
    is_range = parsed["range_seconds"] is not None
    result_type = "matrix" if is_range else "vector"
    if not metric_names:
        return success(result_type, [])

    if is_range and int(parsed["range_seconds"] / STEP_SECONDS) + 1 > MAX_POINTS:
        return error(422, "execution", "query processing would load too many samples into memory")

    job_ids = resolve_job_ids(slurmjobid_matcher)
    extra_labels = {k: resolve_label_value(op, v) for k, op, v in other_labels}
    eval_ts = (eval_time if eval_time is not None else time.time()) - parsed["offset_seconds"]

    result = []
    for job_id in job_ids:
        profile = JobProfile(seed, job_id)
        timestamps = (
            build_timestamps(seed, job_id, eval_ts, parsed["range_seconds"], STEP_SECONDS)
            if is_range
            else [round(eval_ts, 3)]
        )
        for metric_name in metric_names:
            kind = METRICS[metric_name]
            for labels, values in build_series_for_metric(
                seed, job_id, metric_name, kind, profile, timestamps, extra_labels
            ):
                if is_range:
                    result.append({"metric": labels, "values": values})
                else:
                    result.append({"metric": labels, "value": values[0]})

    return success(result_type, result)


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "FakePrometheus/1.0"

    def do_GET(self):
        self._handle(self.path)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length).decode() if length else ""
        self._handle(self.path, extra_params=parse_qs(body))

    def _handle(self, path, extra_params=None):
        parsed = urlparse(path)
        if parsed.path != "/api/v1/query":
            self._respond(
                *error(
                    404,
                    "not_found",
                    f"unsupported endpoint {parsed.path!r}; only /api/v1/query is implemented",
                )
            )
            return

        params = parse_qs(parsed.query)
        if extra_params:
            params.update(extra_params)

        query = params.get("query", [""])[0]
        if not query:
            self._respond(*error(400, "bad_data", "missing 'query' parameter"))
            return

        try:
            eval_time = parse_time_param(params.get("time", [None])[0])
        except ValueError:
            self._respond(*error(400, "bad_data", "invalid 'time' parameter"))
            return

        try:
            status, payload = run_query(self.server.seed, query, eval_time)
        except Exception as exc:  # keep the fake server alive on unexpected input
            status, payload = error(500, "internal", f"{type(exc).__name__}: {exc}")
        self._respond(status, payload)

    def _respond(self, status, payload):
        body = json_dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[fake-prometheus] {fmt % args}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument(
        "--seed", default=0, help="Changes the whole fake data universe; same seed -> same data"
    )
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.seed = args.seed

    print(f"Fake Prometheus listening on http://{args.host}:{args.port}/api/v1/query")
    print(f"Known metrics: {', '.join(sorted(METRICS))}")
    print(
        f"No slurmjobid filter in a query falls back to demo job ids: {', '.join(DEFAULT_DEMO_JOB_IDS)}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
