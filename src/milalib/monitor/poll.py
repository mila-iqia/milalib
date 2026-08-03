import asyncio
import re
import time
from dataclasses import dataclass

import psutil
from prometheus_client.parser import text_string_to_metric_families

from ..utils import Runner
from .identify import real_cpu_mapping, real_gpu_mapping

# Device names are node-dependent (how many GPUs/CPUs there are isn't known
# without actually polling), so devices are only validated by shape/kind, not
# by instance -- "gpu999" is accepted even on a 2-GPU node, but "gpuz" is not.
_DEVICE_KIND_RE = re.compile(r"^(system|job|cpu\d+|gpu\d+)$")

# This is where the memory use for the job can be found
_MEMUSE_PATH = "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_{job_id}/memory.current"
# This is where the hard limit for memory for the job can be found
_MEMMAX_PATH = "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_{job_id}/memory.max"

_DEFAULT_METRICS = [
    "gpu_util",
    "mem_util",
    "sm_occupancy",
    "cpu_util",
    "ram_util",
]


@dataclass(kw_only=True)
class MetricRequest:
    # The command runner / url getter
    runner: Runner = None

    # The set of metric names we want to get, or True for all of them
    metrics: set[str] | bool | None = None

    # The set of devices we want metrics for, or True for all of them. Each
    # member is interpreted as a regex, not a literal device name.
    devices: set[str] | None = None

    # A frozen timestamp to return, or 0 to use the current time
    frozen_time: int = 0

    def __post_init__(self):
        if self.runner is None:
            from ..place import directory

            self.runner = directory.here().make_runner()
        if self.metrics is None:
            self.metrics = set(_DEFAULT_METRICS)
        if self.metrics is not True:
            unknown = set(self.metrics) - known_metric_names()
            if unknown:
                raise ValueError(f"Unknown metric(s): {', '.join(sorted(unknown))}")
        if self.devices is None:
            self._devices_re = re.compile(".*")
        else:
            unknown = {d for d in self.devices if not _DEVICE_KIND_RE.match(d)}
            if unknown:
                raise ValueError(f"Unknown device(s): {', '.join(sorted(unknown))}")
            self._devices_re = re.compile("|".join(f"(?:{pattern})" for pattern in self.devices))

    def timestamp(self):
        return self.frozen_time or time.time()

    def wants(self, *, metric: str | None = None, device: str | None = None) -> bool:
        if metric is not None and not (self.metrics is True or metric in self.metrics):
            return False
        return device is None or bool(self._devices_re.fullmatch(device))


@dataclass(kw_only=True)
class MetricDescription:
    # Name of the metric, e.g. gpu_util, sm_occupancy, ...
    name: str

    # Description of what the metric means
    description: str


@dataclass(kw_only=True)
class MetricValue:
    # UNIX timestamp for the event
    timestamp: float

    # Device which we are measuring (system, cpu0, gpu3, etc.)
    device: str

    # Name of the metric, e.g. gpu_util, sm_occupancy, ...
    name: str

    # Statistic (point, mean, min, max, ...)
    statistic: str

    # Value of the metric
    value: float

    # Unit of the metric (%, GB, etc.)
    unit: str


@dataclass(kw_only=True, frozen=True)
class _GpuField:
    """One GPU metric, and how to obtain it from each of the three sources.

    dcgmi/exporter report DCGM_FI_PROF_* fields as 0-1 fractions already, but
    slurm_job_utilization_gpu/slurm_job_utilization_gpu_memory and the
    slurm_job_* profiling metrics (sm_occupancy/tensor/fp64/fp32/fp16) prometheus
    exposes are 0-100 percentages for the same quantities -- the *_scale factors
    normalize every source to this field's own `unit` (a 0-1 fraction) so the
    three pollers are true drop-in fallbacks of each other.
    """

    name: str
    description: str
    unit: str
    dcgmi_field_id: int | None = None
    dcgmi_scale: float = 1.0
    exporter_metric: str | None = None
    exporter_scale: float = 1.0
    prometheus_metric: str | None = None
    prometheus_scale: float = 1.0
    # slurm_exporter_metric is only set for fields with a single, unlabeled
    # slurm-job-exporter series -- slurm_job_pcie_gpu/slurm_job_nvlink_gpu
    # split TX/RX by a "direction" label instead, so pcie/nvlink tx/rx fields
    # are wired up via _SLURM_DIRECTIONAL_METRICS instead of this attribute.
    slurm_exporter_metric: str | None = None
    slurm_exporter_scale: float = 1.0


_GPU_FIELDS = [
    _GpuField(
        name="gpu_util",
        description="GPU compute utilization",
        unit="fraction",
        dcgmi_field_id=203,
        dcgmi_scale=0.01,
        exporter_metric="DCGM_FI_DEV_GPU_UTIL",
        exporter_scale=0.01,
        prometheus_metric="slurm_job_utilization_gpu",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_utilization_gpu",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="mem_util",
        description="GPU memory controller utilization",
        unit="fraction",
        dcgmi_field_id=204,
        dcgmi_scale=0.01,
        exporter_metric="DCGM_FI_DEV_MEM_COPY_UTIL",
        exporter_scale=0.01,
        prometheus_metric="slurm_job_utilization_gpu_memory",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_utilization_gpu_memory",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="power",
        description="GPU power draw",
        unit="W",
        dcgmi_field_id=155,
        exporter_metric="DCGM_FI_DEV_POWER_USAGE",
        prometheus_metric="slurm_job_power_gpu",
        slurm_exporter_metric="slurm_job_power_gpu",
        slurm_exporter_scale=0.001,  # mW -> W
    ),
    _GpuField(
        name="gpu_temp",
        description="GPU temperature",
        unit="C",
        dcgmi_field_id=150,
        exporter_metric="DCGM_FI_DEV_GPU_TEMP",
    ),
    _GpuField(
        name="mem_temp",
        description="GPU memory temperature",
        unit="C",
        dcgmi_field_id=140,
        exporter_metric="DCGM_FI_DEV_MEMORY_TEMP",
    ),
    _GpuField(
        name="sm_clock",
        description="SM clock frequency",
        unit="MHz",
        dcgmi_field_id=100,
        exporter_metric="DCGM_FI_DEV_SM_CLOCK",
    ),
    _GpuField(
        name="mem_clock",
        description="Memory clock frequency",
        unit="MHz",
        dcgmi_field_id=101,
        exporter_metric="DCGM_FI_DEV_MEM_CLOCK",
    ),
    _GpuField(
        name="fb_total",
        description="Total framebuffer memory",
        unit="MiB",
        dcgmi_field_id=250,
        slurm_exporter_metric="slurm_job_memory_total_gpu",
        slurm_exporter_scale=1 / 2**20,  # bytes -> MiB
    ),
    _GpuField(
        name="fb_free",
        description="Free framebuffer memory",
        unit="MiB",
        dcgmi_field_id=251,
        exporter_metric="DCGM_FI_DEV_FB_FREE",
    ),
    _GpuField(
        name="fb_used",
        description="Used framebuffer memory",
        unit="MiB",
        dcgmi_field_id=252,
        exporter_metric="DCGM_FI_DEV_FB_USED",
        prometheus_metric="slurm_job_memory_usage_gpu",
        prometheus_scale=1 / 2**20,  # bytes -> MiB
        slurm_exporter_metric="slurm_job_memory_usage_gpu",
        slurm_exporter_scale=1 / 2**20,  # bytes -> MiB
    ),
    _GpuField(
        name="gr_engine_active",
        description="Fraction of time the graphics engine was active",
        unit="fraction",
        dcgmi_field_id=1001,
        exporter_metric="DCGM_FI_PROF_GR_ENGINE_ACTIVE",
    ),
    _GpuField(
        name="sm_active",
        description="Fraction of time at least one warp was active on an SM",
        unit="fraction",
        dcgmi_field_id=1002,
        exporter_metric="DCGM_FI_PROF_SM_ACTIVE",
    ),
    _GpuField(
        name="sm_occupancy",
        description="Fraction of resident warps relative to the maximum",
        unit="fraction",
        dcgmi_field_id=1003,
        exporter_metric="DCGM_FI_PROF_SM_OCCUPANCY",
        prometheus_metric="slurm_job_sm_occupancy_gpu",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_sm_occupancy_gpu",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="tensor_active",
        description="Fraction of time the tensor pipe was active",
        unit="fraction",
        dcgmi_field_id=1004,
        exporter_metric="DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        prometheus_metric="slurm_job_tensor_gpu",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_tensor_gpu",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="dram_active",
        description="Fraction of time the device memory interface was active",
        unit="fraction",
        dcgmi_field_id=1005,
        exporter_metric="DCGM_FI_PROF_DRAM_ACTIVE",
    ),
    _GpuField(
        name="fp64_active",
        description="Fraction of time the fp64 pipe was active",
        unit="fraction",
        dcgmi_field_id=1006,
        exporter_metric="DCGM_FI_PROF_PIPE_FP64_ACTIVE",
        prometheus_metric="slurm_job_fp64_gpu",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_fp64_gpu",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="fp32_active",
        description="Fraction of time the fp32 pipe was active",
        unit="fraction",
        dcgmi_field_id=1007,
        exporter_metric="DCGM_FI_PROF_PIPE_FP32_ACTIVE",
        prometheus_metric="slurm_job_fp32_gpu",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_fp32_gpu",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="fp16_active",
        description="Fraction of time the fp16 pipe was active",
        unit="fraction",
        dcgmi_field_id=1008,
        exporter_metric="DCGM_FI_PROF_PIPE_FP16_ACTIVE",
        prometheus_metric="slurm_job_fp16_gpu",
        prometheus_scale=0.01,
        slurm_exporter_metric="slurm_job_fp16_gpu",
        slurm_exporter_scale=0.01,
    ),
    _GpuField(
        name="pcie_tx_bytes",
        description="PCIe transmit throughput",
        unit="B/s",
        dcgmi_field_id=1009,
        exporter_metric="DCGM_FI_PROF_PCIE_TX_BYTES",
    ),
    _GpuField(
        name="pcie_rx_bytes",
        description="PCIe receive throughput",
        unit="B/s",
        dcgmi_field_id=1010,
        exporter_metric="DCGM_FI_PROF_PCIE_RX_BYTES",
    ),
    _GpuField(
        name="nvlink_tx_bytes",
        description="NVLink transmit throughput",
        unit="B/s",
        dcgmi_field_id=1011,
    ),
    _GpuField(
        name="nvlink_rx_bytes",
        description="NVLink receive throughput",
        unit="B/s",
        dcgmi_field_id=1012,
    ),
]

# slurm_job_pcie_gpu/slurm_job_nvlink_gpu report one series per GPU with a
# "direction" label (TX/RX) instead of one series per field the way every
# other slurm_exporter_metric does, so they're wired up here instead of via
# _GpuField.slurm_exporter_metric.
_SLURM_DIRECTIONAL_METRICS = {
    ("slurm_job_pcie_gpu", "TX"): "pcie_tx_bytes",
    ("slurm_job_pcie_gpu", "RX"): "pcie_rx_bytes",
    ("slurm_job_nvlink_gpu", "TX"): "nvlink_tx_bytes",
    ("slurm_job_nvlink_gpu", "RX"): "nvlink_rx_bytes",
}

_DCGMI_FIELDS = [f for f in _GPU_FIELDS if f.dcgmi_field_id is not None]
_EXPORTER_METRIC_TO_FIELD = {f.exporter_metric: f for f in _GPU_FIELDS if f.exporter_metric}
_PROMETHEUS_METRIC_TO_FIELD = {f.prometheus_metric: f for f in _GPU_FIELDS if f.prometheus_metric}
_SLURM_EXPORTER_METRIC_TO_FIELD = {
    f.slurm_exporter_metric: f for f in _GPU_FIELDS if f.slurm_exporter_metric
}


@dataclass(kw_only=True, frozen=True)
class _JobField:
    """One job-scoped (not per-GPU) metric slurm-job-exporter reports, keyed
    by slurmjobid alone rather than by device."""

    name: str
    description: str
    unit: str
    slurm_exporter_metric: str
    slurm_exporter_scale: float = 1.0


_JOB_FIELDS = [
    _JobField(
        name="job_mem_usage",
        description="Total memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_usage",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_max",
        description="Maximum memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_max",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_limit",
        description="Memory limit of the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_limit",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_cache",
        description="Page cache memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_cache",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_rss",
        description="Anonymous and swap cache memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_rss",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_rss_huge",
        description="Anonymous transparent hugepage memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_rss_huge",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_mapped_file",
        description="Mapped file memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_mapped_file",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_active_file",
        description="Active file-backed memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_active_file",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_inactive_file",
        description="Inactive file-backed memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_inactive_file",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_mem_unevictable",
        description="Unevictable memory used by the job",
        unit="MiB",
        slurm_exporter_metric="slurm_job_memory_unevictable",
        slurm_exporter_scale=1 / 2**20,
    ),
    _JobField(
        name="job_process_count",
        description="Number of processes in the job",
        unit="count",
        slurm_exporter_metric="slurm_job_process_count",
    ),
]
# _JOB_FIELD_BY_METRIC = {f.slurm_exporter_metric: f for f in _JOB_FIELDS}

# # slurm_job_threads_count splits into two metrics by its "state" label instead
# # of one field per metric name, and slurm_job_core_usage_total is per-core --
# # both handled as their own cases in poll_from_slurm_exporter rather than via
# # _JOB_FIELDS.
# _EXTRA_SLURM_METRIC_DESCRIPTIONS = [
#     MetricDescription(
#         name="job_threads_running", description="Number of running threads in the job"
#     ),
#     MetricDescription(
#         name="job_threads_sleeping", description="Number of sleeping threads in the job"
#     ),
#     MetricDescription(
#         name="cpu_core_usage",
#         description="Cumulative CPU time used on one of the job's allocated cores",
#     ),
# ]

_SYSTEM_METRIC_DESCRIPTIONS = [
    MetricDescription(name="cpu_util", description="Per-core CPU utilization"),
    MetricDescription(name="ram_util", description="RAM utilization"),
]


def known_metric_names() -> set[str]:
    """All metric names any poller in this module can ever produce."""
    return (
        {f.name for f in _GPU_FIELDS}
        # | {f.name for f in _JOB_FIELDS}
        # | {d.name for d in _EXTRA_SLURM_METRIC_DESCRIPTIONS}
        | {d.name for d in _SYSTEM_METRIC_DESCRIPTIONS}
    )


async def metric_descriptions(request: MetricRequest) -> list[MetricDescription]:
    """Return the descriptions of the metrics available on this node."""
    all_descriptions = (
        [MetricDescription(name=f.name, description=f.description) for f in _GPU_FIELDS]
        # + [MetricDescription(name=f.name, description=f.description) for f in _JOB_FIELDS]
        # + _EXTRA_SLURM_METRIC_DESCRIPTIONS
        + _SYSTEM_METRIC_DESCRIPTIONS
    )
    return [d for d in all_descriptions if request.wants(metric=d.name)]


async def poll_from_dcgmi(request: MetricRequest) -> list[MetricValue] | None:
    """Poll GPU metrics using the `dcgmi` command.

    Returns None if dcgmi (or the GPU mapping it relies on) isn't usable on this
    node, so a caller falling back across sources knows to stop trying this one.
    """
    runner = request.runner
    gpu_fields = [f for f in _DCGMI_FIELDS if request.wants(metric=f.name)]
    if not gpu_fields:
        return []

    mapping = await real_gpu_mapping(runner)
    if not mapping:
        return None
    physical_to_local = {physical: local for local, physical in mapping.items()}
    field_ids = ",".join(str(f.dcgmi_field_id) for f in gpu_fields)
    gpu_ids = ",".join(str(physical) for physical in mapping.values())

    try:
        proc = await runner.exec(
            "dcgmi",
            "dmon",
            "-e",
            field_ids,
            "-i",
            gpu_ids,
            "-c",
            "1",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
    except FileNotFoundError:
        return None

    now = request.timestamp()
    values = []
    for line in stdout.decode().splitlines():
        parts = line.split()
        if len(parts) < 2 + len(gpu_fields) or parts[0] != "GPU":
            continue
        local_id = physical_to_local.get(int(parts[1]))
        if local_id is None:
            continue
        device = f"gpu{local_id}"
        if not request.wants(device=device):
            continue
        for gpu_field, token in zip(gpu_fields, parts[2 : 2 + len(gpu_fields)]):
            try:
                raw = float(token)
            except ValueError:
                continue
            values.append(
                MetricValue(
                    timestamp=now,
                    device=device,
                    name=gpu_field.name,
                    statistic="point",
                    value=raw * gpu_field.dcgmi_scale,
                    unit=gpu_field.unit,
                )
            )
    return values


async def poll_from_dcgm_exporter(request: MetricRequest) -> list[MetricValue] | None:
    """Poll GPU metrics by poking the dcgm exporter.

    Returns None if the exporter (or the GPU mapping it relies on) isn't usable
    on this node, so a caller falling back across sources knows to stop trying
    this one.
    """
    runner = request.runner
    exporter_fields = [
        f for f in _GPU_FIELDS if f.exporter_metric and request.wants(metric=f.name)
    ]
    if not exporter_fields:
        return []

    mapping = await real_gpu_mapping(runner)
    if not mapping:
        return None
    physical_to_local = {physical: local for local, physical in mapping.items()}

    response = await runner.get("dcgm_exporter", "/metrics")
    if response is None:
        return None

    now = request.timestamp()
    values = []
    for family in text_string_to_metric_families(response.text):
        gpu_field = _EXPORTER_METRIC_TO_FIELD.get(family.name)
        if gpu_field is None or not request.wants(metric=gpu_field.name):
            continue
        for sample in family.samples:
            gpu_id = sample.labels.get("gpu", "")
            if not gpu_id.isdigit():
                continue
            local_id = physical_to_local.get(int(gpu_id))
            if local_id is None:
                continue
            device = f"gpu{local_id}"
            if not request.wants(device=device):
                continue
            values.append(
                MetricValue(
                    timestamp=now,
                    device=device,
                    name=gpu_field.name,
                    statistic="point",
                    value=sample.value * gpu_field.exporter_scale,
                    unit=gpu_field.unit,
                )
            )
    return values


async def poll_from_prometheus(request: MetricRequest) -> list[MetricValue] | None:
    """Poll GPU metrics from prometheus.

    Returns None if there's no Slurm job to scope the query to, or prometheus
    isn't reachable/configured, so a caller falling back across sources knows
    to stop trying this one.
    """
    runner = request.runner
    wanted_fields = {
        prom_name: gpu_field
        for prom_name, gpu_field in _PROMETHEUS_METRIC_TO_FIELD.items()
        if request.wants(metric=gpu_field.name)
    }
    if not wanted_fields:
        return []

    job_id = runner.slurm_job_id()
    if not job_id:
        return None

    names = "|".join(wanted_fields)
    query = f'{{__name__=~"{names}",slurmjobid="{job_id}"}}'
    response = await runner.get("prometheus", "/api/v1/query", query=query)
    if response is None:
        return None

    payload = response.json()
    if payload.get("status") != "success":
        return None

    values = []
    for series in payload["data"]["result"]:
        metric = series["metric"]
        gpu_field = wanted_fields.get(metric.get("__name__"))
        gpu_id = metric.get("gpu")
        if gpu_field is None or gpu_id is None or not gpu_id.isdigit():
            continue
        device = f"gpu{gpu_id}"
        if not request.wants(device=device):
            continue
        timestamp, raw = series["value"]
        values.append(
            MetricValue(
                timestamp=float(timestamp),
                device=device,
                name=gpu_field.name,
                statistic="point",
                value=float(raw) * gpu_field.prometheus_scale,
                unit=gpu_field.unit,
            )
        )
    return values


_THREAD_STATE_TO_METRIC = {"running": "job_threads_running", "sleeping": "job_threads_sleeping"}


async def poll_from_slurm_exporter(request: MetricRequest) -> list[MetricValue] | None:
    """Poll GPU metrics from slurm-job-exporter, scoped to our Slurm job.

    One of the four interchangeable GPU-metric sources (see stream_metrics).
    For the job-level (job_mem_*, job_process_count, job_threads_*) and
    per-core CPU usage metrics this same exporter also reports, see
    poll_from_slurm_exporter_jobs -- those aren't GPU metrics, so they aren't
    part of this fallback rotation and are polled unconditionally instead.

    Returns None if there's no Slurm job to scope the query to, or the
    exporter isn't reachable/configured, so a caller falling back across
    sources knows to stop trying this one.
    """
    runner = request.runner
    job_id = runner.slurm_job_id()
    if not job_id:
        return None

    response = await runner.get("slurm_exporter", "/metrics")
    if response is None:
        return None

    now = request.timestamp()
    values = []
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.labels.get("slurmjobid") != job_id:
                continue

            gpu_field = _SLURM_EXPORTER_METRIC_TO_FIELD.get(family.name)
            if gpu_field is not None:
                if not request.wants(metric=gpu_field.name):
                    continue
                gpu_id = sample.labels.get("gpu", "")
                if not gpu_id.isdigit():
                    continue
                device = f"gpu{gpu_id}"
                if not request.wants(device=device):
                    continue
                values.append(
                    MetricValue(
                        timestamp=now,
                        device=device,
                        name=gpu_field.name,
                        statistic="point",
                        value=sample.value * gpu_field.slurm_exporter_scale,
                        unit=gpu_field.unit,
                    )
                )
                continue

            directional_name = _SLURM_DIRECTIONAL_METRICS.get(
                (family.name, sample.labels.get("direction", ""))
            )
            if directional_name is not None:
                if not request.wants(metric=directional_name):
                    continue
                gpu_id = sample.labels.get("gpu", "")
                if not gpu_id.isdigit():
                    continue
                device = f"gpu{gpu_id}"
                if not request.wants(device=device):
                    continue
                values.append(
                    MetricValue(
                        timestamp=now,
                        device=device,
                        name=directional_name,
                        statistic="point",
                        value=sample.value,
                        unit="B/s",
                    )
                )
    return values


# async def poll_from_slurm_exporter_jobs(request: MetricRequest) -> list[MetricValue] | None:
#     """Poll job-level memory, process/thread counts, and per-core CPU usage
#     from slurm-job-exporter, scoped to our Slurm job.

#     Unlike poll_from_slurm_exporter (its GPU-metric counterpart), this isn't
#     one of the interchangeable GPU sources -- these metrics have no other
#     source, so this is polled unconditionally rather than through
#     stream_metrics' fallback rotation.

#     Returns None if there's no Slurm job to scope the query to, or the
#     exporter isn't reachable/configured.
#     """
#     runner = request.runner
#     job_id = runner.slurm_job_id()
#     if not job_id:
#         return None

#     response = await runner.get("slurm_exporter", "/metrics")
#     if response is None:
#         return None

#     cpu_mapping = await real_cpu_mapping(runner)
#     physical_to_local_cpu = {physical: local for local, physical in cpu_mapping.items()}

#     now = request.timestamp()
#     values = []
#     for family in text_string_to_metric_families(response.text):
#         for sample in family.samples:
#             if sample.labels.get("slurmjobid") != job_id:
#                 continue

#             job_field = _JOB_FIELD_BY_METRIC.get(family.name)
#             if job_field is not None:
#                 if not request.wants(metric=job_field.name, device="job"):
#                     continue
#                 values.append(
#                     MetricValue(
#                         timestamp=now,
#                         device="job",
#                         name=job_field.name,
#                         statistic="point",
#                         value=sample.value * job_field.slurm_exporter_scale,
#                         unit=job_field.unit,
#                     )
#                 )
#                 continue

#             if family.name == "slurm_job_threads_count":
#                 name = _THREAD_STATE_TO_METRIC.get(sample.labels.get("state"))
#                 if name is None or not request.wants(metric=name, device="job"):
#                     continue
#                 values.append(
#                     MetricValue(
#                         timestamp=now,
#                         device="job",
#                         name=name,
#                         statistic="point",
#                         value=sample.value,
#                         unit="count",
#                     )
#                 )
#                 continue

#             if family.name == "slurm_job_core_usage":
#                 core = sample.labels.get("core", "")
#                 if not core.isdigit():
#                     continue
#                 local_id = physical_to_local_cpu.get(int(core))
#                 if local_id is None:
#                     continue
#                 device = f"cpu{local_id}"
#                 if not request.wants(metric="cpu_core_usage", device=device):
#                     continue
#                 values.append(
#                     MetricValue(
#                         timestamp=now,
#                         device=device,
#                         name="cpu_core_usage",
#                         statistic="total",
#                         value=sample.value,
#                         unit="ns",
#                     )
#                 )
#     return values


async def poll_system(request: MetricRequest) -> list[MetricValue]:
    """Poll CPU/RAM metrics."""
    now = request.timestamp()
    values = []

    if request.wants(metric="cpu_util"):
        percpu = await asyncio.to_thread(psutil.cpu_percent, interval=0.1, percpu=True)

        # psutil.cpu_percent(percpu=True) reads /proc/stat, which reports every
        # logical CPU on the node regardless of our cgroup's cpuset -- so under
        # a Slurm job, restrict to (and relabel by local index) only the cores
        # real_cpu_mapping says are actually ours. Outside a Slurm job (mapping
        # empty) there's nothing to restrict to, so every CPU is reported.
        cpu_mapping = await real_cpu_mapping(request.runner)
        if cpu_mapping:
            indexed_pcts = {
                local_id: percpu[physical_id]
                for local_id, physical_id in cpu_mapping.items()
                if physical_id < len(percpu)
            }
        else:
            indexed_pcts = dict(enumerate(percpu))

        for cpu_id, pct in indexed_pcts.items():
            device = f"cpu{cpu_id}"
            if not request.wants(device=device):
                continue
            values.append(
                MetricValue(
                    timestamp=now,
                    device=device,
                    name="cpu_util",
                    statistic="point",
                    value=pct / 100.0,
                    unit="fraction",
                )
            )

    if request.wants(metric="ram_util", device="system"):
        # Under a Slurm job, psutil.virtual_memory() reports whole-node RAM,
        # ignoring our cgroup's memory limit entirely -- so prefer the ratio
        # between the job's own cgroup usage and limit when there's a job to
        # scope to. Falls back to whole-node RAM outside a Slurm job, or if the
        # job has no memory limit set (memory.max == "max").
        ram_ratio = await _job_ram_ratio(request.runner)
        if ram_ratio is None:
            ram_ratio = psutil.virtual_memory().percent / 100.0
        values.append(
            MetricValue(
                timestamp=now,
                device="system",
                name="ram_util",
                statistic="point",
                value=ram_ratio,
                unit="fraction",
            )
        )
    return values


async def _job_ram_ratio(runner: Runner) -> float | None:
    """Ratio of current to max memory usage for our Slurm job's cgroup.

    Returns None if there's no Slurm job, the cgroup files aren't readable, or
    the job has no memory limit set (memory.max == "max").
    """
    job_id = runner.slurm_job_id()
    if not job_id:
        return None

    try:
        current_raw = await runner.read(_MEMUSE_PATH.format(job_id=job_id))
        max_raw = await runner.read(_MEMMAX_PATH.format(job_id=job_id))
    except OSError:
        return None

    max_raw = max_raw.strip()
    if max_raw == "max":
        return None

    try:
        current = int(current_raw.strip())
        limit = int(max_raw)
    except ValueError:
        return None
    if limit <= 0:
        return None

    return current / limit
