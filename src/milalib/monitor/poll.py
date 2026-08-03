import asyncio
import os
import time
from dataclasses import dataclass

import psutil
from prometheus_client.parser import text_string_to_metric_families

from ..utils import Runner
from .identify import real_gpu_mapping


@dataclass(kw_only=True)
class MetricRequest:
    # The command runner / url getter
    runner: Runner

    # The set of metric names we want to get, or True for all of them
    metrics: bool | set[str] = True

    # The set of devices we want metrics for, or True for all of them
    devices: bool | set[str] = True

    def timestamp(self):
        return time.time()

    def wants(self, *, metric: str | None = None, device: str | None = None) -> bool:
        if metric is not None and not (self.metrics is True or metric in self.metrics):
            return False
        if device is not None and not (self.devices is True or device in self.devices):
            return False
        return True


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
    ),
    _GpuField(
        name="power",
        description="GPU power draw",
        unit="W",
        dcgmi_field_id=155,
        exporter_metric="DCGM_FI_DEV_POWER_USAGE",
        prometheus_metric="slurm_job_power_gpu",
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
    ),
    _GpuField(
        name="tensor_active",
        description="Fraction of time the tensor pipe was active",
        unit="fraction",
        dcgmi_field_id=1004,
        exporter_metric="DCGM_FI_PROF_PIPE_TENSOR_ACTIVE",
        prometheus_metric="slurm_job_tensor_gpu",
        prometheus_scale=0.01,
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
    ),
    _GpuField(
        name="fp32_active",
        description="Fraction of time the fp32 pipe was active",
        unit="fraction",
        dcgmi_field_id=1007,
        exporter_metric="DCGM_FI_PROF_PIPE_FP32_ACTIVE",
        prometheus_metric="slurm_job_fp32_gpu",
        prometheus_scale=0.01,
    ),
    _GpuField(
        name="fp16_active",
        description="Fraction of time the fp16 pipe was active",
        unit="fraction",
        dcgmi_field_id=1008,
        exporter_metric="DCGM_FI_PROF_PIPE_FP16_ACTIVE",
        prometheus_metric="slurm_job_fp16_gpu",
        prometheus_scale=0.01,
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
]

_DCGMI_FIELDS = [f for f in _GPU_FIELDS if f.dcgmi_field_id is not None]
_EXPORTER_METRIC_TO_FIELD = {f.exporter_metric: f for f in _GPU_FIELDS if f.exporter_metric}
_PROMETHEUS_METRIC_TO_FIELD = {f.prometheus_metric: f for f in _GPU_FIELDS if f.prometheus_metric}

_SYSTEM_METRIC_DESCRIPTIONS = [
    MetricDescription(name="cpu_util", description="Per-core CPU utilization"),
    MetricDescription(name="ram_util", description="RAM utilization"),
]


async def metric_descriptions(request: MetricRequest) -> list[MetricDescription]:
    """Return the descriptions of the metrics available on this node."""
    return [
        MetricDescription(name=f.name, description=f.description)
        for f in _GPU_FIELDS
        if request.wants(metric=f.name)
    ] + [d for d in _SYSTEM_METRIC_DESCRIPTIONS if request.wants(metric=d.name)]


async def poll_from_dcgmi(request: MetricRequest) -> list[MetricValue]:
    """Poll GPU metrics using the `dcgmi` command."""
    runner = request.runner
    gpu_fields = [f for f in _DCGMI_FIELDS if request.wants(metric=f.name)]
    if not gpu_fields:
        return []

    mapping = await real_gpu_mapping(runner)
    if not mapping:
        return []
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
        return []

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


async def poll_from_dcgm_exporter(request: MetricRequest) -> list[MetricValue]:
    """Poll GPU metrics by poking the dcgm exporter."""
    runner = request.runner
    mapping = await real_gpu_mapping(runner)
    if not mapping:
        return []
    physical_to_local = {physical: local for local, physical in mapping.items()}

    response = await runner.get("dcgmi_exporter", "/metrics")
    if response is None:
        return []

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


def _slurm_job_id(runner: Runner) -> str | None:
    return runner.env.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_ID")


async def poll_from_prometheus(request: MetricRequest) -> list[MetricValue]:
    """Poll GPU metrics from prometheus."""
    runner = request.runner
    job_id = _slurm_job_id(runner)
    if not job_id:
        return []

    wanted_fields = {
        prom_name: gpu_field
        for prom_name, gpu_field in _PROMETHEUS_METRIC_TO_FIELD.items()
        if request.wants(metric=gpu_field.name)
    }
    if not wanted_fields:
        return []

    names = "|".join(wanted_fields)
    query = f'{{__name__=~"{names}",slurmjobid="{job_id}"}}'
    response = await runner.get("prometheus", "/api/v1/query", query=query)
    if response is None:
        return []

    payload = response.json()
    if payload.get("status") != "success":
        return []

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


async def poll_system(request: MetricRequest) -> list[MetricValue]:
    """Poll CPU/RAM metrics."""
    now = request.timestamp()
    values = []

    if request.wants(metric="cpu_util"):
        percpu = await asyncio.to_thread(psutil.cpu_percent, interval=0.1, percpu=True)
        for cpu_id, pct in enumerate(percpu):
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
        values.append(
            MetricValue(
                timestamp=now,
                device="system",
                name="ram_util",
                statistic="point",
                value=psutil.virtual_memory().percent / 100.0,
                unit="fraction",
            )
        )
    return values
