import asyncio
import json
import sys
from contextlib import aclosing
from dataclasses import dataclass, field, replace

from serieux import CommandLineArguments, deserialize, serialize

from ..place import directory
from ..utils import Runner
from .poll import MetricRequest, MetricValue, metric_descriptions
from .stream import stream_metric_batches, stream_metrics

# Device names are node-dependent (how many GPUs/CPUs there are isn't known
# without actually polling), so devices are only validated by shape/kind, not
# by instance -- "gpu999" is accepted even on a 2-GPU node, but "gpuz" is not.
DEVICE_KINDS = ("system", "cpu<N>", "gpu<N>")
# DEVICE_KINDS = ("system", "job", "cpu<N>", "gpu<N>")
# Sources disabled by clearing a urlmap entry rather than a simulators override
# (dcgmi is the only one that goes through Runner.exec instead of Runner.get).
_URLMAP_SOURCES = ("dcgm_exporter", "slurm_exporter", "prometheus")

GPU_SOURCE_NAMES = ("dcgmi", "dcgm_exporter", "slurm_exporter", "prometheus")


def restrict_to_source(runner: Runner, source: str) -> Runner:
    """Return a copy of `runner` tweaked so only `source` can supply GPU metrics.

    dcgmi is disabled by forcing its command to be unusable (regardless of
    whether a real one is on PATH), and dcgm_exporter/slurm_exporter/prometheus
    are disabled by clearing their urlmap entries -- either way the
    corresponding poller returns None and stream_metrics drops it from the
    rotation for good, leaving only `source` as a candidate.
    """
    if source not in GPU_SOURCE_NAMES:
        raise ValueError(
            f"Unknown source {source!r}; must be one of {', '.join(GPU_SOURCE_NAMES)}"
        )

    simulators = dict(runner.simulators)
    urlmap = dict(runner.urlmap)
    if source != "dcgmi":
        simulators["dcgmi"] = None
    for name in _URLMAP_SOURCES:
        if source != name:
            urlmap[name] = None
    return replace(runner, simulators=simulators, urlmap=urlmap)


def _bold(text: str) -> str:
    return f"\033[1m{text}\033[0m" if sys.stdout.isatty() else text


@dataclass
class Monitor:
    """Stream system, job and device metrics as JSON lines."""

    # Polling interval, in seconds
    # [alias: -i]
    interval: float = 5

    # Metric names to poll (default: selected subset) (-m all to select all)
    # [alias: -m]
    # [action: append]
    metrics: list[str] = field(default_factory=list)

    # Device names to poll (default: selected subset)
    # [alias: -d]
    # [action: append]
    devices: list[str] = field(default_factory=list)

    # Poll the metrics a single time, then exit, instead of streaming them
    # forever every --interval seconds
    # [alias: -s]
    sample: bool = False

    # List all known metric and device names, then exit
    # [alias: -l]
    list: bool = False

    # Force GPU metrics to come from this source only (dcgmi, dcgm_exporter,
    # slurm_exporter, or prometheus) instead of trying them in order and
    # falling back
    source: str | None = None

    # Base URL of a dcgm-exporter /metrics endpoint, used as a fallback if dcgmi
    # itself is not usable on this node
    exporter_url: str | None = None

    # Base URL of a slurm-job-exporter /metrics endpoint, used as a fallback
    # for GPU metrics if neither dcgmi nor the dcgm exporter are usable on this
    # node, and as the only source of job-level memory/CPU metrics
    slurm_exporter_url: str | None = None

    # Base URL of a prometheus server, used as a fallback if none of dcgmi, the
    # dcgm exporter, or slurm-job-exporter are usable on this node
    prometheus_url: str | None = None

    def build_runner(self) -> Runner:
        urlmap = {
            "dcgm_exporter": self.exporter_url,
            "slurm_exporter": self.slurm_exporter_url,
            "prometheus": self.prometheus_url,
        }
        runner = directory.here().make_runner(
            urlmap={k: v for k, v in urlmap.items() if v is not None}
        )
        if self.source is not None:
            runner = restrict_to_source(runner, self.source)
        return runner

    def run(self) -> None:
        metrics = self.metrics
        if self.metrics and "all" in self.metrics:
            metrics = True
        elif not self.metrics:
            metrics = None

        if self.list:
            asyncio.run(_list_metrics())
            return

        request = MetricRequest(
            runner=self.build_runner(),
            metrics=metrics,
            devices=set(self.devices) if self.devices else None,
        )
        try:
            asyncio.run(_sample(request) if self.sample else _stream(request, self.interval))
        except KeyboardInterrupt:
            return


def _emit(value: MetricValue) -> None:
    print(json.dumps(serialize(MetricValue, value)), flush=True)


async def _stream(request: MetricRequest, interval: float) -> None:
    async for value in stream_metrics(request, interval=interval):
        _emit(value)


async def _sample(request: MetricRequest) -> None:
    """Print the metrics of a single poll cycle, then return."""
    async with aclosing(stream_metric_batches(request)) as batches:
        for value in await anext(batches):
            _emit(value)


async def _list_metrics() -> None:
    descriptions = await metric_descriptions(MetricRequest(metrics=True, runner=Runner()))
    width = max((len(d.name) for d in descriptions), default=0)

    print("Metrics:")
    for d in descriptions:
        print(f"  {_bold(d.name.ljust(width))}  {d.description}")

    print("Devices:")
    for kind in DEVICE_KINDS:
        print(f"  {_bold(kind)}")


def main(argv: list[str] | None = None) -> None:
    args = deserialize(Monitor, CommandLineArguments(sys.argv[1:] if argv is None else argv))
    args.run()
