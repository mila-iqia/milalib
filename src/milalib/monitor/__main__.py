import asyncio
import json
import sys
from dataclasses import dataclass, field

from serieux import CommandLineArguments, deserialize, serialize

from ..utils import Runner
from .poll import MetricRequest, MetricValue, metric_descriptions
from .stream import restrict_to_source, stream_metrics

# Device names are node-dependent (how many GPUs/CPUs there are isn't known
# without actually polling), so devices are only validated by shape/kind, not
# by instance -- "gpu999" is accepted even on a 2-GPU node, but "gpuz" is not.
DEVICE_KINDS = ("system", "job", "cpu<N>", "gpu<N>")


@dataclass
class Args:
    # Polling interval, in seconds
    # [alias: -i]
    interval: float = 0.1

    # Metric names to poll (default: all of them)
    # [alias: -m]
    # [action: append]
    metrics: list[str] = field(default_factory=list)

    # Device names to poll (default: all of them)
    # [alias: -d]
    # [action: append]
    devices: list[str] = field(default_factory=list)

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

    # Force GPU metrics to come from this source only (dcgmi, dcgm_exporter,
    # slurm_exporter, or prometheus) instead of trying them in order and
    # falling back
    # [alias: -s]
    source: str | None = None

    # List all known metric and device names, then exit
    # [alias: -l]
    list: bool = False


async def _run(request: MetricRequest, interval: float) -> None:
    async for value in stream_metrics(request, interval=interval):
        print(json.dumps(serialize(MetricValue, value)), flush=True)


def _bold(text: str) -> str:
    return f"\033[1m{text}\033[0m" if sys.stdout.isatty() else text


async def _list_metrics() -> None:
    descriptions = await metric_descriptions(MetricRequest(runner=Runner()))
    width = max((len(d.name) for d in descriptions), default=0)

    print("Metrics:")
    for d in descriptions:
        print(f"  {_bold(d.name.ljust(width))}  {d.description}")

    print("Devices:")
    for kind in DEVICE_KINDS:
        print(f"  {_bold(kind)}")


def _build_runner(args: Args) -> Runner:
    runner = Runner(
        urlmap={
            "dcgm_exporter": args.exporter_url,
            "slurm_exporter": args.slurm_exporter_url,
            "prometheus": args.prometheus_url,
        }
    )
    if args.source is not None:
        runner = restrict_to_source(runner, args.source)
    return runner


def main(argv: list[str] | None = None) -> None:
    args = deserialize(Args, CommandLineArguments(sys.argv[1:] if argv is None else argv))
    if args.list:
        asyncio.run(_list_metrics())
        return

    runner = _build_runner(args)
    request = MetricRequest(
        runner=runner,
        metrics=set(args.metrics) if args.metrics else True,
        devices=set(args.devices) if args.devices else True,
    )
    try:
        asyncio.run(_run(request, args.interval))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
