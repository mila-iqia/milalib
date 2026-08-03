import asyncio
import json
import sys
from dataclasses import dataclass, field

from serieux import CommandLineArguments, deserialize, serialize

from ..utils import Runner
from .poll import DEVICE_KINDS, MetricRequest, MetricValue, metric_descriptions
from .stream import stream_metrics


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

    # Base URL of a prometheus server, used as a fallback if neither dcgmi nor
    # the dcgm exporter are usable on this node
    prometheus_url: str | None = None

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


def main(argv: list[str] | None = None) -> None:
    args = deserialize(Args, CommandLineArguments(sys.argv[1:] if argv is None else argv))
    if args.list:
        asyncio.run(_list_metrics())
        return

    runner = Runner(
        urlmap={"dcgmi_exporter": args.exporter_url, "prometheus": args.prometheus_url}
    )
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
