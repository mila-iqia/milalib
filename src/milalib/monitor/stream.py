import asyncio
from dataclasses import replace
from typing import AsyncIterable

from ..utils import Runner
from .poll import (
    MetricRequest,
    MetricValue,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_system,
)

GPU_SOURCE_NAMES = ("dcgmi", "dcgm_exporter", "prometheus")
_GPU_POLLERS = [poll_from_dcgmi, poll_from_dcgm_exporter, poll_from_prometheus]


def restrict_to_source(runner: Runner, source: str) -> Runner:
    """Return a copy of `runner` tweaked so only `source` can supply GPU metrics.

    dcgmi is disabled by forcing its command to be unusable (regardless of
    whether a real one is on PATH), and dcgm_exporter/prometheus are disabled
    by clearing their urlmap entries -- either way the corresponding poller
    returns None and stream_metrics drops it from the rotation for good,
    leaving only `source` as a candidate.
    """
    if source not in GPU_SOURCE_NAMES:
        raise ValueError(
            f"Unknown source {source!r}; must be one of {', '.join(GPU_SOURCE_NAMES)}"
        )

    simulators = dict(runner.simulators)
    urlmap = dict(runner.urlmap)
    if source != "dcgmi":
        simulators["dcgmi"] = None
    if source != "dcgm_exporter":
        urlmap["dcgm_exporter"] = None
    if source != "prometheus":
        urlmap["prometheus"] = None
    return replace(runner, simulators=simulators, urlmap=urlmap)


async def stream_metrics(request: MetricRequest, interval=0.1) -> AsyncIterable[MetricValue]:
    """Yield MetricValues for `request` forever, one poll cycle every `interval` seconds.

    GPU metrics are tried via dcgmi, falling back to the dcgm exporter, then to
    prometheus. Whichever source returns None (not usable on this node) is
    dropped from the rotation for good, so once one source is found to work it
    is the only one tried on every subsequent cycle -- and if it later stops
    working (returns None), the next one in line takes over.
    """
    candidates = list(_GPU_POLLERS)
    while True:
        for value in await poll_system(request):
            yield value

        while candidates:
            gpu_values = await candidates[0](request)
            if gpu_values is not None:
                for value in gpu_values:
                    yield value
                break
            candidates.pop(0)

        await asyncio.sleep(interval)
