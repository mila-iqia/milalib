import asyncio
from typing import AsyncIterable

from .poll import (
    MetricRequest,
    MetricValue,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_system,
)

_GPU_POLLERS = [poll_from_dcgmi, poll_from_dcgm_exporter, poll_from_prometheus]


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
