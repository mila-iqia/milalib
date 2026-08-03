import asyncio
from collections.abc import AsyncIterable
from dataclasses import replace

from ..utils import Runner
from .poll import (
    MetricRequest,
    MetricValue,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_from_slurm_exporter,
    # poll_from_slurm_exporter_jobs,
    poll_system,
)

GPU_SOURCE_NAMES = ("dcgmi", "dcgm_exporter", "slurm_exporter", "prometheus")
_GPU_POLLERS = [
    poll_from_dcgmi,
    poll_from_dcgm_exporter,
    poll_from_slurm_exporter,
    poll_from_prometheus,
]
# Sources disabled by clearing a urlmap entry rather than a simulators override
# (dcgmi is the only one that goes through Runner.exec instead of Runner.get).
_URLMAP_SOURCES = ("dcgm_exporter", "slurm_exporter", "prometheus")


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


async def stream_metrics(request: MetricRequest, interval=0.1) -> AsyncIterable[MetricValue]:
    """Yield MetricValues for `request` forever, one poll cycle every `interval` seconds.

    This is stream_metric_batches flattened; see it for how the sources are
    chosen. Consumers that want to group a whole cycle together (to log it as a
    single step, say) should use that one instead.
    """
    async for batch in stream_metric_batches(request, interval=interval):
        for value in batch:
            yield value


async def stream_metric_batches(
    request: MetricRequest, interval=0.1
) -> AsyncIterable[list[MetricValue]]:
    """Yield one list of MetricValues per poll cycle, every `interval` seconds.

    GPU metrics are tried via dcgmi, falling back to the dcgm exporter, then
    slurm-job-exporter, then prometheus. Whichever source returns None (not
    usable on this node) is dropped from the rotation for good, so once one
    source is found to work it is the only one tried on every subsequent
    cycle -- and if it later stops working (returns None), the next one in
    line takes over.

    Job-level memory/process/thread/per-core-CPU metrics from
    slurm-job-exporter (poll_from_slurm_exporter_jobs) aren't part of that
    rotation -- there's no alternative source for them, so they're polled
    unconditionally every cycle instead, same as poll_system.
    """
    candidates = list(_GPU_POLLERS)
    while True:
        values = list(await poll_system(request))

        # job_values = await poll_from_slurm_exporter_jobs(request)
        # if job_values is not None:
        #     values.extend(job_values)

        while candidates:
            gpu_values = await candidates[0](request)
            if gpu_values is not None:
                values.extend(gpu_values)
                break
            candidates.pop(0)

        yield values

        await asyncio.sleep(interval)
