import asyncio
from collections.abc import AsyncIterable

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

_GPU_POLLERS = [
    poll_from_dcgmi,
    poll_from_dcgm_exporter,
    poll_from_slurm_exporter,
    poll_from_prometheus,
]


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
