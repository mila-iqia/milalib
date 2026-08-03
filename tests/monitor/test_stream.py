from milalib.monitor.poll import MetricRequest
from milalib.monitor.stream import stream_metrics

from ..common import make_runner


async def collect(agen, n):
    values = []
    async for v in agen:
        values.append(v)
        if len(values) >= n:
            break
    return values


async def test_stream_metrics_uses_dcgmi():
    request = MetricRequest(runner=make_runner(ngpus=2), metrics={"gpu_util"})
    values = await collect(stream_metrics(request, interval=0.01), 4)
    assert all(v.name == "gpu_util" for v in values)
    assert {v.device for v in values} == {"gpu0", "gpu1"}


async def test_stream_metrics_falls_back_to_exporter(exporter_url):
    # dcgmi itself is missing, but the mapping can still be resolved through the
    # exporter, and once dcgmi's own poll fails it should be dropped for good
    # in favor of the exporter.
    request = MetricRequest(
        runner=make_runner(ngpus=2, dcgmi_exists=False, exporter_url=exporter_url),
        metrics={"gpu_util"},
    )
    values = await collect(stream_metrics(request, interval=0.01), 4)
    assert all(v.name == "gpu_util" for v in values)
    assert {v.device for v in values} == {"gpu0", "gpu1"}


async def test_stream_metrics_falls_back_to_prometheus(prometheus_url):
    # Neither nvidia-smi nor dcgmi are available at all, so there's no GPU
    # mapping to speak of -- only the job-scoped prometheus source can work.
    request = MetricRequest(
        runner=make_runner(
            nvidia_exists=False,
            dcgmi_exists=False,
            prometheus_url=prometheus_url,
            slurm_job_id="100001",
        ),
        metrics={"gpu_util"},
    )
    values = await collect(stream_metrics(request, interval=0.01), 2)
    assert values
    assert all(v.name == "gpu_util" and v.device == "gpu0" for v in values)


async def test_stream_metrics_no_gpu_source_still_yields_system():
    request = MetricRequest(runner=make_runner(ngpus=0), metrics={"ram_util"})
    values = await collect(stream_metrics(request, interval=0.01), 3)
    assert all(v.name == "ram_util" for v in values)
