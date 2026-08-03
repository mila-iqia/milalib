import pytest

from milalib.monitor.poll import (
    MetricRequest,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
)
from milalib.monitor.stream import restrict_to_source, stream_metrics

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


def test_restrict_to_source_rejects_unknown_source():
    with pytest.raises(ValueError):
        restrict_to_source(make_runner(), "bogus")


async def test_restrict_to_source_disables_dcgmi(exporter_url):
    # dcgmi is genuinely usable here (it's the default fallback winner), but
    # restricting to dcgm_exporter must make it return None regardless.
    runner = make_runner(ngpus=2, exporter_url=exporter_url)
    restricted = restrict_to_source(runner, "dcgm_exporter")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    assert await poll_from_dcgmi(request) is None
    exporter_values = await poll_from_dcgm_exporter(request)
    assert exporter_values
    assert {v.device for v in exporter_values} == {"gpu0", "gpu1"}


async def test_restrict_to_source_disables_the_other_two():
    runner = make_runner(ngpus=2)
    restricted = restrict_to_source(runner, "dcgmi")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    dcgmi_values = await poll_from_dcgmi(request)
    assert dcgmi_values
    assert await poll_from_dcgm_exporter(request) is None
    assert await poll_from_prometheus(request) is None


async def test_restrict_to_source_forces_prometheus_over_working_dcgmi(
    exporter_url, prometheus_url
):
    # All three sources are genuinely usable here: dcgmi/exporter would report
    # 2 GPUs (ngpus=2), but job 100001 is a deterministic *1*-GPU job under
    # seed 90 in the fake prometheus -- so seeing only gpu0 proves prometheus,
    # not dcgmi or the exporter, actually answered.
    runner = make_runner(
        ngpus=2,
        exporter_url=exporter_url,
        prometheus_url=prometheus_url,
        slurm_job_id="100001",
    )
    restricted = restrict_to_source(runner, "prometheus")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    values = await collect(stream_metrics(request, interval=0.01), 2)
    assert values
    assert {v.device for v in values} == {"gpu0"}
