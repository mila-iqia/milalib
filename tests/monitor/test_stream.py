import pytest

from milalib.monitor.poll import (
    MetricRequest,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_from_slurm_exporter,
)
from milalib.monitor.stream import restrict_to_source, stream_metric_batches, stream_metrics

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


async def test_stream_metrics_falls_back_to_slurm_exporter(slurm_exporter_url):
    # dcgmi and the dcgm exporter are both unavailable; slurm-job-exporter is
    # next in the rotation and doesn't need a GPU mapping at all.
    request = MetricRequest(
        runner=make_runner(
            dcgmi_exists=False,
            slurm_exporter_url=slurm_exporter_url,
            slurm_job_id="100001",
        ),
        metrics={"gpu_util"},
    )
    values = await collect(stream_metrics(request, interval=0.01), 2)
    assert values
    assert all(v.name == "gpu_util" for v in values)
    assert {v.device for v in values} == {"gpu0", "gpu1"}  # job 100001 under seed 90


async def test_stream_metrics_slurm_exporter_before_prometheus(slurm_exporter_url, prometheus_url):
    # Job 100001 is a 2-GPU job in the fake slurm-job-exporter but a
    # deterministic 1-GPU job in the fake prometheus -- seeing gpu0+gpu1 (not
    # just gpu0) proves slurm-job-exporter answered, not prometheus.
    request = MetricRequest(
        runner=make_runner(
            dcgmi_exists=False,
            slurm_exporter_url=slurm_exporter_url,
            prometheus_url=prometheus_url,
            slurm_job_id="100001",
        ),
        metrics={"gpu_util"},
    )
    values = await collect(stream_metrics(request, interval=0.01), 2)
    assert values
    assert {v.device for v in values} == {"gpu0", "gpu1"}


# async def test_stream_metrics_includes_slurm_exporter_jobs(slurm_exporter_url):
#     # job-level/per-core metrics are polled unconditionally, same as poll_system
#     request = MetricRequest(
#         runner=make_runner(
#             ngpus=0,
#             slurm_exporter_url=slurm_exporter_url,
#             slurm_job_id="100001",
#             cpuset=SLURM_EXPORTER_CPU_RANGE,
#         ),
#         metrics={"job_mem_usage", "cpu_core_usage"},
#     )
#     values = await collect(stream_metrics(request, interval=0.01), 2)
#     assert values
#     names = {v.name for v in values}
#     assert "job_mem_usage" in names
#     assert "cpu_core_usage" in names


async def test_stream_metric_batches_groups_a_whole_cycle():
    request = MetricRequest(runner=make_runner(ngpus=2), metrics={"gpu_util", "ram_util"})
    batches = await collect(stream_metric_batches(request, interval=0.01), 2)
    for batch in batches:
        # One cycle: every gpu of the node plus the system metric, exactly once each.
        assert [(v.device, v.name) for v in batch] == [
            ("system", "ram_util"),
            ("gpu0", "gpu_util"),
            ("gpu1", "gpu_util"),
        ]


async def test_stream_metrics_is_stream_metric_batches_flattened():
    def request():
        return MetricRequest(runner=make_runner(ngpus=2), metrics={"gpu_util", "ram_util"})

    batches = await collect(stream_metric_batches(request(), interval=0.01), 2)
    values = await collect(stream_metrics(request(), interval=0.01), sum(map(len, batches)))
    flat = [v for batch in batches for v in batch]
    assert [(v.device, v.name) for v in values] == [(v.device, v.name) for v in flat]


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


async def test_restrict_to_source_disables_the_other_three():
    runner = make_runner(ngpus=2)
    restricted = restrict_to_source(runner, "dcgmi")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    dcgmi_values = await poll_from_dcgmi(request)
    assert dcgmi_values
    assert await poll_from_dcgm_exporter(request) is None
    assert await poll_from_slurm_exporter(request) is None
    assert await poll_from_prometheus(request) is None


async def test_restrict_to_source_slurm_exporter_disables_dcgmi(slurm_exporter_url):
    # dcgmi is genuinely usable here too, but restricting to slurm_exporter
    # must make it (and the dcgm exporter) return None regardless.
    runner = make_runner(ngpus=2, slurm_exporter_url=slurm_exporter_url, slurm_job_id="100001")
    restricted = restrict_to_source(runner, "slurm_exporter")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    assert await poll_from_dcgmi(request) is None
    assert await poll_from_dcgm_exporter(request) is None
    slurm_values = await poll_from_slurm_exporter(request)
    assert slurm_values
    assert {v.device for v in slurm_values} == {"gpu0", "gpu1"}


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
