import pytest

from milalib.monitor.poll import (
    MetricDescription,
    MetricRequest,
    MetricValue,
    metric_descriptions,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_system,
)

from ..common import free_port, make_runner

GPU_ONLY_FIELDS = {
    "gpu_temp",
    "mem_temp",
    "sm_clock",
    "mem_clock",
    "fb_total",
    "sm_active",
    "dram_active",
}


def make_request(runner=None, metrics=True, devices=True, **runner_kwargs):
    return MetricRequest(
        runner=runner if runner is not None else make_runner(**runner_kwargs),
        metrics=metrics,
        devices=devices,
    )


def check_gpu_values(values, expected_devices):
    assert values
    assert all(isinstance(v, MetricValue) for v in values)
    assert {v.device for v in values} == expected_devices
    for v in values:
        assert v.value >= 0


def test_metric_request_rejects_unknown_metric():
    with pytest.raises(ValueError):
        make_request(metrics={"gpu_util", "not_a_real_metric"})


def test_metric_request_rejects_unknown_device():
    with pytest.raises(ValueError):
        make_request(devices={"gpu0", "not_a_device"})


def test_metric_request_accepts_any_gpu_or_cpu_index():
    # Device validation is by shape only -- indices aren't checked against
    # actual hardware since that isn't known without polling.
    make_request(devices={"gpu999", "cpu42", "system"})


async def test_metric_descriptions():
    descriptions = await metric_descriptions(make_request())
    assert descriptions
    assert all(isinstance(d, MetricDescription) for d in descriptions)
    names = {d.name for d in descriptions}
    assert {"gpu_util", "mem_util", "power", "cpu_util", "ram_util"} <= names


async def test_metric_descriptions_filtered():
    request = make_request(metrics={"gpu_util", "cpu_util"})
    descriptions = await metric_descriptions(request)
    assert {d.name for d in descriptions} == {"gpu_util", "cpu_util"}


async def test_poll_from_dcgmi():
    request = make_request(ngpus=4)
    values = await poll_from_dcgmi(request)
    check_gpu_values(values, {"gpu0", "gpu1", "gpu2", "gpu3"})
    names = {v.name for v in values}
    assert "gpu_util" in names
    assert "sm_occupancy" in names
    for v in values:
        if v.name == "gpu_util":
            assert 0 <= v.value <= 1


async def test_poll_from_dcgmi_restricted():
    # dcgmi bypasses the cgroup, but poll_from_dcgmi must narrow to our GPUs
    # (via real_gpu_mapping) and report them under nvidia-smi's local numbering
    request = make_request(ngpus=8, mapping=[5, 0, 3])
    values = await poll_from_dcgmi(request)
    check_gpu_values(values, {"gpu0", "gpu1", "gpu2"})


async def test_poll_from_dcgmi_no_gpu():
    # No GPUs mapped -- dcgmi isn't usable for this request, not just "empty"
    request = make_request(ngpus=0)
    assert await poll_from_dcgmi(request) is None


async def test_poll_from_dcgmi_missing():
    request = make_request(dcgmi_exists=False)
    assert await poll_from_dcgmi(request) is None


async def test_poll_from_dcgmi_no_nvidia_smi():
    request = make_request(nvidia_exists=False)
    assert await poll_from_dcgmi(request) is None


async def test_poll_from_dcgmi_no_metrics_wanted():
    # Nothing requested is a valid, empty result -- not "unavailable"
    request = make_request(ngpus=4, metrics={"ram_util"})
    assert await poll_from_dcgmi(request) == []


async def test_poll_from_dcgmi_repeated_calls():
    # real_gpu_mapping is memoized per runner -- polling on the same runner
    # every cycle (the whole point of this function) must not crash on reuse.
    runner = make_runner(ngpus=2)
    first = await poll_from_dcgmi(make_request(runner=runner))
    second = await poll_from_dcgmi(make_request(runner=runner))
    assert first and second


async def test_poll_from_dcgmi_metrics_filter():
    request = make_request(ngpus=2, metrics={"gpu_util"})
    values = await poll_from_dcgmi(request)
    assert values
    assert {v.name for v in values} == {"gpu_util"}


async def test_poll_from_dcgmi_devices_filter():
    request = make_request(ngpus=4, devices={"gpu1"})
    values = await poll_from_dcgmi(request)
    assert values
    assert {v.device for v in values} == {"gpu1"}


async def test_poll_from_dcgm_exporter(exporter_url):
    request = make_request(ngpus=8, exporter_url=exporter_url)
    values = await poll_from_dcgm_exporter(request)
    check_gpu_values(values, {f"gpu{i}" for i in range(8)})
    names = {v.name for v in values}
    assert "gpu_util" in names
    assert "tensor_active" in names
    for v in values:
        if v.name in ("gpu_util", "mem_util", "tensor_active", "sm_occupancy"):
            assert 0 <= v.value <= 1


async def test_poll_from_dcgm_exporter_restricted(exporter_url):
    request = make_request(ngpus=8, mapping=[5, 0, 3], exporter_url=exporter_url)
    values = await poll_from_dcgm_exporter(request)
    check_gpu_values(values, {"gpu0", "gpu1", "gpu2"})


async def test_poll_from_dcgm_exporter_unconfigured():
    # No exporter registered in the urlmap
    assert await poll_from_dcgm_exporter(make_request()) is None


async def test_poll_from_dcgm_exporter_unreachable():
    request = make_request(exporter_url=f"http://127.0.0.1:{free_port()}")
    assert await poll_from_dcgm_exporter(request) is None


async def test_poll_from_dcgm_exporter_no_gpu(exporter_url):
    request = make_request(ngpus=0, exporter_url=exporter_url)
    assert await poll_from_dcgm_exporter(request) is None


async def test_poll_from_dcgm_exporter_no_metrics_wanted(exporter_url):
    request = make_request(ngpus=2, exporter_url=exporter_url, metrics={"ram_util"})
    assert await poll_from_dcgm_exporter(request) == []


async def test_poll_from_dcgm_exporter_metrics_filter(exporter_url):
    request = make_request(ngpus=2, exporter_url=exporter_url, metrics={"gpu_util"})
    values = await poll_from_dcgm_exporter(request)
    assert values
    assert {v.name for v in values} == {"gpu_util"}


async def test_poll_from_prometheus(prometheus_url):
    # Under seed 90, job 100001 is a deterministic single-GPU job
    request = make_request(prometheus_url=prometheus_url, slurm_job_id="100001")
    values = await poll_from_prometheus(request)
    check_gpu_values(values, {"gpu0"})
    names = {v.name for v in values}
    assert "gpu_util" in names
    for v in values:
        if v.name in ("gpu_util", "mem_util", "tensor_active", "sm_occupancy"):
            assert 0 <= v.value <= 1
        assert v.name not in GPU_ONLY_FIELDS


async def test_poll_from_prometheus_no_job_id(prometheus_url):
    request = make_request(prometheus_url=prometheus_url)
    assert await poll_from_prometheus(request) is None


async def test_poll_from_prometheus_unconfigured():
    # No prometheus registered in the urlmap
    request = make_request(slurm_job_id="100001")
    assert await poll_from_prometheus(request) is None


async def test_poll_from_prometheus_unreachable():
    request = make_request(prometheus_url=f"http://127.0.0.1:{free_port()}", slurm_job_id="100001")
    assert await poll_from_prometheus(request) is None


async def test_poll_from_prometheus_no_metrics_wanted(prometheus_url):
    request = make_request(
        prometheus_url=prometheus_url, slurm_job_id="100001", metrics={"ram_util"}
    )
    assert await poll_from_prometheus(request) == []


async def test_poll_from_prometheus_metrics_filter(prometheus_url):
    request = make_request(
        prometheus_url=prometheus_url, slurm_job_id="100001", metrics={"gpu_util"}
    )
    values = await poll_from_prometheus(request)
    assert values
    assert {v.name for v in values} == {"gpu_util"}


async def test_poll_system():
    values = await poll_system(make_request())
    assert values
    assert all(isinstance(v, MetricValue) for v in values)
    assert {v.name for v in values} == {"cpu_util", "ram_util"}
    system_values = [v for v in values if v.name == "ram_util"]
    assert len(system_values) == 1
    assert system_values[0].device == "system"
    cpu_values = [v for v in values if v.name == "cpu_util"]
    assert len(cpu_values) >= 1
    for v in values:
        assert 0 <= v.value <= 1
        assert v.unit == "fraction"


async def test_poll_system_metrics_filter():
    request = make_request(metrics={"ram_util"})
    values = await poll_system(request)
    assert {v.name for v in values} == {"ram_util"}


async def test_poll_system_devices_filter():
    request = make_request(devices={"system"})
    values = await poll_system(request)
    assert values
    assert {v.device for v in values} == {"system"}
