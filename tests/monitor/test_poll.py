import pytest

from milalib.monitor.poll import (
    MetricDescription,
    MetricRequest,
    MetricValue,
    metric_descriptions,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_from_slurm_exporter,
    # poll_from_slurm_exporter_jobs,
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
    # assert {"job_mem_usage", "job_process_count", "job_threads_running", "cpu_core_usage"} <= names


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


async def test_poll_system_uses_cpu_mapping_when_present():
    # Under a Slurm job, cpu_util must be restricted to (and relabeled by
    # local index for) only the cores real_cpu_mapping says are ours.
    request = make_request(metrics={"cpu_util"}, slurm_job_id="424242", cpuset="0-1")
    values = await poll_system(request)
    assert {v.device for v in values} == {"cpu0", "cpu1"}


async def test_poll_system_ignores_out_of_range_cpu_mapping():
    request = make_request(metrics={"cpu_util"}, slurm_job_id="424242", cpuset="0,999999")
    values = await poll_system(request)
    assert {v.device for v in values} == {"cpu0"}


async def test_poll_system_no_cpu_mapping_reports_every_cpu():
    # No Slurm job -- nothing to restrict to, so every CPU psutil sees is
    # reported, same as before real_cpu_mapping was wired in.
    request = make_request(metrics={"cpu_util"})
    values = await poll_system(request)
    assert values


async def test_poll_system_uses_cgroup_ram_when_present():
    # Under a Slurm job, ram_util must be the job's own cgroup usage/limit
    # ratio, not whole-node RAM.
    request = make_request(
        metrics={"ram_util"},
        slurm_job_id="424242",
        mem_current=str(2 * 2**30),
        mem_max=str(8 * 2**30),
    )
    values = await poll_system(request)
    assert len(values) == 1
    assert values[0].device == "system"
    assert values[0].value == pytest.approx(0.25)


async def test_poll_system_ram_no_limit_falls_back_to_psutil():
    # memory.max == "max" means the job has no memory limit -- there's no
    # ratio to compute, so this falls back to whole-node RAM like no-job does.
    request = make_request(
        metrics={"ram_util"},
        slurm_job_id="424242",
        mem_current=str(2 * 2**30),
        mem_max="max",
    )
    values = await poll_system(request)
    assert len(values) == 1
    assert 0 <= values[0].value <= 1


async def test_poll_system_ram_no_cgroup_files_falls_back_to_psutil():
    # $SLURM_JOB_ID is set, but nothing populated the cgroup files
    request = make_request(metrics={"ram_util"}, slurm_job_id="424242")
    values = await poll_system(request)
    assert len(values) == 1
    assert 0 <= values[0].value <= 1


async def test_poll_system_ram_no_job_uses_psutil():
    request = make_request(metrics={"ram_util"})
    values = await poll_system(request)
    assert len(values) == 1
    assert 0 <= values[0].value <= 1


async def test_poll_from_slurm_exporter(slurm_exporter_url):
    # Under seed 90, job 100001 is a deterministic 2-GPU job. This poller is
    # GPU-only -- job_mem_*/cpu_core_usage/etc are poll_from_slurm_exporter_jobs.
    request = make_request(slurm_exporter_url=slurm_exporter_url, slurm_job_id="100001")
    values = await poll_from_slurm_exporter(request)
    assert values
    assert all(isinstance(v, MetricValue) for v in values)

    names = {v.name for v in values}
    assert {"gpu_util", "power", "fb_used"} <= names
    assert not {"job_mem_usage", "job_process_count", "cpu_core_usage"} & names

    devices = {v.device for v in values}
    assert devices == {"gpu0", "gpu1"}

    for v in values:
        if v.name in ("gpu_util", "mem_util", "sm_occupancy", "tensor_active", "fp32_active"):
            assert 0 <= v.value <= 1
        if v.name == "power":
            assert v.unit == "W"


async def test_poll_from_slurm_exporter_only_our_job(slurm_exporter_url):
    # The sim always simulates both 100001 and 100002 -- rows for the other
    # job must never leak into our request
    request = make_request(slurm_exporter_url=slurm_exporter_url, slurm_job_id="100001")
    values = await poll_from_slurm_exporter(request)
    gpu_utils = [v for v in values if v.name == "gpu_util" and v.device == "gpu0"]
    assert len(gpu_utils) == 1


async def test_poll_from_slurm_exporter_directional_metrics(slurm_exporter_url):
    request = make_request(
        slurm_exporter_url=slurm_exporter_url,
        slurm_job_id="100001",
        metrics={"pcie_tx_bytes", "pcie_rx_bytes", "nvlink_tx_bytes", "nvlink_rx_bytes"},
    )
    values = await poll_from_slurm_exporter(request)
    names_by_device = {}
    for v in values:
        names_by_device.setdefault(v.device, set()).add(v.name)
    assert names_by_device == {
        "gpu0": {"pcie_tx_bytes", "pcie_rx_bytes", "nvlink_tx_bytes", "nvlink_rx_bytes"},
        "gpu1": {"pcie_tx_bytes", "pcie_rx_bytes", "nvlink_tx_bytes", "nvlink_rx_bytes"},
    }


async def test_poll_from_slurm_exporter_metrics_filter(slurm_exporter_url):
    request = make_request(
        slurm_exporter_url=slurm_exporter_url,
        slurm_job_id="100001",
        metrics={"gpu_util"},
    )
    values = await poll_from_slurm_exporter(request)
    assert values
    assert {v.name for v in values} == {"gpu_util"}


async def test_poll_from_slurm_exporter_devices_filter(slurm_exporter_url):
    request = make_request(
        slurm_exporter_url=slurm_exporter_url,
        slurm_job_id="100001",
        devices={"gpu0"},
    )
    values = await poll_from_slurm_exporter(request)
    assert values
    assert {v.device for v in values} == {"gpu0"}


async def test_poll_from_slurm_exporter_no_job_id(slurm_exporter_url):
    request = make_request(slurm_exporter_url=slurm_exporter_url)
    assert await poll_from_slurm_exporter(request) is None


async def test_poll_from_slurm_exporter_unconfigured():
    request = make_request(slurm_job_id="100001")
    assert await poll_from_slurm_exporter(request) is None


async def test_poll_from_slurm_exporter_unreachable():
    request = make_request(
        slurm_exporter_url=f"http://127.0.0.1:{free_port()}", slurm_job_id="100001"
    )
    assert await poll_from_slurm_exporter(request) is None


# async def test_poll_from_slurm_exporter_jobs(slurm_exporter_url):
#     request = make_request(
#         slurm_exporter_url=slurm_exporter_url,
#         slurm_job_id="100001",
#         cpuset=SLURM_EXPORTER_CPU_RANGE,
#     )
#     values = await poll_from_slurm_exporter_jobs(request)
#     assert values
#     assert all(isinstance(v, MetricValue) for v in values)

#     names = {v.name for v in values}
#     assert {"job_mem_usage", "job_process_count", "job_threads_running", "cpu_core_usage"} <= names
#     assert not {"gpu_util", "power", "fb_used"} & names

#     devices = {v.device for v in values}
#     assert devices == {"job", "cpu0", "cpu1", "cpu2", "cpu3"}

#     for v in values:
#         if v.name == "cpu_core_usage":
#             assert v.statistic == "total"
#             assert v.unit == "ns"


# async def test_poll_from_slurm_exporter_jobs_cpu_filtering(slurm_exporter_url):
#     # The sim reports cores 32-35 for every job; Runner.filemap says the same
#     # range is ours, so real_cpu_mapping must map them to cpu0..cpu3 with none
#     # left over or missing.
#     request = make_request(
#         slurm_exporter_url=slurm_exporter_url,
#         slurm_job_id="100001",
#         cpuset=SLURM_EXPORTER_CPU_RANGE,
#         metrics={"cpu_core_usage"},
#     )
#     values = await poll_from_slurm_exporter_jobs(request)
#     assert {v.device for v in values} == {"cpu0", "cpu1", "cpu2", "cpu3"}


# async def test_poll_from_slurm_exporter_jobs_no_cpu_mapping(slurm_exporter_url):
#     # No cgroup cpuset file available (cpuset=None) -- real_cpu_mapping is
#     # empty, so every core in slurm_job_core_usage_total is filtered out
#     request = make_request(
#         slurm_exporter_url=slurm_exporter_url,
#         slurm_job_id="100001",
#         metrics={"cpu_core_usage"},
#     )
#     values = await poll_from_slurm_exporter_jobs(request)
#     assert values == []


# async def test_poll_from_slurm_exporter_jobs_only_our_job(slurm_exporter_url):
#     request = make_request(
#         slurm_exporter_url=slurm_exporter_url,
#         slurm_job_id="100001",
#         cpuset=SLURM_EXPORTER_CPU_RANGE,
#     )
#     values = await poll_from_slurm_exporter_jobs(request)
#     job_process_counts = [v for v in values if v.name == "job_process_count"]
#     assert len(job_process_counts) == 1
#     assert job_process_counts[0].value == 3  # deterministic under seed 90


# async def test_poll_from_slurm_exporter_jobs_metrics_filter(slurm_exporter_url):
#     request = make_request(
#         slurm_exporter_url=slurm_exporter_url,
#         slurm_job_id="100001",
#         cpuset=SLURM_EXPORTER_CPU_RANGE,
#         metrics={"job_mem_usage"},
#     )
#     values = await poll_from_slurm_exporter_jobs(request)
#     assert values
#     assert {v.name for v in values} == {"job_mem_usage"}
#     assert {v.device for v in values} == {"job"}


# async def test_poll_from_slurm_exporter_jobs_no_job_id(slurm_exporter_url):
#     request = make_request(slurm_exporter_url=slurm_exporter_url)
#     assert await poll_from_slurm_exporter_jobs(request) is None


# async def test_poll_from_slurm_exporter_jobs_unconfigured():
#     request = make_request(slurm_job_id="100001")
#     assert await poll_from_slurm_exporter_jobs(request) is None


# async def test_poll_from_slurm_exporter_jobs_unreachable():
#     request = make_request(
#         slurm_exporter_url=f"http://127.0.0.1:{free_port()}", slurm_job_id="100001"
#     )
#     assert await poll_from_slurm_exporter_jobs(request) is None
