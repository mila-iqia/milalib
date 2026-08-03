import re

from milalib.monitor.identify import (
    gpumap_from_dcgmi,
    gpumap_from_dcgmi_exporter,
    gpumap_from_nvidia_smi,
    real_gpu_mapping,
)

from ..common import free_port, make_runner

# GPU-4004a4af-1c64-f496-9705-5da3521678c2
UUID_RE = re.compile(r"^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")


def check_gpumap(gpumap, expected_ids):
    """A gpumap must be {GPU id: UUID}: the expected ids, mapped to distinct
    well-formed UUIDs."""
    assert isinstance(gpumap, dict)
    assert list(gpumap) == list(expected_ids)
    assert all(isinstance(gpu_id, int) for gpu_id in gpumap)
    unmatched = [uuid for uuid in gpumap.values() if not UUID_RE.match(uuid)]
    assert unmatched == []
    assert len(set(gpumap.values())) == len(gpumap)


async def test_gpumap_from_nvidia_smi():
    # nvidia-smi numbers what it can see from 0, so all 4 GPUs are 0..3
    gpumap = await gpumap_from_nvidia_smi(make_runner(ngpus=4))
    check_gpumap(gpumap, range(4))


async def test_gpumap_from_nvidia_smi_restricted():
    # Only 3 of the 8 GPUs are ours, and nvidia-smi renumbers them 0..2 --
    # the physical ids 5/0/3 must not leak into the keys
    gpumap = await gpumap_from_nvidia_smi(make_runner(mapping=[5, 0, 3]))
    check_gpumap(gpumap, range(3))


async def test_gpumap_from_nvidia_smi_missing():
    assert await gpumap_from_nvidia_smi(make_runner(nvidia_exists=False)) is None


async def test_gpumap_from_nvidia_smi_nogpus():
    assert await gpumap_from_nvidia_smi(make_runner(ngpus=0)) is None


async def test_gpumap_from_dcgmi():
    gpumap = await gpumap_from_dcgmi(make_runner(ngpus=4))
    check_gpumap(gpumap, range(4))


async def test_gpumap_from_dcgmi_ignores_restrictions():
    # dcgmi bypasses the cgroup: all 8 physical GPUs, even though only 3 are ours
    gpumap = await gpumap_from_dcgmi(make_runner(ngpus=8, mapping=[5, 0, 3]))
    check_gpumap(gpumap, range(8))


async def test_gpumap_from_dcgmi_missing():
    assert await gpumap_from_dcgmi(make_runner(dcgmi_exists=False)) is None


async def test_gpumap_from_dcgmi_nogpus():
    # The table is there, but it has no GPU rows
    assert await gpumap_from_dcgmi(make_runner(ngpus=0)) is None


async def test_gpumap_from_dcgmi_exporter(exporter_url):
    gpumap = await gpumap_from_dcgmi_exporter(make_runner(exporter_url=exporter_url))
    check_gpumap(gpumap, range(8))


async def test_gpumap_from_dcgmi_exporter_ignores_restrictions(exporter_url):
    # Like dcgmi, the exporter reports all 8 physical GPUs, not just our 3
    runner = make_runner(exporter_url=exporter_url, mapping=[5, 0, 3])
    check_gpumap(await gpumap_from_dcgmi_exporter(runner), range(8))


async def test_gpumap_from_dcgmi_exporter_unconfigured():
    # No exporter in the urlmap at all
    assert await gpumap_from_dcgmi_exporter(make_runner()) is None


async def test_gpumap_from_dcgmi_exporter_unreachable():
    runner = make_runner(exporter_url=f"http://127.0.0.1:{free_port()}")
    assert await gpumap_from_dcgmi_exporter(runner) is None


async def test_gpumap_from_dcgmi_exporter_agrees_with_dcgmi(exporter_url):
    # Both report physical DCGM ids, so the two maps must be identical
    runner = make_runner(exporter_url=exporter_url)
    assert await gpumap_from_dcgmi_exporter(runner) == await gpumap_from_dcgmi(runner)


async def test_gpumaps_agree_on_uuids():
    # The two tools report the same UUID for the same physical GPU -- that
    # agreement is what real_gpu_mapping joins on
    mapping = [5, 0, 3]
    runner = make_runner(ngpus=8, mapping=mapping)
    ours = await gpumap_from_nvidia_smi(runner)
    theirs = await gpumap_from_dcgmi(runner)
    assert [ours[i] for i in range(len(mapping))] == [theirs[gpu_id] for gpu_id in mapping]


async def test_mapping():
    runner = make_runner(mapping=[2, 3])
    assert await real_gpu_mapping(runner=runner) == {0: 2, 1: 3}


async def test_weird_order():
    runner = make_runner(mapping=[5, 0, 3])
    assert await real_gpu_mapping(runner=runner) == {0: 5, 1: 0, 2: 3}


async def test_nogpus():
    runner = make_runner(ngpus=0)
    assert await real_gpu_mapping(runner=runner) == {}


async def test_all_gpus_available():
    n = 4
    runner = make_runner(ngpus=n)
    assert await real_gpu_mapping(runner=runner) == {i: i for i in range(n)}


async def test_no_nvidia_smi():
    runner = make_runner(nvidia_exists=False, mapping=[2, 3])
    assert await real_gpu_mapping(runner=runner) == {}


async def test_no_dcgmi(exporter_url):
    # Can fallback to exporter
    runner = make_runner(dcgmi_exists=False, exporter_url=exporter_url, mapping=[2, 3])
    assert await real_gpu_mapping(runner=runner) == {0: 2, 1: 3}
