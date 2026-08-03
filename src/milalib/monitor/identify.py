import asyncio
import re
import weakref

from prometheus_client.parser import text_string_to_metric_families

from ..utils import Runner

# This is where the list of CPUs allocated to the job lives
_CPUSET_PATH = "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_{job_id}/cpuset.cpus"


def parse_cpu_list(spec: str) -> list[int]:
    """Parse a cgroup cpuset spec like '32-35' or '2,3,5-9' into a sorted list
    of physical core ids."""
    cores = []
    for token in spec.strip().split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            cores.extend(range(int(lo), int(hi) + 1))
        else:
            cores.append(int(token))
    return sorted(set(cores))


async def gpumap_from_nvidia_smi(runner=Runner()):
    try:
        proc = await runner.exec(
            "nvidia-smi",
            "--query-gpu=uuid",
            "--format=csv,noheader",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
    except FileNotFoundError:
        return None

    uuids = {
        i: line.strip() for i, line in enumerate(stdout.decode().splitlines()) if line.strip()
    }
    if not uuids:
        return None
    return uuids


async def gpumap_from_dcgmi(runner=Runner()):
    """Map each physical DCGM GPU ID to its device UUID, or None if unavailable.

    ``dcgmi discovery -l`` prints a bordered table where the GPU ID only appears
    on the first line of each block and the UUID on a later line of the same
    block, so we carry the last ID seen forward:

        | 0      | Name: Quadro RTX 8000                        |
        |        | PCI Bus ID: 00000000:17:00.0                 |
        |        | Device UUID: GPU-4004a4af-1c64-...           |
    """
    try:
        proc = await runner.exec(
            "dcgmi",
            "discovery",
            "-l",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
    except FileNotFoundError:
        return None
    idmap = {}
    current_id = None
    for line in stdout.decode().splitlines():
        if m := re.match(r"^\|\s*(\d+)\s*\|", line):
            current_id = int(m.group(1))
        if (m := re.search(r"Device UUID:\s*(\S+)", line)) and current_id is not None:
            idmap[current_id] = m.group(1)
    if not idmap:
        return None
    return idmap


async def gpumap_from_dcgm_exporter(runner=Runner()):
    """Map each physical DCGM GPU ID to its device UUID, or None if unavailable.

    dcgm-exporter labels every per-GPU series it exposes on ``/metrics`` with
    both the DCGM GPU ID and the UUID, so any of them will do:

        DCGM_FI_DEV_SM_CLOCK{gpu="0",UUID="GPU-4004a4af-1c64-...",...} 300

    Like dcgmi itself, the exporter talks to nv-hostengine directly and so
    reports every GPU on the host, not just the ones allocated to us.
    """
    response = await runner.get("dcgm_exporter", "/metrics")
    if response is None:
        return None
    idmap = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            gpu_id = sample.labels.get("gpu", "")
            uuid = sample.labels.get("UUID", "")
            if gpu_id.isdigit() and uuid:
                idmap[int(gpu_id)] = uuid
    if not idmap:
        return None
    # Sample order follows the exporter's metric catalogue, not the GPU IDs
    return dict(sorted(idmap.items()))


_real_gpu_mapping_cache = weakref.WeakKeyDictionary()


async def real_gpu_mapping(runner=Runner()) -> dict[int, int]:
    """Return the physical DCGM entity IDs for the GPUs allocated to this process.

    nvidia-smi respects cgroup / CUDA_VISIBLE_DEVICES restrictions, so it sees
    only our GPUs. dcgmi discovery -l ignores restrictions and lists all physical
    GPUs. Match by UUID to get the right ID for dcgmi dmon -i.
    Returns an empty map if nvidia-smi or dcgmi is not available.

    Memoized per runner instance -- this is expected to be called on every poll
    cycle by callers that keep reusing the same runner, and the mapping does not
    change over a process's lifetime. Plain functools.lru_cache doesn't work here:
    it would cache the coroutine object itself rather than its result, and awaiting
    the same coroutine twice raises. A plain dict keyed by id(runner) doesn't work
    either: once a runner is garbage-collected, its id can be reused by an unrelated
    object, which would then get served someone else's stale mapping. A
    WeakKeyDictionary ties the cache entry's lifetime to the runner itself.
    """
    if runner in _real_gpu_mapping_cache:
        return _real_gpu_mapping_cache[runner]
    ours = await gpumap_from_nvidia_smi(runner)
    if not ours:
        return {}
    theirs = await gpumap_from_dcgmi(runner)
    if theirs is None:
        theirs = await gpumap_from_dcgm_exporter(runner)
    if not theirs:
        return {}
    physical = {uuid: gpu_id for gpu_id, uuid in theirs.items()}
    result = {i: physical[uuid] for i, uuid in ours.items() if uuid in physical}
    _real_gpu_mapping_cache[runner] = result
    return result


_real_cpu_mapping_cache = weakref.WeakKeyDictionary()


async def real_cpu_mapping(runner=Runner()) -> dict[int, int]:
    """Return the physical CPU core IDs allocated to this Slurm job, keyed by
    local index (0..N-1) -- the same numbering convention poll_system uses for
    cpu0, cpu1, ... -- so per-core job metrics reported by physical core id
    (e.g. slurm-job-exporter's slurm_job_core_usage_total{core="32"}) can be
    related back to that numbering, and cores that aren't ours filtered out.

    Returns an empty map if there's no Slurm job ($SLURM_JOB_ID unset) or the
    cgroup file can't be read.
    """
    if runner in _real_cpu_mapping_cache:
        return _real_cpu_mapping_cache[runner]

    job_id = runner.slurm_job_id()
    if not job_id:
        return {}

    try:
        contents = await runner.read(_CPUSET_PATH.format(job_id=job_id))
    except OSError:
        return {}

    cores = parse_cpu_list(contents)
    if not cores:
        return {}

    result = dict(enumerate(cores))
    _real_cpu_mapping_cache[runner] = result
    return result
