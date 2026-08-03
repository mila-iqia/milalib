import asyncio
import re

from ..utils import Runner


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


async def real_gpu_mapping(runner=Runner()) -> dict[int, int]:
    """Return the physical DCGM entity IDs for the GPUs allocated to this process.

    nvidia-smi respects cgroup / CUDA_VISIBLE_DEVICES restrictions, so it sees
    only our GPUs. dcgmi discovery -l ignores restrictions and lists all physical
    GPUs. Match by UUID to get the right ID for dcgmi dmon -i.
    Returns an empty map if nvidia-smi or dcgmi is not available.
    """
    ours = await gpumap_from_nvidia_smi(runner)
    if not ours:
        return {}
    theirs = await gpumap_from_dcgmi(runner)
    if not theirs:
        return {}
    physical = {uuid: gpu_id for gpu_id, uuid in theirs.items()}
    return {i: physical[uuid] for i, uuid in ours.items() if uuid in physical}
