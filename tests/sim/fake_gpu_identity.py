"""Shared fake-GPU identity for this directory's dcgmi/nvidia-smi simulators.

Both `dcgmi_dmon_sim.py discovery -l` and `nvidia_smi_sim.py` need to report
a UUID (and PCI bus ID) for "GPU i" under a given $MILASIM_SEED, and they
need to agree: a test that cross-references the UUID one tool printed for
GPU 3 against what the other tool prints for GPU 3 should see the same
string. That's what this module guarantees.

Each (seed, gpu index, attribute) triple gets its own independent RNG seeded
by a stable combination of the three -- not one shared RNG advanced
sequentially across GPUs/attributes -- so e.g. asking only for GPU 3's UUID
gives the same result regardless of whether something else already asked for
GPU 0..2's PCI bus IDs first. That would NOT be true with a single shared
`random.Random(seed)` object threaded through every draw.

This module also models a real-world subtlety: under a Slurm cgroup, the
GPUs `nvidia-smi` can see get renumbered from 0, and that local numbering
does not necessarily match the GPU IDs `dcgmi` (which talks to nv-hostengine
directly, bypassing the cgroup) reports for the same physical devices. Set
$MILASIM_GPU_MAPPING to a comma-separated list of dcgmi GPU IDs, in the order
nvidia-smi's own index enumerates them, to simulate that -- see
`visible_gpu_ids()`. dcgmi_dmon_sim.py ignores this mapping entirely (both
its `discovery -l` and `dmon` always use the real, unmapped dcgmi IDs);
only nvidia_smi_sim.py consults it.

exporter_sim.py (dcgm-exporter) also reports a UUID per GPU (in its
Prometheus label set) and uses these same generators, keyed by its own
`--seed`/`--num-gpus` flags rather than the MILASIM_* env vars -- pass
matching values (e.g. `--seed 1 --num-gpus 8` alongside
`MILASIM_SEED=1 MILASIM_NGPUS=8`) to get matching UUIDs there too.
Seeds are hashed via sha256 rather than used directly, so an int seed and
the equal-valued string of digits (e.g. `1` vs `"1"` -- relevant since
argparse hands exporter_sim's --seed to us as a string) produce the same
result. prometheus_sim.py has no GPU/UUID concept (it simulates
`slurm_job_*` metrics keyed by job ID, not per-GPU dcgm-exporter series), so
there's nothing for it to stay consistent with here.
"""

import hashlib
import os
import random

DEFAULT_GPU_NAME = "Quadro RTX 8000"

_HEX_DIGITS = "0123456789abcdef"


def env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not an integer")


def num_gpus(default=1):
    return env_int("MILASIM_NGPUS", default)


def seed_value():
    return env_int("MILASIM_SEED", None)


def gpu_name():
    return os.environ.get("MILASIM_GPU_NAME") or DEFAULT_GPU_NAME


def gpu_mapping():
    """Parse $MILASIM_GPU_MAPPING into a list of dcgmi GPU IDs, in the order
    nvidia-smi's own (cgroup-local) index enumerates them -- so nvidia-smi
    index i corresponds to dcgmi GPU ID mapping[i]. None if unset, meaning
    nvidia-smi sees the same IDs dcgmi does (no cgroup remapping)."""
    raw = os.environ.get("MILASIM_GPU_MAPPING")
    if raw is None or raw == "":
        return None
    ids = [token.strip() for token in raw.split(",") if token.strip()]
    if not ids:
        raise ValueError(f"MILASIM_GPU_MAPPING={raw!r} is not a comma-separated list of integers")
    try:
        return [int(token) for token in ids]
    except ValueError:
        raise ValueError(f"MILASIM_GPU_MAPPING={raw!r} is not a comma-separated list of integers")


def visible_gpu_ids():
    """dcgmi GPU IDs visible to nvidia-smi, indexed by nvidia-smi's own
    (cgroup-local) index -- i.e. visible_gpu_ids()[i] is the dcgmi ID behind
    nvidia-smi index i."""
    mapping = gpu_mapping()
    if mapping is not None:
        return mapping
    return list(range(num_gpus()))


def _attr_seed(seed, index, attr):
    if seed is None:
        return None
    digest = hashlib.sha256(f"{seed}:{index}:{attr}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _random_hex(rng, length):
    return "".join(rng.choice(_HEX_DIGITS) for _ in range(length))


def gpu_uuid(index, seed=None):
    rng = random.Random(_attr_seed(seed, index, "uuid"))
    groups = [8, 4, 4, 4, 12]
    return "GPU-" + "-".join(_random_hex(rng, g) for g in groups)


def gpu_pci_bus_id(index, seed=None):
    rng = random.Random(_attr_seed(seed, index, "pci_bus_id"))
    bus = (0x14 + index * 0x11 + rng.randint(0, 3)) & 0xFF
    return f"00000000:{bus:02X}:00.0"
