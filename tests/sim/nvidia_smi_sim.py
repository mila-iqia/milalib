"""Fake `nvidia-smi --query-gpu=... --format=csv[,noheader][,nounits]` for
testing code that shells out to the real CLI.

    SCRIPT --query-gpu=uuid --format=csv,noheader
    SCRIPT --query-gpu=index,uuid,name,memory.total --format=csv

UUIDs (and PCI bus IDs) come from fake_gpu_identity, the module
dcgmi_dmon_sim.py's `discovery -l` also uses -- for a given
$MILASIM_SEED   , GPU i reports the same UUID from both fake tools. See that
module's docstring for why.

Under a Slurm cgroup, the GPUs nvidia-smi can see get renumbered from 0, and
that local numbering doesn't necessarily match the GPU IDs dcgmi reports for
the same physical devices (dcgmi talks to nv-hostengine directly, bypassing
the cgroup). Set $SLURM_GPU_MAPPING to simulate that -- see fake_gpu_identity
docstring/visible_gpu_ids(). E.g. with SLURM_GPU_MAPPING=5,6, this script's
nvidia-smi index 0 reports the UUID/PCI bus ID that `dcgmi_dmon_sim.py
discovery -l` reports for GPU 5, and index 1 reports what it has for GPU 6
-- while `index` in the CSV output still prints 0/1 (nvidia-smi's own local
numbering, not the dcgmi ID).

Supported --query-gpu fields, their header text, and value formatting were
captured from a real `nvidia-smi` run and are reproduced exactly, including
quirks like temperature.gpu having no unit suffix on the value or a bracketed
unit in the header (unlike memory.*, utilization.*, and power.draw, which
have both):

    field                header                     value example
    -----                ------                     -------------
    index                index                      0
    uuid                 uuid                       GPU-....
    name                 name                       Quadro RTX 8000
    pci.bus_id           pci.bus_id                 00000000:14:00.0
    memory.total         memory.total [MiB]         46080 MiB
    memory.used          memory.used [MiB]          1 MiB
    memory.free          memory.free [MiB]          45539 MiB
    utilization.gpu      utilization.gpu [%]        0 %
    utilization.memory   utilization.memory [%]     0 %
    temperature.gpu      temperature.gpu            26
    power.draw           power.draw [W]             28.23 W

`--format=csv,nounits` strips the unit suffix from values (but not from
header text) -- also matches real nvidia-smi.

Real nvidia-smi has no flag for "how many fake GPUs" or "what RNG seed" --
those are test-only knobs, read from the same environment variables
dcgmi_dmon_sim.py uses, so a test can configure both fakes identically:

    MILASIM_NGPUS         number of fake GPUs to report (default: 1). Ignored
                          if $SLURM_GPU_MAPPING is set -- the mapping's
                          length determines the GPU count instead.
    MILASIM_SEED          RNG seed for reproducible output (default: unseeded)
    MILASIM_GPU_NAME      device name reported for `name` (default: "Quadro
                          RTX 8000", this host's GPU)
    MILASIM_GPU_MAPPING   comma-separated dcgmi GPU IDs behind nvidia-smi's
                          local index 0, 1, ... (default: unset, meaning
                          nvidia-smi index i == dcgmi GPU id i)
"""

import argparse
import random
import sys

from . import fake_gpu_identity

FIELD_HEADERS = {
    "index": "index",
    "uuid": "uuid",
    "name": "name",
    "pci.bus_id": "pci.bus_id",
    "memory.total": "memory.total [MiB]",
    "memory.used": "memory.used [MiB]",
    "memory.free": "memory.free [MiB]",
    "utilization.gpu": "utilization.gpu [%]",
    "utilization.memory": "utilization.memory [%]",
    "temperature.gpu": "temperature.gpu",
    "power.draw": "power.draw [W]",
}
UNIT_SUFFIXES = {
    "memory.total": "MiB",
    "memory.used": "MiB",
    "memory.free": "MiB",
    "utilization.gpu": "%",
    "utilization.memory": "%",
    "power.draw": "W",
}


class FakeGpuSnapshot:
    """One-shot fake telemetry for a single `nvidia-smi` query -- unlike
    dcgmi_dmon_sim.FakeGpu there's no polling loop to random-walk, so values
    are just drawn fresh in plausible ranges each time the script runs."""

    def __init__(self, index, dcgmi_id, rng, gpu_name, seed, fb_total_mb=46080):
        # `index` is nvidia-smi's own (possibly cgroup-renumbered) index,
        # reported verbatim as the `index` field. `dcgmi_id` is the
        # underlying dcgmi GPU ID for this physical device -- identity
        # (UUID, PCI bus ID) is keyed on that, not on `index`, so it agrees
        # with dcgmi_dmon_sim.py's `discovery -l` for the same device even
        # when $SLURM_GPU_MAPPING makes the two numbering schemes diverge.
        self.index = index
        self.gpu_name = gpu_name
        self.uuid = fake_gpu_identity.gpu_uuid(dcgmi_id, seed)
        self.pci_bus_id = fake_gpu_identity.gpu_pci_bus_id(dcgmi_id, seed)
        self.mem_total_mb = fb_total_mb
        self.mem_used_mb = rng.uniform(0, fb_total_mb * 0.4)
        self.util_gpu = rng.uniform(0, 100)
        self.util_mem = rng.uniform(0, 100)
        self.temp_gpu = rng.uniform(28, 85)
        self.power_draw = rng.uniform(20, 280)

    def value(self, field):
        if field == "index":
            return str(self.index)
        if field == "uuid":
            return self.uuid
        if field == "name":
            return self.gpu_name
        if field == "pci.bus_id":
            return self.pci_bus_id
        if field == "memory.total":
            return f"{self.mem_total_mb:.0f}"
        if field == "memory.used":
            return f"{self.mem_used_mb:.0f}"
        if field == "memory.free":
            return f"{self.mem_total_mb - self.mem_used_mb:.0f}"
        if field == "utilization.gpu":
            return f"{self.util_gpu:.0f}"
        if field == "utilization.memory":
            return f"{self.util_mem:.0f}"
        if field == "temperature.gpu":
            return f"{self.temp_gpu:.0f}"
        if field == "power.draw":
            return f"{self.power_draw:.2f}"
        raise ValueError(f"unsupported --query-gpu field: {field}")


def parse_query_gpu(spec):
    fields = [token.strip() for token in spec.split(",") if token.strip()]
    if not fields:
        raise ValueError("no fields parsed from --query-gpu")
    for field in fields:
        if field not in FIELD_HEADERS:
            raise ValueError(
                f"unsupported --query-gpu field: {field!r} "
                f"(supported: {', '.join(sorted(FIELD_HEADERS))})"
            )
    return fields


def parse_format(spec):
    modifiers = [token.strip() for token in spec.split(",") if token.strip()]
    if not modifiers or modifiers[0] != "csv":
        raise ValueError("this fake nvidia-smi only supports --format=csv[,noheader][,nounits]")
    noheader = "noheader" in modifiers[1:]
    nounits = "nounits" in modifiers[1:]
    known = {"noheader", "nounits"}
    unknown = [m for m in modifiers[1:] if m not in known]
    if unknown:
        raise ValueError(f"unsupported --format modifier(s): {', '.join(unknown)}")
    return noheader, nounits


def format_row(values):
    return ", ".join(values)


def run(fields, noheader, nounits, dcgmi_ids, gpu_name, seed=None, out=sys.stdout):
    rng = random.Random(seed)
    snapshots = [
        FakeGpuSnapshot(index, dcgmi_id, rng, gpu_name, seed)
        for index, dcgmi_id in enumerate(dcgmi_ids)
    ]

    if not noheader:
        print(format_row(FIELD_HEADERS[f] for f in fields), file=out)

    for snap in snapshots:
        values = []
        for field in fields:
            value = snap.value(field)
            unit = UNIT_SUFFIXES.get(field)
            if unit and not nounits:
                value = f"{value} {unit}"
            values.append(value)
        print(format_row(values), file=out)
    out.flush()


def build_arg_parser():
    parser = argparse.ArgumentParser(
        prog="nvidia-smi",
        description="Fake nvidia-smi --query-gpu: emits synthetic GPU info as CSV for testing.",
    )
    parser.add_argument(
        "--query-gpu",
        dest="query_gpu",
        required=True,
        help=f"Comma-separated fields to report. Supported: {', '.join(sorted(FIELD_HEADERS))}",
    )
    parser.add_argument(
        "--format",
        dest="format_spec",
        required=True,
        help="csv[,noheader][,nounits] -- this fake only supports the csv format",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        fields = parse_query_gpu(args.query_gpu)
        noheader, nounits = parse_format(args.format_spec)
        dcgmi_ids = fake_gpu_identity.visible_gpu_ids()
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    run(
        fields,
        noheader,
        nounits,
        dcgmi_ids,
        fake_gpu_identity.gpu_name(),
        seed=fake_gpu_identity.seed_value(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
