#!/usr/bin/env python3
"""Fake `dcgmi` for testing code that shells out to the real CLI.

Supports the two subcommands that matter for polling GPU telemetry:

    SCRIPT dmon ...        streams field values, one row per GPU per interval
    SCRIPT discovery -l    lists the (fake) GPUs on the host

`dcgmi dmon` polls a set of DCGM field IDs for one or more GPUs and streams
column-formatted rows to stdout: a field-name header line, a units header
line, then repeating rows, e.g.:

    #Entity         POWER             TMPTR        SMCLK        MMCLK
    ID               W                 C
    GPU 0           87.300            62           1350         6800
    GPU 1           45.100            51           810          4513

`dcgmi discovery -l` prints a bordered ASCII table of GPU ID / name / PCI bus
ID / UUID, followed by (empty, on any host without NVSwitches/ConnectX/Grace
CPUs) NvSwitch, ConnectX, and CPU tables.

Column widths, short names, field IDs, and box-drawing layout below were
captured from a real `dcgmi dmon` / `dcgmi discovery -l` run (DCGM 3.x) on an
8x Quadro RTX 8000 host -- they are not derived from a formula, some fields
(e.g. MMTMP vs TMPTR) just use different widths in the real tool. If the
library under test parses this output with a strict format tied to a
different DCGM version, diff this against a real capture and adjust
FIELD_SPECS / the discovery box widths below.

Real dcgmi has no flags for "how many fake GPUs" or "what RNG seed" --
those are test-only knobs, so they're read from environment variables
instead of adding CLI flags real dcgmi doesn't have:

    MILASIM_NGPUS         number of fake GPUs to simulate when -i is not
                          given to `dmon` (default: 1). `discovery -l` always
                          uses this count -- real discovery -l takes no GPU
                          selection flags.
    MILASIM_SEED          RNG seed for reproducible output (default: unseeded)
    MILASIM_GPU_NAME      device name reported by `discovery -l`
                          (default: "Quadro RTX 8000", this host's GPU)
"""

import argparse
import random
import sys
import time

from . import fake_gpu_identity

# DCGM field ID -> spec for `dmon`. `width` is the exact column width real
# dcgmi uses for that field (see module docstring -- not a formula, just
# captured behavior); "fmt" is "int" (no decimals) or "float3" (%.3f, used
# for the ratio-valued profiling fields).
FIELD_SPECS = {
    100: {"name": "SMCLK", "unit": "", "width": 13, "key": "sm_clock", "fmt": "int"},
    101: {"name": "MMCLK", "unit": "", "width": 13, "key": "mem_clock", "fmt": "int"},
    # Note the inconsistent leading space in some unit strings below (" C",
    # " W") vs none ("C") -- that's a literal quirk of real dcgmi's field
    # metadata table, not a typo; captured directly from a real run.
    140: {"name": "MMTMP", "unit": "C", "width": 18, "key": "mem_temp", "fmt": "int"},
    150: {"name": "TMPTR", "unit": " C", "width": 13, "key": "gpu_temp", "fmt": "int"},
    155: {"name": "POWER", "unit": " W", "width": 18, "key": "power", "fmt": "float3"},
    203: {"name": "GPUTL", "unit": "", "width": 18, "key": "gpu_util", "fmt": "int"},
    204: {"name": "MCUTL", "unit": "", "width": 18, "key": "mem_util", "fmt": "int"},
    250: {"name": "FBTTL", "unit": "", "width": 18, "key": "fb_total", "fmt": "int"},
    251: {"name": "FBFRE", "unit": "", "width": 18, "key": "fb_free", "fmt": "int"},
    252: {"name": "FBUSD", "unit": "", "width": 18, "key": "fb_used", "fmt": "int"},
    # DCGM_FI_PROF_* -- require the profiling module, Volta+ GPUs on real hw.
    1001: {
        "name": "GRACT",
        "unit": "",
        "width": 13,
        "key": "gr_engine_active",
        "fmt": "float3",
    },
    1002: {
        "name": "SMACT",
        "unit": "",
        "width": 13,
        "key": "sm_active",
        "fmt": "float3",
    },
    1003: {
        "name": "SMOCC",
        "unit": "",
        "width": 13,
        "key": "sm_occupancy",
        "fmt": "float3",
    },
    1004: {
        "name": "TENSO",
        "unit": "",
        "width": 13,
        "key": "tensor_active",
        "fmt": "float3",
    },
    1005: {
        "name": "DRAMA",
        "unit": "",
        "width": 13,
        "key": "dram_active",
        "fmt": "float3",
    },
    1006: {
        "name": "FP64A",
        "unit": "",
        "width": 13,
        "key": "fp64_active",
        "fmt": "float3",
    },
    1007: {
        "name": "FP32A",
        "unit": "",
        "width": 13,
        "key": "fp32_active",
        "fmt": "float3",
    },
    1008: {
        "name": "FP16A",
        "unit": "",
        "width": 13,
        "key": "fp16_active",
        "fmt": "float3",
    },
    1009: {
        "name": "PCITX",
        "unit": "",
        "width": 28,
        "key": "pcie_tx_bytes",
        "fmt": "int",
    },
    1010: {
        "name": "PCIRX",
        "unit": "",
        "width": 28,
        "key": "pcie_rx_bytes",
        "fmt": "int",
    },
    1011: {
        "name": "NVLTX",
        "unit": "",
        "width": 28,
        "key": "nvlink_tx_bytes",
        "fmt": "int",
    },
    1012: {
        "name": "NVLRX",
        "unit": "",
        "width": 28,
        "key": "nvlink_rx_bytes",
        "fmt": "int",
    },
}
SHORT_NAME_TO_ID = {spec["name"]: fid for fid, spec in FIELD_SPECS.items()}

DEFAULT_FIELD_IDS = [155, 150, 140, 100, 101, 203, 204, 250, 251, 252]

ENTITY_WIDTH = 16


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


class FakeGpu:
    """Holds slowly-drifting fake telemetry for one GPU."""

    def __init__(self, gpu_id, rng, fb_total_mb=16384):
        self.gpu_id = gpu_id
        self.rng = rng
        self.fb_total_mb = fb_total_mb

        self.power = rng.uniform(30, 120)
        self.gpu_temp = rng.uniform(35, 55)
        self.mem_temp = rng.uniform(35, 55)
        self.sm_clock = rng.choice([300, 810, 1350, 1500, 1980])
        self.mem_clock = rng.choice([405, 810, 5000, 6800, 9501])
        self.gpu_util = rng.uniform(0, 30)
        self.mem_util = rng.uniform(0, 30)
        self.fb_used_mb = rng.uniform(500, fb_total_mb * 0.3)

        # Per-GPU ratios that turn plain gpu_util into DCGM_FI_PROF_* values,
        # mirroring the approach exporter_sim.py uses for the same fields so
        # the two sims stay internally consistent with each other.
        self.sm_active_ratio = rng.uniform(0.5, 0.9)
        self.sm_occupancy_ratio = rng.uniform(0.05, 0.3)
        self.dram_active_ratio = rng.uniform(0.1, 0.5)
        self.uses_tensor = rng.random() < 0.5
        self.tensor_ratio = rng.uniform(0.1, 0.6) if self.uses_tensor else 0.0
        self.uses_fp64 = rng.random() < 0.15
        self.fp64_ratio = rng.uniform(0.05, 0.2) if self.uses_fp64 else 0.0
        self.fp32_ratio = rng.uniform(0.2, 0.8)
        self.fp16_ratio = self.tensor_ratio * rng.uniform(0.5, 1.0)
        self.pcie_tx_scale = rng.uniform(2e8, 4e9)
        self.pcie_rx_scale = rng.uniform(2e8, 4e9)

        self.gr_engine_active = 0.0
        self.sm_active = 0.0
        self.sm_occupancy = 0.0
        self.tensor_active = 0.0
        self.dram_active = 0.0
        self.fp64_active = 0.0
        self.fp32_active = 0.0
        self.fp16_active = 0.0
        self.pcie_tx_bytes = 0.0
        self.pcie_rx_bytes = 0.0
        # No NvSwitch on the reference host this sim was captured from.
        self.nvlink_tx_bytes = 0
        self.nvlink_rx_bytes = 0

    def _walk(self, value, step, lo, hi):
        return _clamp(value + self.rng.uniform(-step, step), lo, hi)

    def _jitter(self, amount):
        return self.rng.uniform(-amount, amount)

    def step(self):
        self.gpu_util = self._walk(self.gpu_util, 15, 0, 100)
        self.mem_util = self._walk(self.mem_util, 10, 0, 100)
        # power and temps track utilization loosely, plus their own jitter
        target_power = 20 + self.gpu_util * 2.8
        self.power = self._walk((self.power + target_power) / 2, 8, 15, 300)
        target_temp = 30 + self.gpu_util * 0.5
        self.gpu_temp = self._walk((self.gpu_temp + target_temp) / 2, 3, 25, 90)
        self.mem_temp = self._walk((self.mem_temp + target_temp) / 2, 3, 25, 95)
        self.fb_used_mb = self._walk(self.fb_used_mb, self.fb_total_mb * 0.05, 0, self.fb_total_mb)
        if self.rng.random() < 0.05:
            self.sm_clock = self.rng.choice([300, 810, 1350, 1500, 1980])
        if self.rng.random() < 0.05:
            self.mem_clock = self.rng.choice([405, 810, 5000, 6800, 9501])

        act = self.gpu_util / 100
        self.gr_engine_active = _clamp(act * 0.9 + self._jitter(0.02), 0, 1)
        self.sm_active = _clamp(act * self.sm_active_ratio + self._jitter(0.02), 0, 1)
        self.sm_occupancy = _clamp(act * self.sm_occupancy_ratio + self._jitter(0.01), 0, 1)
        self.tensor_active = _clamp(act * self.tensor_ratio, 0, 1) if self.uses_tensor else 0.0
        self.dram_active = _clamp(act * self.dram_active_ratio + self._jitter(0.01), 0, 1)
        self.fp64_active = _clamp(act * self.fp64_ratio, 0, 1) if self.uses_fp64 else 0.0
        self.fp32_active = _clamp(act * self.fp32_ratio + self._jitter(0.005), 0, 1)
        self.fp16_active = _clamp(act * self.fp16_ratio, 0, 1) if self.uses_tensor else 0.0
        self.pcie_tx_bytes = max(0.0, act * self.pcie_tx_scale * (0.7 + 0.3 * self.rng.random()))
        self.pcie_rx_bytes = max(0.0, act * self.pcie_rx_scale * (0.7 + 0.3 * self.rng.random()))

    def raw_value_for(self, key):
        if key == "fb_free":
            return self.fb_total_mb - self.fb_used_mb
        if key == "fb_used":
            return self.fb_used_mb
        if key == "fb_total":
            return self.fb_total_mb
        if hasattr(self, key):
            return getattr(self, key)
        raise ValueError(f"unknown field key: {key}")


def format_value(raw, fmt):
    if fmt == "int":
        return f"{raw:.0f}"
    if fmt == "float3":
        return f"{raw:.3f}"
    raise ValueError(f"unknown format kind: {fmt}")


def parse_field_ids(spec):
    """Parse a -e argument: comma-separated numeric DCGM field IDs or
    the short names used in dmon headers (e.g. "PWR,GTEMP")."""
    ids = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if token.isdigit():
            field_id = int(token)
            if field_id not in FIELD_SPECS:
                raise ValueError(f"unsupported field id: {field_id}")
            ids.append(field_id)
        else:
            name = token.upper()
            if name not in SHORT_NAME_TO_ID:
                raise ValueError(f"unsupported field name: {token}")
            ids.append(SHORT_NAME_TO_ID[name])
    if not ids:
        raise ValueError("no field ids parsed from -e")
    return ids


def parse_gpu_ids(spec, default_count):
    if spec is None:
        return list(range(default_count))
    return [int(token.strip()) for token in spec.split(",") if token.strip()]


def format_header(field_ids):
    names_line = "#Entity".ljust(ENTITY_WIDTH)
    units_line = "ID".ljust(ENTITY_WIDTH)
    for fid in field_ids:
        spec = FIELD_SPECS[fid]
        names_line += spec["name"].ljust(spec["width"])
        units_line += spec["unit"].ljust(spec["width"])
    return names_line, units_line


def format_row(gpu, field_ids):
    line = f"GPU {gpu.gpu_id}".ljust(ENTITY_WIDTH)
    for fid in field_ids:
        spec = FIELD_SPECS[fid]
        raw = gpu.raw_value_for(spec["key"])
        line += format_value(raw, spec["fmt"]).ljust(spec["width"])
    return line


def run_dmon(field_ids, gpu_ids, delay_ms, count, seed=None, out=sys.stdout):
    rng = random.Random(seed)
    gpus = [FakeGpu(gpu_id, rng) for gpu_id in gpu_ids]

    for line in format_header(field_ids):
        print(line, file=out)
    out.flush()

    iterations = 0
    try:
        while count is None or iterations < count:
            for gpu in gpus:
                gpu.step()
                print(format_row(gpu, field_ids), file=out)
            out.flush()
            iterations += 1
            if count is None or iterations < count:
                time.sleep(delay_ms / 1000)
    except KeyboardInterrupt:
        pass


def build_dmon_arg_parser():
    parser = argparse.ArgumentParser(
        prog="dcgmi dmon",
        description="Fake dcgmi dmon: emits synthetic GPU telemetry rows for testing.",
    )
    parser.add_argument(
        "-e",
        "--field-ids",
        dest="field_ids",
        default=None,
        help=(
            "Comma-separated DCGM field IDs or short names to monitor "
            f"(default: {','.join(str(i) for i in DEFAULT_FIELD_IDS)}). "
            f"Supported: {', '.join(sorted(SHORT_NAME_TO_ID))}"
        ),
    )
    parser.add_argument(
        "-i",
        "--gpu-ids",
        dest="gpu_ids",
        default=None,
        help=(
            "Comma-separated GPU ids to simulate (default: derived from "
            "$MILASIM_NGPUS   , itself defaulting to 1)"
        ),
    )
    parser.add_argument(
        "-d",
        "--delay",
        dest="delay_ms",
        type=int,
        default=1000,
        help="Polling interval in milliseconds (default: 1000, like real dcgmi dmon)",
    )
    parser.add_argument(
        "-c",
        "--count",
        dest="count",
        type=int,
        default=None,
        help="Number of polling iterations to emit before exiting (default: run until Ctrl+C)",
    )
    return parser


def main_dmon(argv):
    parser = build_dmon_arg_parser()
    args = parser.parse_args(argv)

    try:
        field_ids = parse_field_ids(args.field_ids) if args.field_ids else DEFAULT_FIELD_IDS
        gpu_ids = parse_gpu_ids(args.gpu_ids, fake_gpu_identity.num_gpus())
        seed = fake_gpu_identity.seed_value()
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    run_dmon(field_ids, gpu_ids, args.delay_ms, args.count, seed=seed)
    return 0


# ---------------------------------------------------------------------------
# discovery -l
#
# UUIDs and PCI bus IDs come from fake_gpu_identity so they agree with
# whatever nvidia_smi_sim.py reports for the same GPU index under the same
# $MILASIM_SEED    -- see that module's docstring for why a shared, per-GPU
# RNG is used instead of one RNG threaded sequentially through all GPUs.
# ---------------------------------------------------------------------------


def _cell(text, width):
    return (" " + text).ljust(width)


def _border(*widths):
    return "+" + "+".join("-" * w for w in widths) + "+"


def _table_lines(header_text, col_widths, row_blocks):
    """row_blocks: list of lists-of-lines, one list per entry (e.g. the
    3 "Name:"/"PCI Bus ID:"/"Device UUID:" lines for one GPU)."""
    border = _border(*col_widths)
    lines = [border, header_text, border]
    if not row_blocks:
        lines.append(border)
    else:
        for block in row_blocks:
            lines.extend(block)
            lines.append(border)
    return lines


def run_discovery(gpu_ids, gpu_name, seed=None, out=sys.stdout):
    print(f"{len(gpu_ids)} GPUs found (Active).", file=out)
    gpu_widths = (8, 70)
    gpu_header = (
        "|"
        + _cell("GPU ID", gpu_widths[0])
        + "|"
        + _cell("Device Information", gpu_widths[1])
        + "|"
    )
    gpu_blocks = []
    for gpu_id in gpu_ids:
        pci_bus_id = fake_gpu_identity.gpu_pci_bus_id(gpu_id, seed)
        uuid = fake_gpu_identity.gpu_uuid(gpu_id, seed)
        gpu_blocks.append(
            [
                "|"
                + _cell(str(gpu_id), gpu_widths[0])
                + "|"
                + _cell(f"Name: {gpu_name}", gpu_widths[1])
                + "|",
                "|"
                + _cell("", gpu_widths[0])
                + "|"
                + _cell(f"PCI Bus ID: {pci_bus_id}", gpu_widths[1])
                + "|",
                "|"
                + _cell("", gpu_widths[0])
                + "|"
                + _cell(f"Device UUID: {uuid}", gpu_widths[1])
                + "|",
            ]
        )
    for line in _table_lines(gpu_header, gpu_widths, gpu_blocks):
        print(line, file=out)

    print("0 NvSwitches found.", file=out)
    switch_widths = (11,)
    switch_header = "|" + _cell("Switch ID", switch_widths[0]) + "|"
    for line in _table_lines(switch_header, switch_widths, []):
        print(line, file=out)

    print("0 ConnectX found.", file=out)
    cx_widths = (10,)
    cx_header = "|" + _cell("ConnectX", cx_widths[0]) + "|"
    for line in _table_lines(cx_header, cx_widths, []):
        print(line, file=out)

    print("0 CPUs found.", file=out)
    cpu_widths = (8, 70)
    cpu_header = (
        "|"
        + _cell("CPU ID", cpu_widths[0])
        + "|"
        + _cell("Device Information", cpu_widths[1])
        + "|"
    )
    for line in _table_lines(cpu_header, cpu_widths, []):
        print(line, file=out)

    out.flush()


def build_discovery_arg_parser():
    parser = argparse.ArgumentParser(
        prog="dcgmi discovery",
        description="Fake dcgmi discovery: lists synthetic GPUs for testing.",
    )
    parser.add_argument(
        "-l",
        "--list",
        dest="list_gpus",
        action="store_true",
        help="List GPUs discovered on the host (the only mode this fake supports).",
    )
    return parser


def main_discovery(argv):
    parser = build_discovery_arg_parser()
    args = parser.parse_args(argv)

    if not args.list_gpus:
        parser.error("this fake dcgmi only supports 'discovery -l'")
        return 2

    gpu_ids = list(range(fake_gpu_identity.num_gpus()))
    seed = fake_gpu_identity.seed_value()
    gpu_name = fake_gpu_identity.gpu_name()

    run_discovery(gpu_ids, gpu_name, seed=seed)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("dmon", "discovery"):
        sys.stderr.write(
            "usage: dcgmi {dmon,discovery} ...\n"
            "This fake only implements the 'dmon' and 'discovery' subcommands.\n"
        )
        return 2

    subcommand, rest = argv[0], argv[1:]
    if subcommand == "dmon":
        return main_dmon(rest)
    return main_discovery(rest)


if __name__ == "__main__":
    sys.exit(main())
