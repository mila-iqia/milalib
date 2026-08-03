import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from .common import MILASIM_NGPUS, MILASIM_SEED, SLURM_EXPORTER_CPU_RANGE, free_port

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def exporter_url():
    """Run tests/sim/exporter_sim.py and yield the base URL it serves.

    Seed and GPU count match the ones make_runner passes to the CLI simulators,
    so the UUIDs the exporter reports for GPU i agree with theirs.
    """
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.sim.exporter_sim",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--seed",
            MILASIM_SEED,
            "--num-gpus",
            MILASIM_NGPUS,
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"exporter_sim exited with code {proc.returncode}")
            try:
                urllib.request.urlopen(f"{url}/metrics", timeout=1).read()
                break
            except (urllib.error.URLError, OSError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="session")
def slurm_exporter_url():
    """Run tests/sim/slurm_exporter_sim.py and yield the base URL it serves."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.sim.slurm_exporter_sim",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--seed",
            MILASIM_SEED,
        ],
        cwd=ROOT,
        env={**os.environ, "MILASIM_CPU_MAPPING": SLURM_EXPORTER_CPU_RANGE},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"slurm_exporter_sim exited with code {proc.returncode}")
            try:
                urllib.request.urlopen(f"{url}/metrics", timeout=1).read()
                break
            except (urllib.error.URLError, OSError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="session")
def prometheus_url():
    """Run tests/sim/prometheus_sim.py and yield the base URL it serves."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.sim.prometheus_sim",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--seed",
            MILASIM_SEED,
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"prometheus_sim exited with code {proc.returncode}")
            try:
                urllib.request.urlopen(f"{url}/api/v1/query?query=up", timeout=1).read()
                break
            except (urllib.error.URLError, OSError):
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)
