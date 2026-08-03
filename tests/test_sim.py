import asyncio

import pytest

from .common import make_runner


@pytest.fixture
def runner():
    yield make_runner(ngpus=8)


async def _nv(runner):
    nv = await runner.exec(
        "nvidia-smi",
        "--query-gpu=uuid",
        "--format=csv,noheader",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    stdout, _ = await nv.communicate()
    return stdout.decode().split()


async def _dcgmi_disco(runner):
    disco = await runner.exec(
        "dcgmi",
        "discovery",
        "-l",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    stdout, _ = await disco.communicate()
    return stdout.decode()


async def test_nv(runner, data_regression):
    uuids = await _nv(runner)
    data_regression.check(uuids)


async def test_dcgmi_disco(runner, file_regression):
    results = await _dcgmi_disco(runner)
    file_regression.check(results)


async def test_consistency(runner):
    uuids = await _nv(runner)
    assert len(uuids) == 8

    results = await _dcgmi_disco(runner)
    assert all(uuid in results for uuid in uuids)


async def test_consistency_limited():
    runner = make_runner(ngpus=8, mapping=[2, 4, 5])

    uuids = await _nv(runner)
    assert len(uuids) == 3

    results = await _dcgmi_disco(runner)
    assert all(uuid in results for uuid in uuids)
