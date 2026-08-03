import json

import pytest
from serieux import serialize

import milalib.monitor.cli as cli_module
from milalib.monitor.cli import Monitor, _list_metrics, _sample, _stream, restrict_to_source
from milalib.monitor.poll import (
    MetricRequest,
    MetricValue,
    known_metric_names,
    poll_from_dcgm_exporter,
    poll_from_dcgmi,
    poll_from_prometheus,
    poll_from_slurm_exporter,
)
from milalib.monitor.stream import stream_metrics

from ..common import make_runner
from .test_stream import collect


def test_restrict_to_source_rejects_unknown_source():
    with pytest.raises(ValueError):
        restrict_to_source(make_runner(), "bogus")


async def test_restrict_to_source_disables_dcgmi(exporter_url):
    # dcgmi is genuinely usable here (it's the default fallback winner), but
    # restricting to dcgm_exporter must make it return None regardless.
    runner = make_runner(ngpus=2, exporter_url=exporter_url)
    restricted = restrict_to_source(runner, "dcgm_exporter")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    assert await poll_from_dcgmi(request) is None
    exporter_values = await poll_from_dcgm_exporter(request)
    assert exporter_values
    assert {v.device for v in exporter_values} == {"gpu0", "gpu1"}


async def test_restrict_to_source_disables_the_other_three():
    runner = make_runner(ngpus=2)
    restricted = restrict_to_source(runner, "dcgmi")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    dcgmi_values = await poll_from_dcgmi(request)
    assert dcgmi_values
    assert await poll_from_dcgm_exporter(request) is None
    assert await poll_from_slurm_exporter(request) is None
    assert await poll_from_prometheus(request) is None


async def test_restrict_to_source_slurm_exporter_disables_dcgmi(slurm_exporter_url):
    # dcgmi is genuinely usable here too, but restricting to slurm_exporter
    # must make it (and the dcgm exporter) return None regardless.
    runner = make_runner(ngpus=2, slurm_exporter_url=slurm_exporter_url, slurm_job_id="100001")
    restricted = restrict_to_source(runner, "slurm_exporter")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    assert await poll_from_dcgmi(request) is None
    assert await poll_from_dcgm_exporter(request) is None
    slurm_values = await poll_from_slurm_exporter(request)
    assert slurm_values
    assert {v.device for v in slurm_values} == {"gpu0", "gpu1"}


async def test_restrict_to_source_forces_prometheus_over_working_dcgmi(
    exporter_url, prometheus_url
):
    # All three sources are genuinely usable here: dcgmi/exporter would report
    # 2 GPUs (ngpus=2), but job 100001 is a deterministic *1*-GPU job under
    # seed 90 in the fake prometheus -- so seeing only gpu0 proves prometheus,
    # not dcgmi or the exporter, actually answered.
    runner = make_runner(
        ngpus=2,
        exporter_url=exporter_url,
        prometheus_url=prometheus_url,
        slurm_job_id="100001",
    )
    restricted = restrict_to_source(runner, "prometheus")
    request = MetricRequest(runner=restricted, metrics={"gpu_util"})

    values = await collect(stream_metrics(request, interval=0.01), 2)
    assert values
    assert {v.device for v in values} == {"gpu0"}


async def test_list_prints_catalog(capsys):
    await _list_metrics()
    out = capsys.readouterr().out
    assert "gpu_util" in out
    assert "cpu_util" in out
    assert "system" in out
    assert "gpu<N>" in out


async def test_list_aligns_descriptions(capsys):
    await _list_metrics()
    out = capsys.readouterr().out
    metrics_section = out.split("\nDevices:")[0]
    lines = [line for line in metrics_section.splitlines() if line.startswith("  ")]
    assert lines

    width = max(len(name) for name in known_metric_names())
    for line in lines:
        assert line[2 : 2 + width].rstrip() in known_metric_names()
        assert line[2 + width : 2 + width + 2] == "  "


async def test_list_bolds_names_on_a_tty(capsys, monkeypatch):
    monkeypatch.setattr(cli_module.sys.stdout, "isatty", lambda: True)
    await _list_metrics()
    out = capsys.readouterr().out
    for name in known_metric_names():
        assert f"\033[1m{name}" in out or f"\033[1m{name} " in out
    assert "\033[0m" in out


async def test_list_no_escape_codes_when_not_a_tty(capsys, monkeypatch):
    monkeypatch.setattr(cli_module.sys.stdout, "isatty", lambda: False)
    await _list_metrics()
    out = capsys.readouterr().out
    assert "\033[" not in out


async def test_run_prints_one_json_line_per_metric(capsys):
    request = MetricRequest(runner=make_runner(ngpus=0), metrics={"ram_util"})

    async def _stop_after_one(req, interval):
        yield MetricValue(
            timestamp=1.0,
            device="system",
            name="ram_util",
            statistic="point",
            value=0.5,
            unit="fraction",
        )

    import milalib.monitor.cli as cli_module

    original = cli_module.stream_metrics
    cli_module.stream_metrics = _stop_after_one
    try:
        await _stream(request, interval=0.01)
    finally:
        cli_module.stream_metrics = original

    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed == serialize(
        MetricValue,
        MetricValue(
            timestamp=1.0,
            device="system",
            name="ram_util",
            statistic="point",
            value=0.5,
            unit="fraction",
        ),
    )


async def test_sample_prints_exactly_one_poll_cycle(capsys):
    request = MetricRequest(runner=make_runner(ngpus=2), metrics={"gpu_util", "ram_util"})
    await _sample(request)

    values = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    # One cycle only: each device is polled once, and nothing repeats.
    assert [(v["device"], v["name"]) for v in values] == [
        ("system", "ram_util"),
        ("gpu0", "gpu_util"),
        ("gpu1", "gpu_util"),
    ]


def test_sample_runs_a_single_cycle_and_returns(capsys):
    # Through Monitor.run(), which would otherwise stream forever.
    Monitor(sample=True, metrics=["ram_util"], devices=["system"]).run()

    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["name"] == "ram_util"


def test_args_sample_flag():
    from serieux import CommandLineArguments, deserialize

    assert deserialize(Monitor, CommandLineArguments(["--sample"])).sample is True
    assert deserialize(Monitor, CommandLineArguments([])).sample is False


def test_args_parse_metrics_and_devices():
    from serieux import CommandLineArguments, deserialize

    # metrics uses [action: append] -- one value per repeated flag
    args = deserialize(
        Monitor,
        CommandLineArguments(
            [
                "--interval",
                "2.0",
                "--metrics",
                "gpu_util",
                "-m",
                "cpu_util",
                "-d",
                "gpu0",
                "-d",
                "gpu1",
                "--exporter-url",
                "http://localhost:9400",
                "--slurm-exporter-url",
                "http://localhost:9200",
                "--prometheus-url",
                "http://localhost:9090",
            ]
        ),
    )
    assert args.interval == 2.0
    assert args.metrics == ["gpu_util", "cpu_util"]
    assert args.devices == ["gpu0", "gpu1"]
    assert args.exporter_url == "http://localhost:9400"
    assert args.slurm_exporter_url == "http://localhost:9200"
    assert args.prometheus_url == "http://localhost:9090"
    assert args.list is False
    assert args.sample is False


def test_args_defaults():
    from serieux import CommandLineArguments, deserialize

    args = deserialize(Monitor, CommandLineArguments([]))
    assert args.interval == 5
    assert args.metrics == []
    assert args.devices == []
    assert args.exporter_url is None
    assert args.slurm_exporter_url is None
    assert args.prometheus_url is None
    assert args.list is False


def test_args_list_metrics_flag():
    from serieux import CommandLineArguments, deserialize

    args = deserialize(Monitor, CommandLineArguments(["-l"]))
    assert args.list is True


def test_args_source_flag():
    from serieux import CommandLineArguments, deserialize

    args = deserialize(Monitor, CommandLineArguments(["--source", "prometheus"]))
    assert args.source == "prometheus"
    assert deserialize(Monitor, CommandLineArguments([])).source is None


def test_build_runner_no_source_leaves_everything_enabled():
    args = Monitor(
        exporter_url="http://x", slurm_exporter_url="http://z", prometheus_url="http://y"
    )
    runner = args.build_runner()
    assert runner.simulators == {}
    assert runner.urlmap == {
        "dcgm_exporter": "http://x",
        "slurm_exporter": "http://z",
        "prometheus": "http://y",
    }


def test_build_runner_source_prometheus_disables_the_others():
    args = Monitor(
        exporter_url="http://x",
        slurm_exporter_url="http://z",
        prometheus_url="http://y",
        source="prometheus",
    )
    runner = args.build_runner()
    assert runner.simulators == {"dcgmi": None}
    assert runner.urlmap == {
        "dcgm_exporter": None,
        "slurm_exporter": None,
        "prometheus": "http://y",
    }


def test_build_runner_rejects_unknown_source():
    with pytest.raises(ValueError):
        Monitor(source="bogus").build_runner()
