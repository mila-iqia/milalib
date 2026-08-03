import json

import pytest
from serieux import serialize

import milalib.monitor.cli as cli_module
from milalib.monitor.cli import Monitor, _list_metrics, _sample, _stream
from milalib.monitor.poll import MetricRequest, MetricValue, known_metric_names

from ..common import make_runner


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
