import pytest
from serieux import CommandLineArguments, deserialize

from milalib.cli import MilaLib, main
from milalib.monitor.cli import Monitor


def test_monitor_subcommand_parses_into_monitor():
    args = deserialize(
        MilaLib, CommandLineArguments(["monitor", "-i", "2.0", "-m", "gpu_util", "-l"])
    )
    assert isinstance(args.command, Monitor)
    assert args.command.interval == 2.0
    assert args.command.metrics == ["gpu_util"]
    assert args.command.list is True


def test_subcommand_is_required(capsys):
    with pytest.raises(SystemExit):
        deserialize(MilaLib, CommandLineArguments([]))
    assert "monitor" in capsys.readouterr().err


def test_unknown_subcommand_is_rejected(capsys):
    with pytest.raises(SystemExit):
        deserialize(MilaLib, CommandLineArguments(["bogus"]))
    assert "bogus" in capsys.readouterr().err


def test_main_runs_the_subcommand(monkeypatch):
    calls = []
    monkeypatch.setattr(Monitor, "run", lambda self: calls.append(self))
    main(["monitor", "--interval", "3.0"])
    assert len(calls) == 1
    assert calls[0].interval == 3.0
