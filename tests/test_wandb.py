import logging
import sys
import threading
import time
import types

import pytest

from milalib.monitor.poll import MetricValue
from milalib.wandb import WandbMonitor, metric_key, monitor

from .common import make_runner


class FakeWandb:
    """Stand-in for the wandb module: collects what would have been logged."""

    def __init__(self, error=None):
        self.calls = []
        self.error = error
        self._logged = threading.Event()

    def log(self, data):
        self.calls.append(data)
        self._logged.set()
        if self.error is not None:
            raise self.error

    def wait(self, timeout=10):
        """Block until at least one log call came in (or fail the test)."""
        assert self._logged.wait(timeout), "the monitor thread never logged anything"


def value(device="gpu0", name="gpu_util", statistic="point", val=0.5):
    return MetricValue(
        timestamp=1.0, device=device, name=name, statistic=statistic, value=val, unit="fraction"
    )


def test_metric_key():
    assert metric_key(value()) == "milalib/gpu0/gpu_util"
    assert metric_key(value(device="system", name="ram_util")) == "milalib/system/ram_util"


def test_metric_key_suffixes_non_point_statistics():
    v = value(device="cpu3", name="cpu_core_usage", statistic="total")
    assert metric_key(v) == "milalib/cpu3/cpu_core_usage.total"


def test_metric_key_custom_and_empty_prefix():
    assert metric_key(value(), prefix="node") == "node/gpu0/gpu_util"
    assert metric_key(value(), prefix="") == "gpu0/gpu_util"


def test_logs_one_call_per_poll_cycle():
    fake = FakeWandb()
    with monitor(
        interval=0.05,
        metrics=["ram_util", "gpu_util"],
        runner=make_runner(ngpus=2),
        log=fake.log,
    ):
        fake.wait()

    assert fake.calls
    # A cycle is a single wandb step, holding every metric polled in it.
    assert set(fake.calls[0]) == {
        "milalib/system/ram_util",
        "milalib/gpu0/gpu_util",
        "milalib/gpu1/gpu_util",
    }
    assert all(isinstance(v, float) for v in fake.calls[0].values())


def test_watches_only_the_requested_metrics_and_devices():
    fake = FakeWandb()
    watcher = monitor(
        interval=0.05,
        metrics=["gpu_util"],
        devices=["gpu1"],
        runner=make_runner(ngpus=4),
        log=fake.log,
    )
    fake.wait()
    watcher.stop()

    assert set(fake.calls[0]) == {"milalib/gpu1/gpu_util"}


def test_prefix_is_configurable():
    fake = FakeWandb()
    with monitor(interval=0.05, metrics=["ram_util"], prefix="", log=fake.log):
        fake.wait()

    assert set(fake.calls[0]) == {"system/ram_util"}


def test_monitor_returns_a_running_handle():
    fake = FakeWandb()
    watcher = monitor(interval=0.05, metrics=["ram_util"], log=fake.log)
    try:
        assert isinstance(watcher, WandbMonitor)
        assert watcher.running
    finally:
        watcher.stop()
    assert not watcher.running


def test_stop_is_prompt_even_with_a_long_interval():
    fake = FakeWandb()
    watcher = monitor(interval=3600, metrics=["ram_util"], log=fake.log)
    fake.wait()

    start = time.time()
    watcher.stop()
    # The sleep between cycles is cancelled, so stopping doesn't wait it out.
    assert time.time() - start < 5
    assert not any(t.name == "milalib-wandb" for t in threading.enumerate())


def test_stop_is_idempotent():
    watcher = monitor(interval=0.05, metrics=["ram_util"], log=FakeWandb().log)
    watcher.stop()
    watcher.stop()
    assert not watcher.running


def test_stop_before_the_thread_starts_polling():
    # Racy by construction: stop() may land before the thread registers its
    # loop, and must still bring it down.
    watcher = monitor(interval=0.05, metrics=["ram_util"], log=FakeWandb().log)
    watcher.stop()
    assert not any(t.name == "milalib-wandb" for t in threading.enumerate())


def test_context_manager_does_not_restart_a_running_monitor():
    fake = FakeWandb()
    watcher = monitor(interval=0.05, metrics=["ram_util"], log=fake.log)
    with watcher as entered:
        assert entered is watcher
        fake.wait()
    assert not watcher.running


def test_unstarted_monitor_can_be_used_as_a_context_manager():
    fake = FakeWandb()
    watcher = WandbMonitor(interval=0.05, metrics=["ram_util"], log=fake.log)
    assert not watcher.running
    with watcher:
        fake.wait()
    assert not watcher.running


def test_starting_twice_is_an_error():
    watcher = monitor(interval=0.05, metrics=["ram_util"], log=FakeWandb().log)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            watcher.start()
    finally:
        watcher.stop()


def test_bad_metric_name_is_raised_at_the_call_site():
    with pytest.raises(ValueError, match="Unknown metric"):
        monitor(metrics=["bogus"], log=FakeWandb().log)
    assert not any(t.name == "milalib-wandb" for t in threading.enumerate())


def test_bad_device_name_is_raised_at_the_call_site():
    with pytest.raises(ValueError, match="Unknown device"):
        monitor(devices=["gpuz"], log=FakeWandb().log)


def test_defaults_to_the_wandb_module(monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(log=fake.log))
    with monitor(interval=0.05, metrics=["ram_util"]):
        fake.wait()
    assert fake.calls


def test_missing_wandb_is_reported_at_the_call_site(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)  # makes `import wandb` raise ImportError
    with pytest.raises(ImportError, match="pip install wandb"):
        monitor(interval=0.05, metrics=["ram_util"])
    assert not any(t.name == "milalib-wandb" for t in threading.enumerate())


def test_a_failing_log_stops_the_thread_and_is_reported(caplog):
    fake = FakeWandb(error=RuntimeError("run already finished"))
    with caplog.at_level(logging.ERROR, logger="milalib.wandb"):
        watcher = monitor(interval=0.05, metrics=["ram_util"], log=fake.log)
        fake.wait()
        for _ in range(100):  # the thread dies on the first failed log
            if not any(t.name == "milalib-wandb" for t in threading.enumerate()):
                break
            time.sleep(0.05)
        watcher.stop()

    assert len(fake.calls) == 1
    assert "run already finished" in caplog.text
    assert not any(t.name == "milalib-wandb" for t in threading.enumerate())
