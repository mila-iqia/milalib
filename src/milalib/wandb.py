"""Push node/job/device metrics to Weights & Biases from a background thread.

wandb is an *optional* dependency: nothing here imports it until a monitor is
actually started, so `import milalib.wandb` is safe on a machine without wandb.
Install it with `pip install milalib[wandb]`.

Typical use, in a training script that has already called wandb.init():

    from milalib.wandb import monitor

    watcher = monitor(interval=5, metrics=["gpu_util", "power"], devices=["gpu0"])
    ...  # train
    watcher.stop()

or, scoped to a block:

    with monitor(interval=5):
        ...  # train
"""

import asyncio
import atexit
import logging
import threading
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

from .monitor.poll import MetricRequest, MetricValue
from .monitor.stream import stream_metric_batches
from .utils import Runner

logger = logging.getLogger(__name__)

# Metrics are logged under this prefix so they stay out of the way of the keys
# the training script logs itself.
DEFAULT_PREFIX = "milalib"


def _import_wandb():
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "milalib's wandb integration requires the wandb package: "
            "pip install wandb / uv add wandb"
        ) from exc
    return wandb


def metric_key(value: MetricValue, prefix: str = DEFAULT_PREFIX) -> str:
    """The wandb key for `value`, e.g. `milalib/gpu0/gpu_util`.

    Statistics other than the plain "point" reading are suffixed onto the
    metric name (`milalib/cpu3/cpu_core_usage.total`).
    """
    key = f"{value.device}/{value.name}"
    if value.statistic != "point":
        key = f"{key}.{value.statistic}"
    return f"{prefix}/{key}" if prefix else key


@dataclass(kw_only=True)
class WandbMonitor:
    """A handle on a thread that polls metrics and logs them to wandb.

    One `wandb.log` call is made per poll cycle, with every metric of that
    cycle in it, so a cycle is a single step rather than one step per metric.
    """

    # Seconds between poll cycles
    interval: float = 5

    # Metric names to watch (True for all of them)
    metrics: Collection[str] | bool = True

    # Device names to watch, e.g. "system", "gpu0" (True for all of them)
    devices: Collection[str] | bool = True

    # Prefix for the wandb keys; "" logs the metrics unprefixed
    prefix: str = DEFAULT_PREFIX

    # Command runner / url getter, to point the pollers at exporters or fakes
    runner: Runner = field(default_factory=Runner)

    # Where to send each cycle's data; defaults to wandb.log
    log: Callable[[dict], None] | None = None

    def __post_init__(self):
        self._thread = None
        self._loop = None
        self._task = None
        self._stopping = threading.Event()
        self._log = None
        self._request = None

    @property
    def running(self) -> bool:
        return self._thread is not None

    def start(self):
        """Start the polling thread, and return self.

        Metric/device names are validated and wandb is imported here, in the
        caller's thread, so a typo or a missing wandb is raised at the call site
        instead of quietly killing the thread.
        """
        if self.running:
            raise RuntimeError("This WandbMonitor is already running")

        self._request = MetricRequest(
            runner=self.runner,
            metrics=True if self.metrics is True else set(self.metrics),
            devices=True if self.devices is True else set(self.devices),
        )
        self._log = self.log if self.log is not None else _import_wandb().log

        self._stopping.clear()
        self._thread = threading.Thread(target=self._run, name="milalib-wandb", daemon=True)
        # Flush the last cycle and wind the thread down before wandb's own exit
        # hook finishes the run (atexit is LIFO, and wandb.init registered first).
        atexit.register(self.stop)
        self._thread.start()
        return self

    def stop(self, timeout: float | None = 10) -> None:
        """Stop the polling thread, waiting up to `timeout` seconds for it. Idempotent."""
        thread, self._thread = self._thread, None
        if thread is None:
            return
        atexit.unregister(self.stop)

        # Set the flag *before* reading _loop/_task: if the thread hasn't
        # registered them yet, it will see the flag and bail on its own.
        self._stopping.set()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            # Cancels the interval sleep too, so stopping doesn't wait it out.
            loop.call_soon_threadsafe(task.cancel)
        thread.join(timeout)
        if thread.is_alive():  # pragma: no cover
            logger.warning("The milalib-wandb thread did not stop within %ss", timeout)

    def __enter__(self):
        if not self.running:
            self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

    def _run(self) -> None:
        try:
            asyncio.run(self._pump())
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("The milalib-wandb monitor stopped on an error")
        finally:
            self._loop = self._task = None

    async def _pump(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        if self._stopping.is_set():
            return
        async for batch in stream_metric_batches(self._request, interval=self.interval):
            self._publish(batch)
            if self._stopping.is_set():
                return

    def _publish(self, batch: list[MetricValue]) -> None:
        if batch:
            self._log({metric_key(value, self.prefix): value.value for value in batch})


def monitor(
    *,
    interval: float = 5,
    metrics: list[str] | bool = True,
    devices: list[str] | bool = True,
    prefix: str = DEFAULT_PREFIX,
    runner: Runner | None = None,
    log: Callable[[dict], None] | None = None,
) -> WandbMonitor:
    """Start logging metrics to wandb every `interval` seconds, in a background thread.

    Returns the WandbMonitor, which can be stopped with `.stop()` or used as a
    context manager. Call this after wandb.init().
    """
    return WandbMonitor(
        interval=interval,
        metrics=metrics,
        devices=devices,
        prefix=prefix,
        runner=runner if runner is not None else Runner(),
        log=log,
    ).start()
