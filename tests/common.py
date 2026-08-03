import socket

from milalib.utils import Runner

MILASIM_SEED = "90"
MILASIM_NGPUS = "8"


def free_port():
    """A port nothing is listening on -- either to bind a sim server to, or to
    point a client at to simulate a service that is down."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_runner(
    nvidia_exists=True,
    dcgmi_exists=True,
    exporter_url=None,
    prometheus_url=None,
    ngpus=int(MILASIM_NGPUS),
    mapping=[],
    slurm_job_id=None,
):
    env = {
        "MILASIM_SEED": MILASIM_SEED,
        "MILASIM_NGPUS": str(ngpus),
        "MILASIM_GPU_MAPPING": ",".join(map(str, mapping)),
        "CUDA_VISIBLE_DEVICES": "",
    }
    if slurm_job_id is not None:
        env["SLURM_JOB_ID"] = slurm_job_id
    return Runner(
        simulators={
            "nvidia-smi": nvidia_exists and "python -m tests.sim.nvidia_smi_sim",
            "dcgmi": dcgmi_exists and "python -m tests.sim.dcgmi_dmon_sim",
        },
        urlmap={
            "dcgmi_exporter": exporter_url,
            "prometheus": prometheus_url,
        },
        env=env,
    )
