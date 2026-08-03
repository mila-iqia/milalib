import socket

from milalib.utils import Runner

MILASIM_SEED = "90"
MILASIM_NGPUS = "8"
# Applied uniformly to every job slurm_exporter_sim.py simulates (see its
# docstring) -- tests pair this with a matching Runner.filemap entry for the
# job's cgroup cpuset file so real_cpu_mapping agrees with what the sim reports.
SLURM_EXPORTER_CPU_RANGE = "32-35"


def cgroup_job_dir(job_id):
    return f"/sys/fs/cgroup/system.slice/slurmstepd.scope/job_{job_id}"


def cgroup_cpuset_path(job_id):
    return f"{cgroup_job_dir(job_id)}/cpuset.cpus"


def cgroup_memcurrent_path(job_id):
    return f"{cgroup_job_dir(job_id)}/memory.current"


def cgroup_memmax_path(job_id):
    return f"{cgroup_job_dir(job_id)}/memory.max"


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
    slurm_exporter_url=None,
    ngpus=int(MILASIM_NGPUS),
    mapping=None,
    slurm_job_id=None,
    cpuset=None,
    mem_current=None,
    mem_max=None,
):
    if mapping is None:
        mapping = []
    env = {
        "MILASIM_SEED": MILASIM_SEED,
        "MILASIM_NGPUS": str(ngpus),
        "MILASIM_GPU_MAPPING": ",".join(map(str, mapping)),
        "CUDA_VISIBLE_DEVICES": "",
    }
    if slurm_job_id is not None:
        env["SLURM_JOB_ID"] = slurm_job_id
    filemap = {}
    if slurm_job_id is not None and cpuset is not None:
        filemap[cgroup_cpuset_path(slurm_job_id)] = cpuset
    if slurm_job_id is not None and mem_current is not None:
        filemap[cgroup_memcurrent_path(slurm_job_id)] = mem_current
    if slurm_job_id is not None and mem_max is not None:
        filemap[cgroup_memmax_path(slurm_job_id)] = mem_max
    return Runner(
        simulators={
            "nvidia-smi": nvidia_exists and "python -m tests.sim.nvidia_smi_sim",
            "dcgmi": dcgmi_exists and "python -m tests.sim.dcgmi_dmon_sim",
        },
        urlmap={
            "dcgm_exporter": exporter_url,
            "prometheus": prometheus_url,
            "slurm_exporter": slurm_exporter_url,
        },
        filemap=filemap,
        env=env,
    )
