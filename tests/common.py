from milalib.utils import Runner


def make_runner(
    nvidia_exists=True,
    dcgmi_exists=True,
    exporter_url=None,
    prometheus_url=None,
    ngpus=8,
    mapping=[],
):
    return Runner(
        simulators={
            "nvidia-smi": nvidia_exists and "python -m tests.sim.nvidia_smi_sim",
            "dcgmi": dcgmi_exists and "python -m tests.sim.dcgmi_dmon_sim",
        },
        urlmap={
            "dcgmi_exporter": exporter_url,
            "prometheus": prometheus_url,
        },
        env={
            "MILASIM_SEED": "90",
            "MILASIM_NGPUS": str(ngpus),
            "MILASIM_GPU_MAPPING": ",".join(map(str, mapping)),
            "CUDA_VISIBLE_DEVICES": "",
        },
    )
