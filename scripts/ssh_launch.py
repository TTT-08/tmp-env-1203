"""Start one torchrun agent on each host listed by the operator."""
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

FORWARD = (
    "MASTER_ADDR", "MASTER_PORT", "CASE_NNODES",
    "NCCL_ALGO", "NCCL_PROTO", "NCCL_NVLS_ENABLE", "NCCL_CUMEM_ENABLE",
    "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "GLOO_SOCKET_IFNAME",
    "SUITE_MEASURE_MODE", "SUITE_COMPUTE_ONLY", "LOOMRT_TIE_BREAK_POLICY", "LOOMRT_TIE_BREAK",
    "INTRO_METHOD", "BENCH_ALIGNED_ASYNC", "BENCH_SYNC_POLICY", "BENCH_OUTPUT_MODE", "BENCH_POOL_BACKEND",
    "PYTHON", "PYTHONPATH", "LD_LIBRARY_PATH", "MEGATRON_ROOT", "MODEL_DIR", "TOKENIZER_PATH",
    "MODEL_PATH_8B", "MODEL_PATH_14B", "MODEL_PATH_32B", "DATA_DIR", "DATA_PATH", "MOCK_DATA",
)


def main():
    count = int(sys.argv[1])
    root = Path(os.environ["WORK_ROOT"])
    hosts = [line.split()[0] for line in Path(os.environ["HOSTFILE"]).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(set(hosts[:count])) != count:
        raise SystemExit("HOSTFILE must contain one distinct host per node")
    interpreter = shutil.which(os.environ["PYTHON"])
    if interpreter is None:
        raise SystemExit("The configured training interpreter is unavailable")
    unsets = ["-u" + key for key in FORWARD if key not in os.environ]
    exports = [key+"="+os.environ[key] for key in FORWARD if key in os.environ]
    workers = []
    try:
        for rank,host in enumerate(hosts[:count]):
            arguments = [
                "env", *unsets, *exports, interpreter, "-m", "torch.distributed.run",
                f"--node-rank={rank}", *sys.argv[2:],
            ]
            command = "cd " + shlex.quote(str(root)) + " && exec " + shlex.join(arguments)
            workers.append(subprocess.Popen([
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--",
                host, "bash", "-lc", shlex.quote(command),
            ]))
        while True:
            codes = [worker.poll() for worker in workers]
            if any(code for code in codes if code is not None):
                return next(code for code in codes if code)
            if all(code is not None for code in codes):
                return 0
            time.sleep(0.25)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
