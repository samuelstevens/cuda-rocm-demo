import argparse
import json
import os
from pathlib import Path

import submitit
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit a GPU smoke test to a Slurm cluster with submitit."
    )
    parser.add_argument(
        "--partition",
        default=None,
        help="Slurm partition to submit to.",
    )
    parser.add_argument(
        "--account",
        default=None,
        help="Slurm account to charge.",
    )
    return parser.parse_args()


def run_gpu_addition() -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "torch.cuda.is_available() is false inside the submitted job. "
            "No GPU backend was exposed to PyTorch."
        )

    device_count = torch.cuda.device_count()
    if device_count < 1:
        raise RuntimeError("PyTorch reports zero visible CUDA-compatible devices.")

    device = torch.device("cuda:0")
    device_name = torch.cuda.get_device_name(device)

    a = torch.tensor([1.0, 2.0, 3.0], device=device)
    b = torch.tensor([10.0, 20.0, 30.0], device=device)
    c = a + b
    torch.cuda.synchronize()

    return {
        "hostname": os.uname().nodename,
        "cuda_available": True,
        "device_count": device_count,
        "device_name": device_name,
        "torch_version": torch.__version__,
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "result": c.cpu().tolist(),
    }


def main() -> None:
    args = parse_args()
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    executor = submitit.SlurmExecutor(folder=str(log_dir))
    executor_args = {
        "job_name": "cuda-rocm-demo",
        "time": 10,
        "cpus_per_task": 1,
        "gpus_per_node": 1,
        "partition": args.partition,
    }
    if args.account:
        executor_args["slurm_account"] = args.account

    executor.update_parameters(**executor_args)

    job = executor.submit(run_gpu_addition)
    print(f"submitted job_id={job.job_id}")
    print(f"logs={log_dir.resolve()}")
    print("waiting for completion...")

    result = job.result()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
