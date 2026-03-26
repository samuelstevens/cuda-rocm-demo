# cuda-rocm-demo

Submit a simple GPU smoke test to a Slurm cluster with `submitit`.

The job requests one GPU, moves two tensors onto the device, adds them, and
prints the result back on the submit host after the job completes.
Each submission requests exactly 1 CPU, 1 GPU, and a 10 minute wall-clock limit.

## Usage

CUDA:

```bash
uv run --extra cuda python main.py --partition gpu
```

ROCm:

```bash
uv run --extra rocm python main.py --partition gpu
```

Useful flags:

```bash
uv run --extra rocm python main.py \
  --partition gpu \
  --account my-account
```

Logs and submitit metadata are written to `logs/`.
