"""Runtime settings shared by training and evaluation."""

import psutil
import torch


PROCESS = psutil.Process()
STOP_BYTES = 19_000_000_000


def setup(device):
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the NVIDIA driver and install CUDA-enabled PyTorch.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")


def check_memory(device):
    reserved = torch.cuda.memory_reserved() if device == "cuda" else 0
    if PROCESS.memory_info().rss + reserved >= STOP_BYTES:
        raise MemoryError("Process RSS + CUDA reserved memory reached 19 GB. Reduce --micro-batch.")
