"""Sanity-check the PyTorch CUDA install on the RTX 5050 (Blackwell, sm_120).

Run: python scripts/check_cuda.py
"""

import sys

import torch


def main() -> int:
    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False")
        return 1

    dev = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(dev)
    print(f"device: {torch.cuda.get_device_name(dev)}, compute capability {cap}")
    print(f"arch list compiled into this torch: {torch.cuda.get_arch_list()}")
    if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        print("WARN: this GPU's arch is not in the compiled list; kernels may JIT or fail")

    # A tiny op that must run on the GPU, checked against the CPU.
    g = torch.Generator().manual_seed(0)
    a = torch.randn(256, 256, generator=g)
    b = torch.randn(256, 256, generator=g)
    gpu = (a.to(dev) @ b.to(dev)).cpu()
    cpu = a @ b
    err = (gpu - cpu).abs().max().item()
    print(f"matmul max |gpu - cpu| = {err:.2e}")
    if err > 1e-2:
        print("FAIL: GPU result disagrees with CPU")
        return 1

    free, total = torch.cuda.mem_get_info(dev)
    print(f"VRAM free {free / 2**30:.2f} GiB of {total / 2**30:.2f} GiB")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
