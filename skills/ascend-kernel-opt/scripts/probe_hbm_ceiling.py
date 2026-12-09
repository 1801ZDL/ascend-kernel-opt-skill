#!/usr/bin/env python3
"""Measure real sustained HBM memcpy ceiling and L2 copy bandwidth on an Ascend NPU.

Always run with an idle device isolated, e.g.:
    ASCEND_RT_VISIBLE_DEVICES=2 python3 probe_hbm_ceiling.py
"""
from __future__ import annotations

import argparse
import statistics
import sys


def _require_torch_npu():
    try:
        import torch
        import torch_npu  # noqa: F401
        return torch
    except ImportError as exc:
        print(
            "[ERROR] PyTorch with torch_npu is required to probe NPU HBM/L2 bandwidth.\n"
            f"        Import error: {exc}\n"
            "        Activate your CANN + torch_npu Python environment and retry.",
            file=sys.stderr,
        )
        sys.exit(1)


def bench_copy(torch, nbytes: int, flush_l2: bool, warmup: int, iters: int) -> tuple[float, float]:
    n_el = nbytes // 2  # bfloat16
    src = torch.empty((n_el,), device="npu", dtype=torch.bfloat16)
    dst = torch.empty((n_el,), device="npu", dtype=torch.bfloat16)
    flush = torch.empty((160 * 1024 * 1024,), device="npu", dtype=torch.int8) if flush_l2 else None

    for _ in range(warmup):
        dst.copy_(src)
    torch.npu.synchronize()

    times_us = []
    for _ in range(iters):
        if flush is not None:
            flush.zero_()
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        dst.copy_(src)
        e.record()
        torch.npu.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0)

    med_us = statistics.median(times_us)
    # 1 read + 1 write = 2 * nbytes
    bw_gbs = (2.0 * nbytes) / (med_us * 1e-6) / 1e9
    return med_us, bw_gbs


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe Ascend NPU HBM and L2 copy ceilings")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=15)
    args = ap.parse_args()
    torch = _require_torch_npu()

    print(f"Device: {torch.npu.get_device_name(0)}")
    print(f"{'Case':<26} | {'Total Traffic':>13} | {'Median (us)':>11} | {'Achieved BW':>12}")
    print("-" * 72)

    cases = [
        ("L2-hot copy (16 MiB)", 16 * 1024 * 1024, False),
        ("L2-hot copy (32 MiB)", 32 * 1024 * 1024, False),
        ("HBM COLD copy (256 MiB)", 256 * 1024 * 1024, True),
        ("HBM COLD copy (512 MiB)", 512 * 1024 * 1024, True),
        ("HBM COLD copy (940 MiB)", 940 * 1024 * 1024, True),
    ]
    for name, nb, fl in cases:
        us, bw = bench_copy(torch, nb, fl, args.warmup, args.iters)
        tot_mb = (2.0 * nb) / (1024 * 1024)
        print(f"{name:<26} | {tot_mb:10.1f} MB | {us:11.2f} | {bw:9.2f} GB/s")


if __name__ == "__main__":
    main()
