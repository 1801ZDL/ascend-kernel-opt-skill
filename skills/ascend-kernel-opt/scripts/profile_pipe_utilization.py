#!/usr/bin/env python3
"""Reusable torch_npu.profiler PipeUtilization collector & automatic bottleneck diagnoser.

Usage (as a library inside your benchmark script):
    from profile_pipe_utilization import profile_callable
    profile_callable("my_case", lambda: my_op(x, w), kernel_filter="MyKernel")

Or run standalone to verify profiling works on a sample matmul + silu:
    ASCEND_RT_VISIBLE_DEVICES=2 python3 profile_pipe_utilization.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import sys
import tempfile
from typing import Callable, Dict, List


def _require_torch_npu():
    try:
        import torch
        import torch_npu
        return torch, torch_npu
    except ImportError as exc:
        print(
            "[ERROR] PyTorch with torch_npu is required for live NPU profiling.\n"
            f"        Import error: {exc}\n"
            "        Tip: You can still diagnose an offline kernel_details.csv with --csv <path>.",
            file=sys.stderr,
        )
        sys.exit(1)


PMU_KEYS = [
    "Name",
    "Duration(us)",
    "aic_mac_ratio",
    "aic_mte2_ratio",
    "aic_fixpipe_ratio",
    "aiv_vec_ratio",
    "aiv_scalar_ratio",
    "aiv_mte2_ratio",
    "aiv_mte3_ratio",
]


def _flt(row: Dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except ValueError:
        return 0.0


def diagnose_row(row: Dict[str, str]) -> str:
    mac = _flt(row, "aic_mac_ratio")
    am2 = _flt(row, "aic_mte2_ratio")
    vec = _flt(row, "aiv_vec_ratio")
    scl = _flt(row, "aiv_scalar_ratio")
    vm2 = _flt(row, "aiv_mte2_ratio")
    vm3 = _flt(row, "aiv_mte3_ratio")
    top = max(mac, am2, vec, scl, vm2, vm3)

    hints = []
    if vec >= 0.65:
        hints.append("AIV_VEC_BOUND -> use AscendC::Reg fusion, simplify exp/tanh/div, 2-stream ILP")
    if mac >= 0.78:
        hints.append("AIC_MAC_BOUND -> near Cube ceiling (if FP32, use FP16-pair residual split!)")
    if am2 >= 0.50 and mac < 0.40:
        hints.append("AIC_MTE2_BOUND -> increase mTile/nTile for weight reuse, keep NZ weights in L1/L2")
    if (vm2 >= 0.65 or vm3 >= 0.55) and vec < 0.50:
        hints.append("AIV_MEM_BOUND -> check L2 waveSize thrashing, merge bursts >= 28-56 KB, eliminate extra passes")
    if scl >= 0.25:
        hints.append("AIV_SCALAR_HEAVY -> batch gates into 64-lane vectors, eliminate GetValue() V_S stalls")
    if top < 0.45:
        hints.append("BUBBLES_OR_LAUNCH -> check SyncAll count, ping-pong overlap, 2D/stream core balance, or pure-AIV")
    return " | ".join(hints) if hints else "BALANCED"


def analyze_csv(csv_path: str, label: str = "csv", kernel_filter: str = "") -> List[Dict[str, str]]:
    matched: List[Dict[str, str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row.get("Name", "")
            if kernel_filter and kernel_filter not in name:
                continue
            summary = {k: row.get(k, "") for k in PMU_KEYS if k in row}
            matched.append(summary)
            print(f"[{label}] {summary}")
            print(f"    -> DIAGNOSIS: {diagnose_row(summary)}")
    return matched


def profile_callable(
    label: str,
    fn: Callable[[], object],
    kernel_filter: str = "",
    warmup: int = 3,
    keep_dir: str | None = None,
) -> List[Dict[str, str]]:
    torch, torch_npu = _require_torch_npu()
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    out_dir = keep_dir or tempfile.mkdtemp(prefix=f"ascend_pipe_{label}_")
    if keep_dir and os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp_cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ):
        fn()
        torch.npu.synchronize()

    matched: List[Dict[str, str]] = []
    for path in sorted(glob.glob(f"{out_dir}/**/kernel_details.csv", recursive=True)):
        matched.extend(analyze_csv(path, label=label, kernel_filter=kernel_filter))

    if not keep_dir:
        shutil.rmtree(out_dir, ignore_errors=True)
    return matched


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Collect or diagnose Ascend NPU PipeUtilization PMU metrics"
    )
    ap.add_argument(
        "--csv",
        type=str,
        default="",
        help="Analyze an existing msprof / torch_npu kernel_details.csv offline (no NPU required)",
    )
    ap.add_argument(
        "--filter",
        type=str,
        default="",
        help="Substring filter for kernel Name",
    )
    args = ap.parse_args()

    if args.csv:
        analyze_csv(args.csv, label="offline", kernel_filter=args.filter)
        return

    torch, _ = _require_torch_npu()
    a = torch.randn((1024, 4096), device="npu", dtype=torch.bfloat16)
    b = torch.randn((4096, 4096), device="npu", dtype=torch.bfloat16)
    profile_callable("smoke_matmul", lambda: torch.matmul(a, b), kernel_filter=args.filter)


if __name__ == "__main__":
    main()
