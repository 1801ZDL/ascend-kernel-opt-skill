#!/usr/bin/env python3
"""Analytical Roofline calculator for Ascend 950PR (dav-3510).

Computes semantic OI, hardware OI_ridge, theoretical lower bound t_min,
MFU, MBU, remaining optimization headroom (T_actual / t_min), and dominant bound.

Example:
    python3 check_roofline.py --flops 1.2e11 --bytes 5.8e8 --time-us 570 --pipe cube-fp16
    python3 check_roofline.py --flops 9.0e8 --bytes 5.8e8 --time-us 570 --pipe vec-alu
"""
from __future__ import annotations

import argparse

# Ascend 950PR reference peaks (ascend950pr_9589: 32 AIC / 64 AIV @ 1.65 GHz)
PEAKS_32AIC = {
    "cube-fp16": 432.54e12,
    "cube-bf16": 432.54e12,
    "cube-int8": 865.08e12,
    "cube-fp32": 27.03e12,
    "vec-fma": 27.03e12,
    "vec-alu": 13.52e12,
    "vec-fp16-fma": 54.07e12,
    "vec-fp16-alu": 27.03e12,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Ascend 950PR Roofline & Headroom Calculator")
    ap.add_argument("--flops", type=float, required=True, help="Semantic FLOPs (e.g. 2*M*N*K)")
    ap.add_argument("--bytes", type=float, required=True, help="Minimal HBM traffic in Bytes")
    ap.add_argument("--time-us", type=float, required=True, help="Measured device time in microseconds")
    ap.add_argument("--pipe", choices=sorted(PEAKS_32AIC.keys()), default="cube-fp16")
    ap.add_argument("--aic-cores", type=int, default=32, help="Physical AIC cores (32 for 9589/950DT, 28 for 28-AIC 950PR)")
    ap.add_argument("--hbm-tbs", type=float, default=1.60, help="Reference HBM peak in TB/s (use 1.40 for empirical memcpy ceiling)")
    ap.add_argument("--l2-tbs", type=float, default=2.84, help="Empirical L2 copy bandwidth in TB/s")
    args = ap.parse_args()

    scale = args.aic_cores / 32.0
    peak_compute = PEAKS_32AIC[args.pipe] * scale
    peak_hbm = args.hbm_tbs * 1e12
    peak_l2 = args.l2_tbs * 1e12

    oi = args.flops / args.bytes if args.bytes > 0 else 0.0
    oi_ridge = peak_compute / peak_hbm

    t_comp_us = (args.flops / peak_compute) * 1e6
    t_mem_us = (args.bytes / peak_hbm) * 1e6
    t_min_us = max(t_comp_us, t_mem_us)

    t_act_s = args.time_us * 1e-6
    mfu = (args.flops / (t_act_s * peak_compute)) * 100.0
    mbu_hbm = (args.bytes / (t_act_s * peak_hbm)) * 100.0
    mbu_l2 = (args.bytes / (t_act_s * peak_l2)) * 100.0
    achieved_gbs = (args.bytes / t_act_s) / 1e9
    headroom = args.time_us / t_min_us if t_min_us > 0 else float("inf")
    dom_util = (t_min_us / args.time_us) * 100.0 if args.time_us > 0 else 0.0

    if t_min_us < 2.0:
        regime = "LAUNCH-BOUND (t_min < 2 us; static: " + ("Compute" if oi > oi_ridge else "Memory") + ")"
    elif oi >= oi_ridge:
        regime = f"COMPUTE-BOUND ({args.pipe})"
    else:
        regime = "MEMORY-BOUND (HBM/L2)"

    print(f"=== Ascend 950PR Roofline ({args.aic_cores} AIC, pipe={args.pipe}, HBM={args.hbm_tbs:.2f} TB/s) ===")
    print(f"  OI / OI_ridge       : {oi:.2f} / {oi_ridge:.2f} FLOP/Byte  (ratio={oi/oi_ridge:.4f})")
    print(f"  t_compute / t_mem   : {t_comp_us:.3f} us / {t_mem_us:.3f} us  ->  t_min = {t_min_us:.3f} us")
    print(f"  T_actual            : {args.time_us:.3f} us")
    print(f"  Dominant Regime     : {regime}")
    print(f"  MFU                 : {mfu:.2f}%  (physical cap at 100% HBM = {min(100.0, oi/oi_ridge*100.0):.2f}%)")
    print(f"  MBU (HBM / L2)      : {mbu_hbm:.2f}% / {mbu_l2:.2f}%  (achieved = {achieved_gbs:.1f} GB/s)")
    print(f"  Dominant Util       : {dom_util:.2f}%  |  Remaining Headroom (T/t_min) = {headroom:.2f}x")


if __name__ == "__main__":
    main()
