#!/usr/bin/env python3
"""Compare Ada Block-FP8 schedules against the pinned SGLang loader."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from unittest.mock import patch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, help="FP8 autotuning summary or upstream config JSON")
    parser.add_argument("--shape", action="append", metavar="NxK", required=True)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 8, 32, 128, 512])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.configs.read_bytes()
    artifact = json.loads(raw)
    if any(batch < 1 for batch in args.batch):
        parser.error("Batch sizes must be positive")
    if "shapes" in artifact:
        shapes = {f'{s["N"]}x{s["K"]}': s for s in artifact["shapes"]}
        if missing := set(args.shape) - shapes.keys():
            parser.error(f"Shapes not present in the summary: {sorted(missing)}")
    else:
        if len(args.shape) != 1 or not artifact or not all(m.isdecimal() for m in artifact):
            parser.error("An upstream config must have one --shape and map batch sizes to schedules")
        try:
            n, k = map(int, args.shape[0].split("x"))
        except ValueError:
            parser.error("Specify the upstream config's weight shape as NxK")
        if min(n, k) < 128 or n % 128 or k % 128:
            parser.error("Weight dimensions must be positive multiples of 128")
        shapes = {args.shape[0]: {"N": n, "K": k, "configs": artifact}}

    import sglang
    import torch
    import triton
    from sglang.kernels.ops.gemm import fp8_kernel
    from triton.testing import do_bench_cudagraph

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        parser.error("An Ada CUDA GPU (sm_89) is required")
    device_name = torch.cuda.get_device_name()
    device_key = device_name.replace(" ", "_")
    if "shapes" in artifact:
        if artifact["meta"]["device_name"] != device_key:
            parser.error("The tuning summary was generated for a different GPU")
        if artifact["meta"]["block_shape"] != [128, 128]:
            parser.error("Expected [128, 128] Block-FP8 schedules")
    else:
        expected_name = f"N={n},K={k},device_name={device_key},dtype=fp8_w8a8,block_shape=[128,128].json"
        if args.configs.name.replace(" ", "") != expected_name:
            parser.error(f"The upstream config filename must match {expected_name}")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(1741)
    cells = []
    with torch.inference_mode():
        for shape in args.shape:
            row = shapes[shape]
            n, k = row["N"], row["K"]
            tuned = {int(m): schedule for m, schedule in row["configs"].items()}
            stock = fp8_kernel.get_w8a8_block_fp8_configs(n, k, 128, 128)
            weight = torch.randn((n, k), generator=generator, device=device, dtype=torch.bfloat16)
            weight = weight.to(torch.float8_e4m3fn)
            weight_scale = torch.rand((n // 128, k // 128), generator=generator, device=device)
            for batch in args.batch:
                activation = torch.randn(
                    (batch, k), generator=generator, device=device, dtype=torch.bfloat16
                ).to(torch.float8_e4m3fn)
                act_scale = torch.rand((batch, k // 128), generator=generator, device=device)

                def matmul():
                    return fp8_kernel.w8a8_block_fp8_matmul_triton(
                        activation, weight, act_scale, weight_scale, [128, 128],
                        output_dtype=torch.bfloat16,
                    )

                samples = {"stock": [], "tuned": []}
                outputs = {}
                for arm in ("stock", "tuned", "tuned", "stock"):
                    configs = stock if arm == "stock" else tuned
                    with patch.object(fp8_kernel, "get_w8a8_block_fp8_configs", return_value=configs):
                        outputs[arm] = matmul()
                        torch.cuda.synchronize()
                        samples[arm].append(do_bench_cudagraph(matmul, rep=40) * 1000)
                torch.testing.assert_close(outputs["tuned"], outputs["stock"])
                stock_us = statistics.median(samples["stock"])
                tuned_us = statistics.median(samples["tuned"])
                cells.append({
                    "m": batch, "n": n, "k": k,
                    "stock_path": "device_config" if stock else "default",
                    "samples_us": samples, "stock_us": stock_us, "tuned_us": tuned_us,
                    "speedup": stock_us / tuned_us,
                })

    args.out.write_text(json.dumps({
        "device": device_name,
        "sglang": sglang.__version__,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "configs_sha256": hashlib.sha256(raw).hexdigest(),
        "cells": cells,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
