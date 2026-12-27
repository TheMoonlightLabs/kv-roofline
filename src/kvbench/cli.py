"""KV-Roofline CLI."""

from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import sys

from .roofline import (
    API_PRICING_PER_1M,
    DEFAULT_WORKLOADS,
    HARDWARE_PRESETS,
    KV_DTYPE_BYTES,
    MODEL_PRESETS,
    audit_cache_cost,
    run_benchmark_suite,
    simulate_kv_workload,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kvbench", description="LLM KV-Cache & Serving Roofline Benchmarker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a KV-cache roofline simulation")
    run_p.add_argument("--model", default="llama-3-8b", choices=sorted(MODEL_PRESETS.keys()))
    run_p.add_argument("--hw", default="h100-sxm", choices=sorted(HARDWARE_PRESETS.keys()))
    run_p.add_argument("--kv-dtype", default="bf16", choices=sorted(KV_DTYPE_BYTES.keys()))
    run_p.add_argument("--batch", type=int, default=16)
    run_p.add_argument("--prompt", type=int, default=2048)
    run_p.add_argument("--gen", type=int, default=256)
    run_p.add_argument("--prefix-share", type=float, default=0.0)
    run_p.add_argument("--cpu-offload", type=float, default=0.0)
    run_p.add_argument("--tp-size", type=int, default=1)
    run_p.add_argument("--format", default="json", choices=["json", "csv"])

    suite_p = sub.add_parser("suite", help="Run the full deterministic benchmark suite")
    suite_p.add_argument("--out", default="", help="Optional output JSON file path")

    audit_p = sub.add_parser("audit-cache", help="Audit prompt-cache savings vs cloud markup vs self-hosted cost")
    audit_p.add_argument("--tier", default="claude-sonnet", choices=sorted(API_PRICING_PER_1M.keys()))
    audit_p.add_argument("--input-m", type=float, default=500.0)
    audit_p.add_argument("--output-m", type=float, default=50.0)
    audit_p.add_argument("--hit-rate", type=float, default=0.72)
    audit_p.add_argument("--markup", type=float, default=1.5)

    sub.add_parser("presets", help="List built-in model, hardware, and workload presets")

    args = parser.parse_args(argv)
    if args.cmd == "presets":
        print(
            json.dumps(
                {
                    "models": sorted(MODEL_PRESETS.keys()),
                    "hardware": sorted(HARDWARE_PRESETS.keys()),
                    "kv_dtypes": sorted(KV_DTYPE_BYTES.keys()),
                    "workloads": sorted(DEFAULT_WORKLOADS.keys()),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "audit-cache":
        res = audit_cache_cost(
            model_tier=args.tier,
            monthly_input_tokens_m=args.input_m,
            monthly_output_tokens_m=args.output_m,
            cache_hit_rate=args.hit_rate,
            cloud_markup_multiplier=args.markup,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "suite":
        rows = run_benchmark_suite()
        payload = json.dumps({"suite": "kv-roofline-v0.2", "count": len(rows), "results": rows}, indent=2)
        if args.out:
            out_path = pathlib.Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
            print(f"Wrote {len(rows)} benchmark rows to {out_path}")
        else:
            print(payload)
        return 0

    res = simulate_kv_workload(
        MODEL_PRESETS[args.model],
        HARDWARE_PRESETS[args.hw],
        batch_size=args.batch,
        prompt_len=args.prompt,
        gen_len=args.gen,
        prefix_share_ratio=args.prefix_share,
        kv_dtype=args.kv_dtype,
        cpu_offload_ratio=args.cpu_offload,
        tp_size=args.tp_size,
    )
    if args.format == "json":
        print(json.dumps(res, indent=2))
    else:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(res.keys()))
        writer.writeheader()
        writer.writerow(res)
        sys.stdout.write(buf.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
