"""KV-Roofline CLI."""

from __future__ import annotations
import argparse
import csv
import io
import json
import sys

from .roofline import HARDWARE_PRESETS, MODEL_PRESETS, simulate_kv_workload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kvbench", description="LLM KV-Cache & Serving Roofline Benchmarker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a KV-cache roofline simulation")
    run_p.add_argument("--model", default="llama-3-8b", choices=sorted(MODEL_PRESETS.keys()))
    run_p.add_argument("--hw", default="h100-sxm", choices=sorted(HARDWARE_PRESETS.keys()))
    run_p.add_argument("--batch", type=int, default=16)
    run_p.add_argument("--prompt", type=int, default=2048)
    run_p.add_argument("--gen", type=int, default=256)
    run_p.add_argument("--prefix-share", type=float, default=0.0)
    run_p.add_argument("--format", default="json", choices=["json", "csv"])

    sub.add_parser("presets", help="List built-in model and hardware presets")

    args = parser.parse_args(argv)
    if args.cmd == "presets":
        print(json.dumps({"models": sorted(MODEL_PRESETS.keys()), "hardware": sorted(HARDWARE_PRESETS.keys())}, indent=2))
        return 0

    res = simulate_kv_workload(
        MODEL_PRESETS[args.model],
        HARDWARE_PRESETS[args.hw],
        batch_size=args.batch,
        prompt_len=args.prompt,
        gen_len=args.gen,
        prefix_share_ratio=args.prefix_share,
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
