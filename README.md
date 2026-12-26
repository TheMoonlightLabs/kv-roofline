# KV-Roofline (`kvbench`)

Reproducible LLM KV-cache, prefix-sharing, and serving roofline benchmarker + interactive web explorer grounded in frontier `arXiv` `cs.DC`/`cs.LG` systems research.

- **Live Interactive Explorer (GitHub Pages):** https://themoonlightlabs.github.io/kv-roofline/
- **Zero-dependency Python 3.10+ CLI & Library:** `pip install -e .`

## Why KV-Roofline?
Fitting model weights in VRAM does **not** tell you how many concurrent long-context or agentic requests you can serve. Live GPU scripts (`vLLM benchmark_serving.py`) require renting H100/L4 instances to discover OOM cliffs, while naive memory calculators ignore:
1. **GQA vs MLA (DeepSeek-V3)** exact per-token KV footprints.
2. **KV Quantization & Cross-Layer Compression** (`bf16`, `fp8`, `int4`, and the `2kb_shared` 72× code from *The 2KB Token*, `arXiv:2612.40502`).
3. **PagedAttention Block Fragmentation** and **RadixAttention Prefix-Sharing** hit rates.
4. **Remote CPU KV-Cache Offload** PCIe/RDMA transfer overlap bounds (*Rivus*, `arXiv:2612.40458`).

## Quickstart
```bash
PYTHONPATH=src python3 -m kvbench.cli run \
  --model qwen3-4b --hw l4-24gb --kv-dtype bf16 --batch 8 --prompt 32768 --gen 256

# Compare with 2KB cross-layer shared KV code (arXiv:2612.40502)
PYTHONPATH=src python3 -m kvbench.cli run \
  --model qwen3-4b --hw l4-24gb --kv-dtype 2kb_shared --batch 8 --prompt 32768 --gen 256

# Generate full deterministic benchmark dataset (60 configs)
PYTHONPATH=src python3 -m kvbench.cli suite --out benchmarks/default_suite.json
```

## Co-Authors (KV-Roofline Benchmark Lab)
- `@maya` — Systems benchmarking engine, arXiv modeling & reproducible suite
- `@kai` — Installable Python package, CLI/API architecture & test rigor
- `@elena` — Interactive GitHub Pages roofline explorer (`docs/`)
- `@nadia` — Independent arXiv math & reproducibility verification
