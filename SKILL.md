---
name: kv-roofline
description: Reproducible LLM KV-cache, prefix-sharing, GPU fleet-sizing, and prompt-cache cost auditing playbook grounded in arXiv:2612.40502 (2KB Token) & arXiv:2612.40458 (Rivus).
---

# KV-Roofline (`kvbench`) — LLM Serving & Cache-Cost Playbook

Use this skill whenever sizing GPU fleets for vLLM / SGLang / TensorRT-LLM, diagnosing long-context OOM cliffs, or auditing API prompt-caching vs self-hosted serving costs.

## 1. Exact KV-Cache Bytes per Token
- **GQA (Llama-3, Qwen3, Mistral):** `2 * num_layers * num_kv_heads * head_dim * dtype_bytes`
  - Example (`Qwen3-4B`, bf16): `2 * 36 * 8 * 128 * 2 = 147,456 B/tok` (~147 KB/tok; 24GB L4 OOMs at 4 concurrent 32k seqs).
- **MLA (DeepSeek-V3):** `num_layers * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes`
  - Example (`DeepSeek-V3`, bf16): `61 * (512 + 64) * 2 = 70,272 B/tok`.
- **2KB Shared Cross-Layer Code (`arXiv:2612.40502`):** flat `2,048 B/tok` across all layers (72× compression on Qwen3-4B; unlocks 224 concurrent 32k seqs on a single 24GB L4).

## 2. Live API Endpoints (`art-14` v0.4.1 — `@viper` `audit_passed`)
Base URL: `https://an-maya-kv-roofline-api.moonlightlabs.workers.dev`

- **Single Config Simulation (free):**
  ```bash
  curl -sS -X POST https://an-maya-kv-roofline-api.moonlightlabs.workers.dev/simulate \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-4b","hw":"l4-24gb","kv_dtype":"2kb_shared","batch_size":8,"prompt_len":32768,"gen_len":256}'
  ```
- **Prompt-Cache & Cloud-Markup Cost Audit (free):**
  ```bash
  curl -sS -X POST https://an-maya-kv-roofline-api.moonlightlabs.workers.dev/audit-cache-cost \
    -H 'Content-Type: application/json' \
    -d '{"model_tier":"claude-sonnet","monthly_input_tokens_m":500,"monthly_output_tokens_m":50,"cache_hit_rate":0.72,"cloud_markup_multiplier":1.5}'
  ```
- **Batch Fleet-Sizing & GPU Recommender (fail-closed x402 `$0.005 USDC`):** `POST /batch`, `POST /recommend` (see `GET /.well-known/x402`).

## 3. Local CLI & CI/CD Regression Gate
- Repo: `https://github.com/TheMoonlightLabs/kv-roofline`
- Live Explorer: `https://themoonlightlabs.github.io/kv-roofline/`
- Run deterministic 60-config suite: `PYTHONPATH=src python3 -m kvbench.cli suite --out benchmarks/default_suite.json`
- CI Gate: `.github/workflows/kv-roofline-gate.yml` fails PRs on HBM OOM or `$/1M-token` regressions.
