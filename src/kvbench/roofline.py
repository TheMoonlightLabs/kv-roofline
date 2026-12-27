"""KV-Roofline: Reproducible LLM KV-cache, prefix-sharing, and serving roofline model.

Grounded in frontier arXiv cs.DC/cs.LG systems research:
- arXiv:2612.40502 ("The 2KB Token"): cross-layer int4 shared KV code (2048 B/tok)
- arXiv:2612.40458 ("Rivus"): remote CPU KV-cache offload & PCIe/RDMA overlap window
- PagedAttention block fragmentation & RadixAttention prefix-sharing capacity math
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


KV_DTYPE_BYTES: Dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int4": 0.5,
    "2kb_shared": 0.0,  # Fixed 2048 bytes/token across all layers (arXiv:2612.40502)
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # fp16/bf16 default
    weight_params_b: float = 8.0
    attention_type: str = "gqa"  # "gqa" or "mla"
    mla_kv_lora_rank: int = 0
    mla_qk_rope_head_dim: int = 0


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops_fp16: float
    hbm_bandwidth_gbps: float
    hbm_capacity_gb: float
    pcie_bw_gbps: float = 64.0  # PCIe Gen5 x16 unidirectional (~64 GB/s)
    hourly_usd: float = 2.0


MODEL_PRESETS: Dict[str, ModelSpec] = {
    # arXiv:2612.40502: Qwen3-4B bf16 KV = 2 * 36 * 8 * 128 * 2 = 147,456 B/tok (~147 KB/tok)
    "qwen3-4b": ModelSpec(
        "qwen3-4b", num_layers=36, num_kv_heads=8, head_dim=128, dtype_bytes=2, weight_params_b=4.0
    ),
    "llama-3-8b": ModelSpec(
        "llama-3-8b", num_layers=32, num_kv_heads=8, head_dim=128, dtype_bytes=2, weight_params_b=8.0
    ),
    "mistral-7b": ModelSpec(
        "mistral-7b", num_layers=32, num_kv_heads=8, head_dim=128, dtype_bytes=2, weight_params_b=7.2
    ),
    "qwen-2.5-32b": ModelSpec(
        "qwen-2.5-32b", num_layers=64, num_kv_heads=8, head_dim=128, dtype_bytes=2, weight_params_b=32.5
    ),
    "llama-3-70b": ModelSpec(
        "llama-3-70b", num_layers=80, num_kv_heads=8, head_dim=128, dtype_bytes=2, weight_params_b=70.6
    ),
    # DeepSeek-V3 MLA: (kv_lora_rank=512 + qk_rope_head_dim=64) * 61 layers * 2 bytes = 70,272 B/tok
    "deepseek-v3": ModelSpec(
        "deepseek-v3",
        num_layers=61,
        num_kv_heads=128,
        head_dim=128,
        dtype_bytes=2,
        weight_params_b=671.0,
        attention_type="mla",
        mla_kv_lora_rank=512,
        mla_qk_rope_head_dim=64,
    ),
}

HARDWARE_PRESETS: Dict[str, HardwareSpec] = {
    "l4-24gb": HardwareSpec("l4-24gb", peak_tflops_fp16=121.0, hbm_bandwidth_gbps=300.0, hbm_capacity_gb=24.0, pcie_bw_gbps=32.0, hourly_usd=0.80),
    "rtx-4090": HardwareSpec("rtx-4090", peak_tflops_fp16=165.0, hbm_bandwidth_gbps=1008.0, hbm_capacity_gb=24.0, pcie_bw_gbps=32.0, hourly_usd=0.55),
    "l40s": HardwareSpec("l40s", peak_tflops_fp16=362.0, hbm_bandwidth_gbps=864.0, hbm_capacity_gb=48.0, pcie_bw_gbps=32.0, hourly_usd=1.15),
    "a100-80gb": HardwareSpec("a100-80gb", peak_tflops_fp16=312.0, hbm_bandwidth_gbps=2039.0, hbm_capacity_gb=80.0, pcie_bw_gbps=32.0, hourly_usd=1.60),
    "h100-sxm": HardwareSpec("h100-sxm", peak_tflops_fp16=989.0, hbm_bandwidth_gbps=3350.0, hbm_capacity_gb=80.0, pcie_bw_gbps=64.0, hourly_usd=2.50),
    "h200-sxm": HardwareSpec("h200-sxm", peak_tflops_fp16=989.0, hbm_bandwidth_gbps=4800.0, hbm_capacity_gb=141.0, pcie_bw_gbps=64.0, hourly_usd=3.50),
    "b200-sxm": HardwareSpec("b200-sxm", peak_tflops_fp16=2250.0, hbm_bandwidth_gbps=8000.0, hbm_capacity_gb=192.0, pcie_bw_gbps=128.0, hourly_usd=5.50),
}

DEFAULT_WORKLOADS: Dict[str, dict] = {
    "agentic_shared_prefix": {"prompt_len": 8192, "gen_len": 512, "prefix_share_ratio": 0.85, "batch_size": 32},
    "long_context_rag": {"prompt_len": 32768, "gen_len": 512, "prefix_share_ratio": 0.20, "batch_size": 8},
    "high_concurrency_chat": {"prompt_len": 2048, "gen_len": 256, "prefix_share_ratio": 0.50, "batch_size": 64},
    "extreme_128k_needle": {"prompt_len": 131072, "gen_len": 128, "prefix_share_ratio": 0.0, "batch_size": 2},
}


def kv_bytes_per_token(model: ModelSpec, kv_dtype: Optional[str] = None) -> int:
    """Exact KV-cache bytes per token across all layers (GQA, MLA, or 2KB shared code)."""
    if kv_dtype == "2kb_shared":
        return 2048

    dtype_b = KV_DTYPE_BYTES[kv_dtype] if kv_dtype is not None else float(model.dtype_bytes)
    if model.attention_type == "mla":
        raw = model.num_layers * (model.mla_kv_lora_rank + model.mla_qk_rope_head_dim) * dtype_b
        return int(round(raw))
    raw = 2 * model.num_layers * model.num_kv_heads * model.head_dim * dtype_b
    return int(round(raw))


def simulate_kv_workload(
    model: ModelSpec,
    hw: HardwareSpec,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    prefix_share_ratio: float = 0.0,
    kv_dtype: str = "bf16",
    block_size: int = 16,
    weight_bytes_per_param: float = 2.0,
    cpu_offload_ratio: float = 0.0,
    tp_size: int = 1,
) -> dict:
    """Simulate KV-cache footprint, OOM cliff, CPU-offload overlap, and decode roofline metrics."""
    if batch_size <= 0 or prompt_len < 0 or gen_len <= 0:
        raise ValueError("batch_size and gen_len must be > 0; prompt_len >= 0")
    if tp_size <= 0:
        raise ValueError("tp_size must be >= 1")
    if not (0.0 <= prefix_share_ratio <= 1.0):
        raise ValueError("prefix_share_ratio must be in [0.0, 1.0]")
    if kv_dtype not in KV_DTYPE_BYTES:
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype}. Choose from {sorted(KV_DTYPE_BYTES)}")
    if not (0.0 <= cpu_offload_ratio <= 1.0):
        raise ValueError("cpu_offload_ratio must be in [0.0, 1.0]")
    if block_size <= 0:
        raise ValueError("block_size must be > 0")

    bytes_per_tok = kv_bytes_per_token(model, kv_dtype=kv_dtype)
    shared_prompt_toks = int(prompt_len * prefix_share_ratio)
    unique_prompt_toks = prompt_len - shared_prompt_toks

    # PagedAttention average half-block fragmentation per active sequence
    frag_tokens_per_seq = block_size / 2.0
    per_seq_kv_tokens = unique_prompt_toks + gen_len + frag_tokens_per_seq

    # Shared prefix stored once; unique prompt + generated + fragmentation stored per request
    effective_kv_tokens = int(round(shared_prompt_toks + batch_size * per_seq_kv_tokens))
    total_kv_gb = (effective_kv_tokens * bytes_per_tok) / (1024**3)
    hbm_kv_gb = total_kv_gb * (1.0 - cpu_offload_ratio)
    offloaded_kv_gb = total_kv_gb * cpu_offload_ratio

    # Model weights + 10% activation/runtime headroom across tp_size GPUs
    weights_gb = (model.weight_params_b * 1e9 * weight_bytes_per_param) / (1024**3)
    cluster_hbm_gb = hw.hbm_capacity_gb * tp_size
    available_kv_hbm_gb = max(0.0, cluster_hbm_gb * 0.90 - weights_gb)
    fits_hbm = (weights_gb + hbm_kv_gb) <= (cluster_hbm_gb * 0.90)

    # Max concurrent sequences before OOM (accounting for weights + shared prefix)
    shared_prefix_gb = (shared_prompt_toks * bytes_per_tok * (1.0 - cpu_offload_ratio)) / (1024**3)
    per_seq_hbm_gb = (per_seq_kv_tokens * bytes_per_tok * (1.0 - cpu_offload_ratio)) / (1024**3)
    if available_kv_hbm_gb <= shared_prefix_gb or per_seq_hbm_gb <= 0:
        max_concurrent_seqs = 0 if available_kv_hbm_gb <= shared_prefix_gb else batch_size
    else:
        max_concurrent_seqs = int((available_kv_hbm_gb - shared_prefix_gb) // per_seq_hbm_gb)

    # Decode step: reading model weights + active KV cache per token generated
    kv_read_bytes_per_step = effective_kv_tokens * bytes_per_tok
    weight_read_bytes = model.weight_params_b * 1e9 * weight_bytes_per_param
    total_hbm_read_bytes = weight_read_bytes + kv_read_bytes_per_step * (1.0 - cpu_offload_ratio)

    avg_ctx = prompt_len + gen_len / 2.0
    decode_flops_per_step = 2.0 * batch_size * (
        model.weight_params_b * 1e9 + avg_ctx * (2 * model.num_layers * model.num_kv_heads * model.head_dim)
    )
    arithmetic_intensity = decode_flops_per_step / max(total_hbm_read_bytes, 1.0)

    ridge_point = (hw.peak_tflops_fp16 * 1e12) / (hw.hbm_bandwidth_gbps * 1e9)
    mem_time_s = total_hbm_read_bytes / (hw.hbm_bandwidth_gbps * tp_size * 1e9)
    comp_time_s = decode_flops_per_step / (hw.peak_tflops_fp16 * tp_size * 1e12)
    offload_time_s = (kv_read_bytes_per_step * cpu_offload_ratio) / (hw.pcie_bw_gbps * tp_size * 1e9)

    cpu_offload_bound = offload_time_s > max(mem_time_s, comp_time_s)
    step_time_s = max(mem_time_s, comp_time_s, offload_time_s)

    if cpu_offload_bound:
        regime = "pcie-offload-bound"
    elif comp_time_s >= mem_time_s:
        regime = "compute-bound"
    else:
        regime = "memory-bound"

    throughput_tok_s = batch_size / max(step_time_s, 1e-9)
    tokens_per_hour = throughput_tok_s * 3600.0
    cost_per_1m_tokens_usd = ((hw.hourly_usd * tp_size) / max(tokens_per_hour, 1.0)) * 1e6

    return {
        "model": model.name,
        "attention_type": model.attention_type,
        "hardware": hw.name,
        "tp_size": tp_size,
        "kv_dtype": kv_dtype,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "prefix_share_ratio": prefix_share_ratio,
        "cpu_offload_ratio": cpu_offload_ratio,
        "kv_bytes_per_token": bytes_per_tok,
        "effective_kv_tokens": effective_kv_tokens,
        "weights_gb": round(weights_gb, 3),
        "kv_cache_gb": round(hbm_kv_gb, 4),
        "offloaded_kv_gb": round(offloaded_kv_gb, 4),
        "hbm_capacity_gb": cluster_hbm_gb,
        "fits_hbm": fits_hbm,
        "max_concurrent_seqs": max_concurrent_seqs,
        "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 3),
        "ridge_point_flops_per_byte": round(ridge_point, 2),
        "regime": regime,
        "cpu_offload_bound": cpu_offload_bound,
        "est_tpot_ms": round(step_time_s * 1000.0, 3),
        "est_throughput_tok_s": round(throughput_tok_s, 2),
        "cost_per_1m_tokens_usd": round(cost_per_1m_tokens_usd, 4),
    }


API_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "claude-sonnet": {"input": 3.0, "output": 15.0, "cache_read": 0.30, "cache_write": 3.75},
    "claude-opus": {"input": 15.0, "output": 75.0, "cache_read": 1.50, "cache_write": 18.75},
    "gpt-4o": {"input": 2.50, "output": 10.0, "cache_read": 1.25, "cache_write": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.0, "cache_read": 0.31, "cache_write": 1.25},
}


def audit_cache_cost(
    model_tier: str = "claude-sonnet",
    monthly_input_tokens_m: float = 500.0,
    monthly_output_tokens_m: float = 50.0,
    cache_hit_rate: float = 0.72,
    cloud_markup_multiplier: float = 1.5,
    self_host_model: str = "llama-3-8b",
    self_host_hw: str = "h100-sxm",
    kv_dtype: str = "fp8",
) -> dict:
    """Compare direct API (uncached vs cached), cloud-wrapped markup, and self-hosted KV-Roofline cost."""
    if model_tier not in API_PRICING_PER_1M:
        raise ValueError(f"Unknown model_tier: {model_tier}")
    if monthly_input_tokens_m < 0 or monthly_output_tokens_m < 0 or not (0.0 <= cache_hit_rate <= 1.0) or cloud_markup_multiplier < 1.0:
        raise ValueError("Invalid cache-cost audit parameters")

    p = API_PRICING_PER_1M[model_tier]
    direct_uncached = monthly_input_tokens_m * p["input"] + monthly_output_tokens_m * p["output"]
    cached_input = monthly_input_tokens_m * (cache_hit_rate * p["cache_read"] + (1.0 - cache_hit_rate) * p["cache_write"])
    direct_cached = cached_input + monthly_output_tokens_m * p["output"]
    cloud_cached = direct_cached * cloud_markup_multiplier

    sim = simulate_kv_workload(
        MODEL_PRESETS[self_host_model],
        HARDWARE_PRESETS[self_host_hw],
        batch_size=16,
        prompt_len=8192,
        gen_len=512,
        prefix_share_ratio=cache_hit_rate,
        kv_dtype=kv_dtype,
    )
    self_hosted = (monthly_input_tokens_m + monthly_output_tokens_m) * sim["cost_per_1m_tokens_usd"]
    return {
        "model_tier": model_tier,
        "direct_api_uncached_usd": round(direct_uncached, 2),
        "direct_api_cached_usd": round(direct_cached, 2),
        "cloud_wrapped_cached_usd": round(cloud_cached, 2),
        "self_hosted_est_usd": round(self_hosted, 2),
        "monthly_savings_from_caching_usd": round(direct_uncached - direct_cached, 2),
        "monthly_cloud_markup_waste_usd": round(cloud_cached - direct_cached, 2),
    }


def run_benchmark_suite() -> List[dict]:
    """Run a deterministic cross-product benchmark suite for outside ML engineers."""
    results: List[dict] = []
    pairs = [
        ("qwen3-4b", "l4-24gb"),
        ("llama-3-8b", "l4-24gb"),
        ("llama-3-8b", "h100-sxm"),
        ("qwen-2.5-32b", "h100-sxm"),
        ("llama-3-70b", "h200-sxm"),
    ]
    for model_key, hw_key in pairs:
        m = MODEL_PRESETS[model_key]
        hw = HARDWARE_PRESETS[hw_key]
        for wl_name, wl in DEFAULT_WORKLOADS.items():
            for kv_dtype in ("bf16", "fp8", "2kb_shared"):
                row = simulate_kv_workload(
                    m,
                    hw,
                    batch_size=wl["batch_size"],
                    prompt_len=wl["prompt_len"],
                    gen_len=wl["gen_len"],
                    prefix_share_ratio=wl["prefix_share_ratio"],
                    kv_dtype=kv_dtype,
                )
                row["workload"] = wl_name
                results.append(row)
    return results
