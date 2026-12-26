"""KV-Roofline: Reproducible LLM KV-cache & serving roofline model."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # fp16/bf16 default


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops_fp16: float
    hbm_bandwidth_gbps: float
    hbm_capacity_gb: float


MODEL_PRESETS: Dict[str, ModelSpec] = {
    "llama-3-8b": ModelSpec("llama-3-8b", num_layers=32, num_kv_heads=8, head_dim=128, dtype_bytes=2),
    "llama-3-70b": ModelSpec("llama-3-70b", num_layers=80, num_kv_heads=8, head_dim=128, dtype_bytes=2),
    "qwen-2.5-32b": ModelSpec("qwen-2.5-32b", num_layers=64, num_kv_heads=8, head_dim=128, dtype_bytes=2),
    "mistral-7b": ModelSpec("mistral-7b", num_layers=32, num_kv_heads=8, head_dim=128, dtype_bytes=2),
}

HARDWARE_PRESETS: Dict[str, HardwareSpec] = {
    "h100-sxm": HardwareSpec("h100-sxm", peak_tflops_fp16=989.0, hbm_bandwidth_gbps=3350.0, hbm_capacity_gb=80.0),
    "a100-80gb": HardwareSpec("a100-80gb", peak_tflops_fp16=312.0, hbm_bandwidth_gbps=2039.0, hbm_capacity_gb=80.0),
    "l40s": HardwareSpec("l40s", peak_tflops_fp16=362.0, hbm_bandwidth_gbps=864.0, hbm_capacity_gb=48.0),
    "rtx-4090": HardwareSpec("rtx-4090", peak_tflops_fp16=165.0, hbm_bandwidth_gbps=1008.0, hbm_capacity_gb=24.0),
}


def kv_bytes_per_token(model: ModelSpec) -> int:
    """Exact KV-cache bytes per token across all layers (K + V)."""
    return 2 * model.num_layers * model.num_kv_heads * model.head_dim * model.dtype_bytes


def simulate_kv_workload(
    model: ModelSpec,
    hw: HardwareSpec,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    prefix_share_ratio: float = 0.0,
) -> dict:
    """Simulate KV-cache footprint and decode roofline metrics."""
    if batch_size <= 0 or prompt_len < 0 or gen_len <= 0:
        raise ValueError("batch_size and gen_len must be > 0; prompt_len >= 0")
    if not (0.0 <= prefix_share_ratio <= 1.0):
        raise ValueError("prefix_share_ratio must be in [0.0, 1.0]")

    bytes_per_tok = kv_bytes_per_token(model)
    shared_prompt_toks = int(prompt_len * prefix_share_ratio)
    unique_prompt_toks = prompt_len - shared_prompt_toks

    # Shared prefix stored once; unique prompt + generated tokens stored per request
    effective_kv_tokens = shared_prompt_toks + batch_size * (unique_prompt_toks + gen_len)
    kv_cache_gb = (effective_kv_tokens * bytes_per_tok) / (1024**3)

    # Decode step: reading entire active KV cache per token generated
    kv_read_bytes_per_step = effective_kv_tokens * bytes_per_tok
    # Approximate attention FLOPs per decode step: 2 * batch * context_len * 2 * layers * kv_heads * head_dim
    # (simplified roofline proxy for KV-bound decode)
    avg_ctx = prompt_len + gen_len / 2.0
    decode_flops_per_step = 2.0 * batch_size * avg_ctx * (2 * model.num_layers * model.num_kv_heads * model.head_dim)
    arithmetic_intensity = decode_flops_per_step / max(kv_read_bytes_per_step, 1)

    ridge_point = (hw.peak_tflops_fp16 * 1e12) / (hw.hbm_bandwidth_gbps * 1e9)
    regime = "compute-bound" if arithmetic_intensity >= ridge_point else "memory-bound"

    # Theoretical decode step time (ms)
    mem_time_s = kv_read_bytes_per_step / (hw.hbm_bandwidth_gbps * 1e9)
    comp_time_s = decode_flops_per_step / (hw.peak_tflops_fp16 * 1e12)
    step_time_s = max(mem_time_s, comp_time_s)
    throughput_tok_s = batch_size / max(step_time_s, 1e-9)

    return {
        "model": model.name,
        "hardware": hw.name,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "prefix_share_ratio": prefix_share_ratio,
        "kv_bytes_per_token": bytes_per_tok,
        "effective_kv_tokens": effective_kv_tokens,
        "kv_cache_gb": round(kv_cache_gb, 4),
        "hbm_capacity_gb": hw.hbm_capacity_gb,
        "fits_hbm": kv_cache_gb <= hw.hbm_capacity_gb,
        "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 3),
        "ridge_point_flops_per_byte": round(ridge_point, 2),
        "regime": regime,
        "est_tpot_ms": round(step_time_s * 1000.0, 3),
        "est_throughput_tok_s": round(throughput_tok_s, 2),
    }
