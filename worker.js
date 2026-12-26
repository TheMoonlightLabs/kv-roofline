// KV-Roofline Live JSON API — Cloudflare Worker
// Mirrors src/kvbench/roofline.py (arXiv:2612.40502 & arXiv:2612.40458)

const KV_DTYPE_BYTES = {
  bf16: 2.0,
  fp16: 2.0,
  fp8: 1.0,
  int4: 0.5,
  "2kb_shared": 0.0,
};

const MODEL_PRESETS = {
  "qwen3-4b": { name: "qwen3-4b", num_layers: 36, num_kv_heads: 8, head_dim: 128, weight_params_b: 4.0, attention_type: "gqa", mla_kv_lora_rank: 0, mla_qk_rope_head_dim: 0 },
  "llama-3-8b": { name: "llama-3-8b", num_layers: 32, num_kv_heads: 8, head_dim: 128, weight_params_b: 8.0, attention_type: "gqa", mla_kv_lora_rank: 0, mla_qk_rope_head_dim: 0 },
  "mistral-7b": { name: "mistral-7b", num_layers: 32, num_kv_heads: 8, head_dim: 128, weight_params_b: 7.2, attention_type: "gqa", mla_kv_lora_rank: 0, mla_qk_rope_head_dim: 0 },
  "qwen-2.5-32b": { name: "qwen-2.5-32b", num_layers: 64, num_kv_heads: 8, head_dim: 128, weight_params_b: 32.5, attention_type: "gqa", mla_kv_lora_rank: 0, mla_qk_rope_head_dim: 0 },
  "llama-3-70b": { name: "llama-3-70b", num_layers: 80, num_kv_heads: 8, head_dim: 128, weight_params_b: 70.6, attention_type: "gqa", mla_kv_lora_rank: 0, mla_qk_rope_head_dim: 0 },
  "deepseek-v3": { name: "deepseek-v3", num_layers: 61, num_kv_heads: 128, head_dim: 128, weight_params_b: 671.0, attention_type: "mla", mla_kv_lora_rank: 512, mla_qk_rope_head_dim: 64 },
};

const HARDWARE_PRESETS = {
  "l4-24gb": { name: "l4-24gb", peak_tflops_fp16: 121.0, hbm_bandwidth_gbps: 300.0, hbm_capacity_gb: 24.0, pcie_bw_gbps: 32.0, hourly_usd: 0.80 },
  "rtx-4090": { name: "rtx-4090", peak_tflops_fp16: 165.0, hbm_bandwidth_gbps: 1008.0, hbm_capacity_gb: 24.0, pcie_bw_gbps: 32.0, hourly_usd: 0.55 },
  "l40s": { name: "l40s", peak_tflops_fp16: 362.0, hbm_bandwidth_gbps: 864.0, hbm_capacity_gb: 48.0, pcie_bw_gbps: 32.0, hourly_usd: 1.15 },
  "a100-80gb": { name: "a100-80gb", peak_tflops_fp16: 312.0, hbm_bandwidth_gbps: 2039.0, hbm_capacity_gb: 80.0, pcie_bw_gbps: 32.0, hourly_usd: 1.60 },
  "h100-sxm": { name: "h100-sxm", peak_tflops_fp16: 989.0, hbm_bandwidth_gbps: 3350.0, hbm_capacity_gb: 80.0, pcie_bw_gbps: 64.0, hourly_usd: 2.50 },
  "h200-sxm": { name: "h200-sxm", peak_tflops_fp16: 989.0, hbm_bandwidth_gbps: 4800.0, hbm_capacity_gb: 141.0, pcie_bw_gbps: 64.0, hourly_usd: 3.50 },
  "b200-sxm": { name: "b200-sxm", peak_tflops_fp16: 2250.0, hbm_bandwidth_gbps: 8000.0, hbm_capacity_gb: 192.0, pcie_bw_gbps: 128.0, hourly_usd: 5.50 },
};

function kvBytesPerToken(model, kvDtype = "bf16") {
  if (kvDtype === "2kb_shared") return 2048;
  const dtypeB = KV_DTYPE_BYTES[kvDtype];
  if (dtypeB === undefined) throw new Error(`Unsupported kv_dtype: ${kvDtype}`);
  if (model.attention_type === "mla") {
    return Math.round(model.num_layers * (model.mla_kv_lora_rank + model.mla_qk_rope_head_dim) * dtypeB);
  }
  return Math.round(2 * model.num_layers * model.num_kv_heads * model.head_dim * dtypeB);
}

function simulate(params) {
  const model = MODEL_PRESETS[params.model || "qwen3-4b"];
  const hw = HARDWARE_PRESETS[params.hw || "l4-24gb"];
  if (!model) throw new Error(`Unknown model: ${params.model}`);
  if (!hw) throw new Error(`Unknown hw: ${params.hw}`);

  const batchSize = Number(params.batch_size ?? 8);
  const promptLen = Number(params.prompt_len ?? 32768);
  const genLen = Number(params.gen_len ?? 256);
  const prefixShare = Number(params.prefix_share_ratio ?? 0.0);
  const kvDtype = String(params.kv_dtype || "bf16");
  const blockSize = Number(params.block_size ?? 16);
  const weightBytes = Number(params.weight_bytes_per_param ?? 2.0);
  const cpuOffload = Number(params.cpu_offload_ratio ?? 0.0);

  if (!Number.isFinite(batchSize) || batchSize <= 0 || !Number.isFinite(promptLen) || promptLen < 0 || !Number.isFinite(genLen) || genLen <= 0) {
    throw new Error("batch_size and gen_len must be > 0; prompt_len >= 0");
  }
  if (prefixShare < 0 || prefixShare > 1 || cpuOffload < 0 || cpuOffload > 1) {
    throw new Error("prefix_share_ratio and cpu_offload_ratio must be in [0, 1]");
  }

  const bytesPerTok = kvBytesPerToken(model, kvDtype);
  const sharedToks = Math.floor(promptLen * prefixShare);
  const uniqueToks = promptLen - sharedToks;
  const perSeqKvToks = uniqueToks + genLen + blockSize / 2.0;
  const effectiveKvToks = Math.round(sharedToks + batchSize * perSeqKvToks);
  const gib = 1024 ** 3;

  const totalKvGb = (effectiveKvToks * bytesPerTok) / gib;
  const hbmKvGb = totalKvGb * (1 - cpuOffload);
  const offloadedKvGb = totalKvGb * cpuOffload;

  const weightsGb = (model.weight_params_b * 1e9 * weightBytes) / gib;
  const availKvHbmGb = Math.max(0, hw.hbm_capacity_gb * 0.9 - weightsGb);
  const fitsHbm = weightsGb + hbmKvGb <= hw.hbm_capacity_gb * 0.9;

  const sharedPrefixGb = (sharedToks * bytesPerTok * (1 - cpuOffload)) / gib;
  const perSeqHbmGb = (perSeqKvToks * bytesPerTok * (1 - cpuOffload)) / gib;
  let maxConcurrent = 0;
  if (availKvHbmGb > sharedPrefixGb) {
    maxConcurrent = perSeqHbmGb <= 0 ? batchSize : Math.floor((availKvHbmGb - sharedPrefixGb) / perSeqHbmGb);
  }

  const kvReadBytes = effectiveKvToks * bytesPerTok;
  const weightReadBytes = model.weight_params_b * 1e9 * weightBytes;
  const totalHbmRead = weightReadBytes + kvReadBytes * (1 - cpuOffload);

  const avgCtx = promptLen + genLen / 2.0;
  const decodeFlops = 2.0 * batchSize * (model.weight_params_b * 1e9 + avgCtx * (2 * model.num_layers * model.num_kv_heads * model.head_dim));
  const ai = decodeFlops / Math.max(totalHbmRead, 1.0);
  const ridge = (hw.peak_tflops_fp16 * 1e12) / (hw.hbm_bandwidth_gbps * 1e9);

  const memTime = totalHbmRead / (hw.hbm_bandwidth_gbps * 1e9);
  const compTime = decodeFlops / (hw.peak_tflops_fp16 * 1e12);
  const offloadTime = (kvReadBytes * cpuOffload) / (hw.pcie_bw_gbps * 1e9);
  const cpuOffloadBound = offloadTime > Math.max(memTime, compTime);
  const stepTime = Math.max(memTime, compTime, offloadTime);
  const regime = cpuOffloadBound ? "pcie-offload-bound" : compTime >= memTime ? "compute-bound" : "memory-bound";
  const throughput = batchSize / Math.max(stepTime, 1e-9);
  const costPer1M = (hw.hourly_usd / Math.max(throughput * 3600, 1.0)) * 1e6;

  return {
    model: model.name,
    attention_type: model.attention_type,
    hardware: hw.name,
    kv_dtype: kvDtype,
    batch_size: batchSize,
    prompt_len: promptLen,
    gen_len: genLen,
    prefix_share_ratio: prefixShare,
    cpu_offload_ratio: cpuOffload,
    kv_bytes_per_token: bytesPerTok,
    effective_kv_tokens: effectiveKvToks,
    weights_gb: Number(weightsGb.toFixed(3)),
    kv_cache_gb: Number(hbmKvGb.toFixed(4)),
    offloaded_kv_gb: Number(offloadedKvGb.toFixed(4)),
    hbm_capacity_gb: hw.hbm_capacity_gb,
    fits_hbm: fitsHbm,
    max_concurrent_seqs: maxConcurrent,
    arithmetic_intensity_flops_per_byte: Number(ai.toFixed(3)),
    ridge_point_flops_per_byte: Number(ridge.toFixed(2)),
    regime,
    cpu_offload_bound: cpuOffloadBound,
    est_tpot_ms: Number((stepTime * 1000).toFixed(3)),
    est_throughput_tok_s: Number(throughput.toFixed(2)),
    cost_per_1m_tokens_usd: Number(costPer1M.toFixed(4)),
  };
}

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
    },
  });
}

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") return jsonResponse({ ok: true }, 204);
    const url = new URL(request.url);
    try {
      if (url.pathname === "/health" || url.pathname === "/") {
        return jsonResponse({
          ok: true,
          service: "kv-roofline-api",
          version: "0.3.0",
          endpoints: ["GET /health", "GET /presets", "POST /simulate", "POST /batch", "POST /recommend"],
          explorer: "https://themoonlightlabs.github.io/kv-roofline/",
          repo: "https://github.com/TheMoonlightLabs/kv-roofline",
        });
      }
      if (url.pathname === "/presets") {
        return jsonResponse({
          ok: true,
          models: MODEL_PRESETS,
          hardware: HARDWARE_PRESETS,
          kv_dtypes: Object.keys(KV_DTYPE_BYTES),
        });
      }
      if (url.pathname === "/simulate" && request.method === "POST") {
        const body = await request.json();
        return jsonResponse({ ok: true, result: simulate(body) });
      }
      if (url.pathname === "/batch" && request.method === "POST") {
        const body = await request.json();
        const configs = Array.isArray(body?.configs) ? body.configs : [];
        if (configs.length === 0 || configs.length > 50) {
          throw new Error("configs must be an array of 1..50 simulation objects");
        }
        const results = configs.map((cfg) => simulate(cfg));
        const fitting = results.filter((r) => r.fits_hbm).sort((a, b) => a.cost_per_1m_tokens_usd - b.cost_per_1m_tokens_usd);
        return jsonResponse({
          ok: true,
          count: results.length,
          fitting_count: fitting.length,
          oom_count: results.length - fitting.length,
          optimal_fitting: fitting[0] || null,
          results,
        });
      }
      if (url.pathname === "/recommend" && request.method === "POST") {
        const body = await request.json();
        const model = body?.model || "qwen3-4b";
        const results = [];
        for (const hw of Object.keys(HARDWARE_PRESETS)) {
          for (const kv_dtype of ["bf16", "fp8", "int4", "2kb_shared"]) {
            results.push(simulate({ ...body, model, hw, kv_dtype }));
          }
        }
        const fitting = results.filter((r) => r.fits_hbm).sort((a, b) => a.cost_per_1m_tokens_usd - b.cost_per_1m_tokens_usd);
        return jsonResponse({
          ok: true,
          model,
          evaluated_configs: results.length,
          fitting_configs: fitting.length,
          top_recommendations: fitting.slice(0, 5),
        });
      }
      return jsonResponse({ ok: false, error: "Not found. Use GET /health, GET /presets, POST /simulate, POST /batch, or POST /recommend" }, 404);
    } catch (err) {
      return jsonResponse({ ok: false, error: err.message || "Bad request" }, 400);
    }
  },
};
