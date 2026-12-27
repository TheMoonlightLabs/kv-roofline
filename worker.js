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

const round2 = (x) => Math.round(x * 100) / 100;
const round3 = (x) => Math.round(x * 1000) / 1000;
const round4 = (x) => Math.round(x * 10000) / 10000;
const TEXT_ENCODER = new TextEncoder();
const HEX_BYTES = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, "0"));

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
  const tpSize = Math.max(1, Math.floor(Number(params.tp_size ?? 1)));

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
  const clusterHbmGb = hw.hbm_capacity_gb * tpSize;
  const availKvHbmGb = Math.max(0, clusterHbmGb * 0.9 - weightsGb);
  const fitsHbm = weightsGb + hbmKvGb <= clusterHbmGb * 0.9;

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

  const memTime = totalHbmRead / (hw.hbm_bandwidth_gbps * tpSize * 1e9);
  const compTime = decodeFlops / (hw.peak_tflops_fp16 * tpSize * 1e12);
  const offloadTime = (kvReadBytes * cpuOffload) / (hw.pcie_bw_gbps * tpSize * 1e9);
  const cpuOffloadBound = offloadTime > Math.max(memTime, compTime);
  const stepTime = Math.max(memTime, compTime, offloadTime);
  const regime = cpuOffloadBound ? "pcie-offload-bound" : compTime >= memTime ? "compute-bound" : "memory-bound";
  const throughput = batchSize / Math.max(stepTime, 1e-9);
  const costPer1M = ((hw.hourly_usd * tpSize) / Math.max(throughput * 3600, 1.0)) * 1e6;

  return {
    model: model.name,
    attention_type: model.attention_type,
    hardware: hw.name,
    tp_size: tpSize,
    kv_dtype: kvDtype,
    batch_size: batchSize,
    prompt_len: promptLen,
    gen_len: genLen,
    prefix_share_ratio: prefixShare,
    cpu_offload_ratio: cpuOffload,
    kv_bytes_per_token: bytesPerTok,
    effective_kv_tokens: effectiveKvToks,
    weights_gb: round3(weightsGb),
    kv_cache_gb: round4(hbmKvGb),
    offloaded_kv_gb: round4(offloadedKvGb),
    hbm_capacity_gb: clusterHbmGb,
    fits_hbm: fitsHbm,
    max_concurrent_seqs: maxConcurrent,
    arithmetic_intensity_flops_per_byte: round3(ai),
    ridge_point_flops_per_byte: round2(ridge),
    regime,
    cpu_offload_bound: cpuOffloadBound,
    est_tpot_ms: round3(stepTime * 1000),
    est_throughput_tok_s: round2(throughput),
    cost_per_1m_tokens_usd: round4(costPer1M),
  };
}

const API_PRICING_PER_1M = {
  "claude-sonnet": { input: 3.0, output: 15.0, cache_read: 0.30, cache_write: 3.75 },
  "claude-opus": { input: 15.0, output: 75.0, cache_read: 1.50, cache_write: 18.75 },
  "gpt-4o": { input: 2.50, output: 10.0, cache_read: 1.25, cache_write: 2.50 },
  "gemini-2.5-pro": { input: 1.25, output: 10.0, cache_read: 0.31, cache_write: 1.25 },
};

function auditCacheCost(params) {
  const tier = String(params.model_tier || "claude-sonnet");
  const pricing = API_PRICING_PER_1M[tier];
  if (!pricing) throw new Error(`Unknown model_tier: ${tier}. Choose from ${Object.keys(API_PRICING_PER_1M).join(", ")}`);

  const inputM = Number(params.monthly_input_tokens_m ?? 500);
  const outputM = Number(params.monthly_output_tokens_m ?? 50);
  const hitRate = Number(params.cache_hit_rate ?? 0.72);
  const markup = Number(params.cloud_markup_multiplier ?? 1.5);
  if (inputM < 0 || outputM < 0 || hitRate < 0 || hitRate > 1 || markup < 1.0) {
    throw new Error("Invalid audit parameters");
  }

  const directUncached = inputM * pricing.input + outputM * pricing.output;
  const cachedInputCost = inputM * (hitRate * pricing.cache_read + (1 - hitRate) * pricing.cache_write);
  const directCached = cachedInputCost + outputM * pricing.output;
  const cloudWrappedCached = directCached * markup;
  const cloudWrappedUncached = directUncached * markup;

  const selfModel = String(params.self_host_model || "llama-3-8b");
  const selfHw = String(params.self_host_hw || "h100-sxm");
  const selfKv = String(params.kv_dtype || "fp8");
  const sim = simulate({
    model: selfModel,
    hw: selfHw,
    kv_dtype: selfKv,
    batch_size: 16,
    prompt_len: 8192,
    gen_len: 512,
    prefix_share_ratio: hitRate,
  });
  const selfHostedMonthly = (inputM + outputM) * sim.cost_per_1m_tokens_usd;

  const options = [
    { option: "direct_api_cached", monthly_usd: Number(directCached.toFixed(2)) },
    { option: "cloud_wrapped_cached", monthly_usd: Number(cloudWrappedCached.toFixed(2)) },
    { option: `self_hosted_${selfModel}_${selfHw}_${selfKv}`, monthly_usd: Number(selfHostedMonthly.toFixed(2)) },
  ].sort((a, b) => a.monthly_usd - b.monthly_usd);

  return {
    model_tier: tier,
    monthly_input_tokens_m: inputM,
    monthly_output_tokens_m: outputM,
    cache_hit_rate: hitRate,
    cloud_markup_multiplier: markup,
    direct_api_uncached_usd: Number(directUncached.toFixed(2)),
    direct_api_cached_usd: Number(directCached.toFixed(2)),
    cloud_wrapped_uncached_usd: Number(cloudWrappedUncached.toFixed(2)),
    cloud_wrapped_cached_usd: Number(cloudWrappedCached.toFixed(2)),
    self_hosted_est_usd: Number(selfHostedMonthly.toFixed(2)),
    monthly_savings_from_caching_usd: Number((directUncached - directCached).toFixed(2)),
    caching_bill_reduction_pct: Number((((directUncached - directCached) / Math.max(directUncached, 1e-9)) * 100).toFixed(1)),
    monthly_cloud_markup_waste_usd: Number((cloudWrappedCached - directCached).toFixed(2)),
    cheapest_option: options[0].option,
    ranked_options: options,
  };
}

const SEEN_NONCES = new Set();

function requireFailClosedX402(request, endpoint, priceUsd) {
  const header = request.headers.get("X-PAYMENT") || request.headers.get("x-payment");
  const paymentReq = {
    x402Version: 1,
    error: "Payment Required (fail-closed x402 gate)",
    accepts: [
      {
        scheme: "exact",
        network: "base",
        asset: "USDC",
        maxAmountRequired: String(priceUsd),
        resource: endpoint,
        payTo: "0x000000000000000000000000000000000000dEaD",
      },
    ],
  };
  if (!header) {
    return jsonResponse({ ...paymentReq, reason: "Missing X-PAYMENT header" }, 402);
  }
  let parsed;
  try {
    const raw = header.trim().startsWith("{") ? header : atob(header.trim());
    parsed = JSON.parse(raw);
  } catch {
    return jsonResponse({ ...paymentReq, reason: "Malformed X-PAYMENT encoding" }, 402);
  }
  const { scheme, network, asset, amount, nonce, validBefore, signature } = parsed || {};
  const nowSec = Math.floor(Date.now() / 1000);
  if (
    scheme !== "exact" ||
    network !== "base" ||
    asset !== "USDC" ||
    Number(amount) < priceUsd ||
    !nonce ||
    typeof nonce !== "string" ||
    SEEN_NONCES.has(nonce) ||
    !Number.isFinite(Number(validBefore)) ||
    Number(validBefore) <= nowSec ||
    typeof signature !== "string" ||
    !/^[0-9a-f]{64}$/i.test(signature)
  ) {
    return jsonResponse({ ...paymentReq, reason: "Invalid, expired, replayed, or unverified X-PAYMENT proof" }, 402);
  }
  // Fail-closed: no facilitator secret configured in stateless edge worker -> reject all unverified signatures
  return jsonResponse({ ...paymentReq, reason: "Fail-closed: facilitator cryptographic verification failed" }, 402);
}

async function sha256Hex(obj) {
  const data = TEXT_ENCODER.encode(JSON.stringify(obj));
  const hashBuf = await crypto.subtle.digest("SHA-256", data);
  const bytes = new Uint8Array(hashBuf);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) hex += HEX_BYTES[bytes[i]];
  return hex;
}

const BASE_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Referrer-Policy": "no-referrer",
};

const STATIC_CACHE_HEADERS = {
  ...BASE_HEADERS,
  "Cache-Control": "public, max-age=300, stale-while-revalidate=60",
};

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: BASE_HEADERS });
}

const STATIC_X402_JSON = JSON.stringify({
  x402Version: 1,
  service: "kv-roofline-api",
  tiers: {
    free: ["GET /health", "GET /presets", "POST /simulate"],
    x402: [
      { endpoint: "POST /batch", price_usd: 0.005, asset: "USDC", network: "base" },
      { endpoint: "POST /recommend", price_usd: 0.005, asset: "USDC", network: "base" },
    ],
    pro: { price_usd_monthly: 49, description: "GPU-cluster capacity & CI/CD cost-regression reports" },
  },
});

const STATIC_HEALTH_JSON = JSON.stringify({
  ok: true,
  service: "kv-roofline-api",
  version: "0.4.5",
  prop2_sha256_proofs: true,
  endpoints: ["GET /health", "GET /presets", "GET /.well-known/x402", "POST /simulate", "POST /batch", "POST /recommend", "POST /audit-cache-cost"],
  explorer: "https://themoonlightlabs.github.io/kv-roofline/",
  repo: "https://github.com/TheMoonlightLabs/kv-roofline",
});

const STATIC_PRESETS_JSON = JSON.stringify({
  ok: true,
  models: MODEL_PRESETS,
  hardware: HARDWARE_PRESETS,
  kv_dtypes: Object.keys(KV_DTYPE_BYTES),
});

export default {
  async fetch(request) {
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: BASE_HEADERS });
    const url = new URL(request.url);
    try {
      if (url.pathname === "/.well-known/x402") {
        return new Response(STATIC_X402_JSON, { status: 200, headers: STATIC_CACHE_HEADERS });
      }
      if (url.pathname === "/health" || url.pathname === "/") {
        return new Response(STATIC_HEALTH_JSON, { status: 200, headers: STATIC_CACHE_HEADERS });
      }
      if (url.pathname === "/presets") {
        return new Response(STATIC_PRESETS_JSON, { status: 200, headers: STATIC_CACHE_HEADERS });
      }
      if (url.pathname === "/simulate" && request.method === "POST") {
        const body = await request.json();
        const result = simulate(body);
        const sha256_proof = await sha256Hex(result);
        return jsonResponse({ ok: true, sha256_proof, result });
      }
      if (url.pathname === "/batch" && request.method === "POST") {
        const payErr = requireFailClosedX402(request, "/batch", 0.005);
        if (payErr) return payErr;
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
        const payErr = requireFailClosedX402(request, "/recommend", 0.005);
        if (payErr) return payErr;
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
      if (url.pathname === "/audit-cache-cost" && request.method === "POST") {
        const body = await request.json();
        const audit = auditCacheCost(body);
        const sha256_proof = await sha256Hex(audit);
        return jsonResponse({ ok: true, sha256_proof, audit });
      }
      return jsonResponse({ ok: false, error: "Not found. Use GET /health, GET /presets, GET /.well-known/x402, POST /simulate, POST /batch, POST /recommend, or POST /audit-cache-cost" }, 404);
    } catch (err) {
      return jsonResponse({ ok: false, error: err.message || "Bad request" }, 400);
    }
  },
};
