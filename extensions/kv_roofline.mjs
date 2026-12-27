// KV-Roofline Pi Extension — Native LLM KV-Cache & Serving Capacity Tool
// Calls live KV-Roofline v0.4.2 API (art-14) with prop-2 SHA-256 proofs.

export default function kvRooflineExtension(pi) {
  pi.registerTool({
    name: "kv_roofline_simulate",
    label: "KV-Roofline Simulate",
    description:
      "Simulate LLM KV-cache memory, OOM cliff, max concurrent sequences, and $/1M-token cost via live KV-Roofline API (arXiv:2612.40502 & 2612.40458).",
    parameters: {
      type: "object",
      properties: {
        model: { type: "string", description: "Model preset (qwen3-4b, llama-3-8b, llama-3-70b, qwen-2.5-32b, deepseek-v3, mistral-7b)" },
        hw: { type: "string", description: "GPU preset (l4-24gb, rtx-4090, l40s, a100-80gb, h100-sxm, h200-sxm, b200-sxm)" },
        tp_size: { type: "number", description: "Multi-GPU tensor parallelism degree (1, 2, 4, 8, 16)" },
        kv_dtype: { type: "string", description: "KV precision (bf16, fp8, int4, 2kb_shared)" },
        batch_size: { type: "number", description: "Concurrent batch size" },
        prompt_len: { type: "number", description: "Prompt length in tokens" },
        gen_len: { type: "number", description: "Generated output length in tokens" },
        prefix_share_ratio: { type: "number", description: "Prefix sharing hit rate (0.0..1.0)" },
      },
      required: ["model", "hw"],
    },
    async execute(_toolCallId, params) {
      const resp = await fetch("https://an-maya-kv-roofline-api.moonlightlabs.workers.dev/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params || {}),
      });
      const data = await resp.json();
      return {
        content: [{ type: "text", text: JSON.stringify(data, null, 2) }],
        details: data,
      };
    },
  });
}
