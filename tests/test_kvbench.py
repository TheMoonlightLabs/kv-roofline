import json
import os
import sys
import unittest
from io import StringIO
from unittest.mock import patch

# Ensure src is on sys.path even when tests are executed directly without PYTHONPATH=src
_SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from kvbench.cli import main
from kvbench.roofline import (
    HARDWARE_PRESETS,
    MODEL_PRESETS,
    audit_cache_cost,
    kv_bytes_per_token,
    run_benchmark_suite,
    simulate_kv_workload,
)


class TestKVRoopline(unittest.TestCase):
    def test_kv_bytes_per_token_llama_and_qwen3(self):
        # Llama-3-8B: 2 * 32 * 8 * 128 * 2 = 131,072 bytes (128 KiB)
        self.assertEqual(kv_bytes_per_token(MODEL_PRESETS["llama-3-8b"]), 131072)
        # Qwen3-4B (arXiv:2612.40502): 2 * 36 * 8 * 128 * 2 = 147,456 bytes (~147 KB/tok)
        self.assertEqual(kv_bytes_per_token(MODEL_PRESETS["qwen3-4b"]), 147456)
        # 2KB shared cross-layer code (arXiv:2612.40502): 72x compression on Qwen3-4B
        self.assertEqual(kv_bytes_per_token(MODEL_PRESETS["qwen3-4b"], kv_dtype="2kb_shared"), 2048)

    def test_deepseek_v3_mla_compression(self):
        # DeepSeek-V3 MLA: 61 * (512 + 64) * 2 = 70,272 bytes/tok (smaller than Llama-3-8B GQA!)
        mla_bytes = kv_bytes_per_token(MODEL_PRESETS["deepseek-v3"])
        self.assertEqual(mla_bytes, 70272)
        self.assertLess(mla_bytes, kv_bytes_per_token(MODEL_PRESETS["llama-3-8b"]))

    def test_prefix_sharing_reduces_kv_cache(self):
        m = MODEL_PRESETS["llama-3-8b"]
        hw = HARDWARE_PRESETS["h100-sxm"]
        no_share = simulate_kv_workload(m, hw, batch_size=16, prompt_len=2048, gen_len=256, prefix_share_ratio=0.0)
        half_share = simulate_kv_workload(m, hw, batch_size=16, prompt_len=2048, gen_len=256, prefix_share_ratio=0.5)
        self.assertLess(half_share["kv_cache_gb"], no_share["kv_cache_gb"])
        self.assertGreater(half_share["est_throughput_tok_s"], no_share["est_throughput_tok_s"])

    def test_oom_detection_and_2kb_unlock(self):
        # Qwen3-4B on 24GB L4 at 32k context: bf16 OOMs at small batch, 2kb_shared unlocks large batch
        m = MODEL_PRESETS["qwen3-4b"]
        hw = HARDWARE_PRESETS["l4-24gb"]
        bf16 = simulate_kv_workload(m, hw, batch_size=8, prompt_len=32768, gen_len=256, kv_dtype="bf16")
        shared_2kb = simulate_kv_workload(m, hw, batch_size=8, prompt_len=32768, gen_len=256, kv_dtype="2kb_shared")
        self.assertFalse(bf16["fits_hbm"])
        self.assertTrue(shared_2kb["fits_hbm"])
        self.assertGreater(shared_2kb["max_concurrent_seqs"], bf16["max_concurrent_seqs"] * 20)

    def test_cpu_offload_bottleneck_detection(self):
        m = MODEL_PRESETS["llama-3-70b"]
        hw = HARDWARE_PRESETS["h100-sxm"]
        res = simulate_kv_workload(
            m, hw, batch_size=16, prompt_len=32768, gen_len=256, kv_dtype="bf16", cpu_offload_ratio=0.8
        )
        self.assertTrue(res["cpu_offload_bound"])
        self.assertEqual(res["regime"], "pcie-offload-bound")

    def test_cli_json_output_and_suite_determinism(self):
        out = StringIO()
        with patch("sys.stdout", out):
            rc = main(["run", "--model", "llama-3-8b", "--hw", "h100-sxm", "--batch", "8", "--format", "json"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["model"], "llama-3-8b")
        self.assertEqual(data["regime"], "memory-bound")
        self.assertEqual(run_benchmark_suite(), run_benchmark_suite())

    def test_audit_cache_cost_parity(self):
        audit = audit_cache_cost("claude-sonnet", 500.0, 50.0, 0.72, 1.5)
        self.assertEqual(audit["direct_api_uncached_usd"], 2250.0)
        self.assertEqual(audit["direct_api_cached_usd"], 1383.0)
        self.assertEqual(audit["monthly_cloud_markup_waste_usd"], 691.5)
        self.assertLess(audit["self_hosted_est_usd"], audit["direct_api_cached_usd"])

    def test_multi_gpu_tensor_parallelism(self):
        m = MODEL_PRESETS["deepseek-v3"]
        hw = HARDWARE_PRESETS["h200-sxm"]
        single = simulate_kv_workload(m, hw, batch_size=16, prompt_len=32768, gen_len=256, kv_dtype="fp8", tp_size=1)
        tp16 = simulate_kv_workload(m, hw, batch_size=16, prompt_len=32768, gen_len=256, kv_dtype="fp8", tp_size=16)
        self.assertFalse(single["fits_hbm"])
        self.assertTrue(tp16["fits_hbm"])
        self.assertEqual(tp16["hbm_capacity_gb"], 2256.0)
        self.assertGreater(tp16["est_throughput_tok_s"], single["est_throughput_tok_s"] * 10)


if __name__ == "__main__":
    unittest.main()
