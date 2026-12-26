import json
import unittest
from io import StringIO
from unittest.mock import patch

from kvbench.roofline import HARDWARE_PRESETS, MODEL_PRESETS, kv_bytes_per_token, simulate_kv_workload
from kvbench.cli import main


class TestKVRoopline(unittest.TestCase):
    def test_kv_bytes_per_token(self):
        m = MODEL_PRESETS["llama-3-8b"]
        # 2 * 32 * 8 * 128 * 2 = 131072 bytes (128 KiB)
        self.assertEqual(kv_bytes_per_token(m), 131072)

    def test_prefix_sharing_reduces_kv_cache(self):
        m = MODEL_PRESETS["llama-3-8b"]
        hw = HARDWARE_PRESETS["h100-sxm"]
        no_share = simulate_kv_workload(m, hw, batch_size=16, prompt_len=2048, gen_len=256, prefix_share_ratio=0.0)
        half_share = simulate_kv_workload(m, hw, batch_size=16, prompt_len=2048, gen_len=256, prefix_share_ratio=0.5)
        self.assertLess(half_share["kv_cache_gb"], no_share["kv_cache_gb"])
        self.assertGreater(half_share["est_throughput_tok_s"], no_share["est_throughput_tok_s"])

    def test_oom_detection(self):
        m = MODEL_PRESETS["llama-3-70b"]
        hw = HARDWARE_PRESETS["rtx-4090"]
        res = simulate_kv_workload(m, hw, batch_size=64, prompt_len=4096, gen_len=512)
        self.assertFalse(res["fits_hbm"])

    def test_cli_json_output(self):
        out = StringIO()
        with patch("sys.stdout", out):
            rc = main(["run", "--model", "llama-3-8b", "--hw", "h100-sxm", "--batch", "8", "--format", "json"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["model"], "llama-3-8b")
        self.assertEqual(data["regime"], "memory-bound")


if __name__ == "__main__":
    unittest.main()
