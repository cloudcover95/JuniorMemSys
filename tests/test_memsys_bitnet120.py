"""Tests pinning the memsys_bitnet120 bench findings (stdlib only)."""
import json, pathlib, unittest
R = json.loads((pathlib.Path(__file__).parent.parent / "bench/results/memsys_bitnet120.json").read_text())

class TestMemsysBitnet120(unittest.TestCase):
    def test_canonical_hold_reproduced(self):
        self.assertEqual(R["same_domain_at5"]["canonical_trit_measured"], 0.5209)
    def test_tanimoto_rerank_beats_canonical(self):
        self.assertEqual(R["same_domain_at5"]["two_stage_tanimoto_rerank"], 0.5315)
    def test_circumference_rerank_falsified(self):
        self.assertLess(R["same_domain_at5"]["two_stage_circumference_rerank"], 0.5209)
    def test_embedding_i2s_8x(self):
        e = R["weights_3b_4b"]["embedding_table_bytes"]
        self.assertEqual(e["fp16"] // e["i2s"], 8)
    def test_index_bytes(self):
        self.assertEqual(R["weights_3b_4b"]["memsys_index_bytes_5445"]["i2s_dim64_B"], 87120)

if __name__ == "__main__":
    unittest.main()
