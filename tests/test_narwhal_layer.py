import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "junior_memsys_suite"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))
try:
    import narwhal_layer as nl
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "core"))
    import narwhal_layer as nl

class NarwhalLayer(unittest.TestCase):
    def test_gaia_ms(self):
        self.assertEqual(nl.pack_gaia([0,1,-1,0]), 0x24)
        self.assertEqual(nl.pack_ms([0,1,-1,0]), 0x49)
    def test_planes6_candidate7_no_flip(self):
        inv = nl.inventory()
        self.assertEqual(len(inv["planes"]), 6)
        self.assertEqual(inv["candidate_plane"], "narwhal")
        self.assertEqual(inv["candidate_plane_index"], 7)
        self.assertFalse(inv["registry_flip"])
        with self.assertRaises(ValueError):
            nl.descriptor({"plane": "narwhal"})
    def test_anchor_present_mask(self):
        row = [0]*64; row[5] = 900; row[9] = -900
        self.assertEqual(nl.anchor(row), 5)
        mask = [1]*64; mask[5] = 0
        self.assertEqual(nl.anchor(row, mask), 9)
        self.assertIsNone(nl.anchor([0]*64))
    def test_index_recall_layer_depth(self):
        layer = nl.NarwhalLayer()
        row = [1000]*64
        r1 = layer.index_record({"id":"a","tier":"short",
                                 "plane":"os","row":row})
        r2 = layer.index_record({"id":"b","tier":"long",
                                 "plane":"vault","row":row})
        self.assertEqual((r1["layer_depth"], r2["layer_depth"]), (1, 2))
        q = layer.recall(row, r1["anchor"])
        self.assertTrue(q["recalled"]); self.assertEqual(q["cells_read"], 1)
        self.assertEqual(layer.layer(0)["ids"], ["a", "b"])
    def test_recall_deny_logged(self):
        layer = nl.NarwhalLayer()
        layer.index_record({"id":"a","row":[1000]*64})
        q = layer.recall([-1000]*64, 0)
        self.assertFalse(q["recalled"])
        self.assertEqual(layer.deny_log[-1]["path"], "recall.0")
        q2 = layer.recall([1000]*64, 63)
        self.assertFalse(q2["recalled"])
        self.assertEqual(len(layer.deny_log), 2)
    def test_ring_outside_phase(self):
        for phase in (None, "a", 7):
            self.assertEqual(nl.ring_classify(1, phase), "etched")
            self.assertEqual(nl.ring_classify(0, phase), "photon")
            self.assertEqual(nl.ring_classify(-1, phase), "held")
    def test_palace_ledger(self):
        layer = nl.NarwhalLayer()
        layer.index_record({"id":"a","tier":"episodic",
                            "plane":"stock","row":[1000]*64})
        p = layer.palace()
        self.assertEqual(p["tiers"]["episodic"], 1)
        self.assertEqual(p["planes"]["stock"], 1)
        self.assertFalse(p["registry_flip"])
        self.assertTrue(layer.ledger()["close_linked"])
    def test_script_refused_and_deny(self):
        with self.assertRaises(ValueError):
            nl.script([{"op": "registry_flip"}])
        with self.assertRaises(ValueError):
            nl.script([{"op": "index", "row": [1.5]*64}])
        r = nl.script([{"op":"index","id":"a"},
                       {"op":"recall","anchor":0},
                       {"op":"ring","margin":0},
                       {"op":"palace"},{"op":"status"}])
        self.assertEqual(r["denominator"], 5)
        self.assertEqual(r["silent_deny"], 0)
        self.assertEqual(r["etched"] + r["photon"] + r["held"], 5)
    def test_bench_close_deterministic(self):
        b1, b2 = nl.bench(), nl.bench()
        self.assertEqual(b1["close"], b2["close"])
        self.assertEqual(b1["etched"] + b1["photon"] + b1["held"], 400)
        self.assertEqual(b1["recalled"], b1["recall_denominator"])
        self.assertLess(b1["touch_cells"], b1["rescan_cells"])
        self.assertFalse(b1["registry_flip"])

if __name__ == "__main__":
    unittest.main()
