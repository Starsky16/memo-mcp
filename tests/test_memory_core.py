"""memory_core 最小冒烟：建库、写入、BM25 检索、ref 编解码。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import memory_core as mc  # noqa: E402


class MemoryCoreSmokeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = mc.MemoryStore(
            str(Path(self._tmp.name) / "memories.db"),
            schema_path=str(ROOT / "schema.sql"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_add_search_and_ref(self):
        text = "用户喜欢在早上喝乌龙茶"
        mid = self.store.add(mc.MemoryInput(
            text=text, tier="L1", scope="global", no_decay=True))
        self.assertIsInstance(mid, int)
        hits = self.store.search("早上喝乌龙茶", top_k=5)
        self.assertTrue(any(h.id == mid for h in hits))
        self.assertIsNotNone(self.store.get_memory(mid))

        ref = mc.memory_ref(mid, text)
        parsed = mc.decode_memory_ref(ref)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed[0], mid)
        self.assertGreaterEqual(self.store.stats()["memories"], 1)


if __name__ == "__main__":
    unittest.main()
