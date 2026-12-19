"""md_index：切节、入库、幂等、增量、检索与 marker 的最小测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import md_index  # noqa: E402
import memory_core as mc  # noqa: E402


class MdIndexTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.code = self.tmp / "code"
        self.eng = self.code / "eng"
        self.personal = self.code / "personal"
        (self.eng / "memory" / "repos").mkdir(parents=True)
        (self.eng / "rules").mkdir(parents=True)
        (self.personal / "memory").mkdir(parents=True)
        (self.personal / "journal").mkdir(parents=True)
        self._old_env = {k: os.environ.get(k) for k in
                         ("MEMO_ENGINEERING_DIR", "MEMO_PERSONAL_DIR")}
        os.environ["MEMO_ENGINEERING_DIR"] = "eng"
        os.environ["MEMO_PERSONAL_DIR"] = "personal"
        self._write("eng/memory/repos/A.md",
                    "---\ndescription: 测试仓\n---\n\n"
                    "# A\n\n## 关键坑\n\n- 这里有个奇怪的错误\n")
        self._write("eng/memory/repos/A.log.md",
                    "# A.log\n\n## 2026-12-01\n\n- 那天做了件事\n")
        self._write("eng/rules/core.md", "# core\n\n## 安全\n\n- 密钥不许读\n")
        self._write("personal/memory/01-identity.md",
                    "# 身份\n\n## 事实\n\n- 喜欢喝牛奶\n")
        self._write("personal/journal/2026-12.md",
                    "# 日志\n\n## 2026-12-01\n\n- 今天测试\n")
        self.store = mc.MemoryStore(
            str(self.tmp / "memories.db"), schema_path=str(ROOT / "schema.sql"))
        self.conv_id = self.store.add(mc.MemoryInput(
            text="对话记忆里也提到密钥", tier="L1", scope="global", no_decay=True))

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        path = self.code / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_split_sections_and_tiers(self):
        doc = {
            "rel": "memory/repos/X.md", "scope": "repo:X", "kind": "status",
            "body": "# X\n\n## 硬性约束\n\n- 约束一\n\n### 子标题\n\n- 子内容\n\n## 关键坑\n\n- 坑一",
        }
        secs = md_index.split_sections(doc)
        self.assertEqual([s["heading"] for s in secs], ["", "硬性约束", "关键坑"])
        self.assertIn("子内容", secs[1]["text"])
        self.assertIn("## 硬性约束", secs[1]["text"])
        self.assertEqual(md_index.tier_of("log"), "L3")
        self.assertEqual(md_index.tier_of("history"), "L3")
        self.assertEqual(md_index.tier_of("journal"), "L3")
        self.assertEqual(md_index.tier_of("status"), "L1")
        self.assertEqual(md_index.tier_of("rule"), "L1")

        long_doc = {
            "rel": "memory/repos/Y.md", "scope": "repo:Y", "kind": "status",
            "body": "## 很长的一节\n\n" + "\n\n".join("x" * 400 for _ in range(10)),
        }
        long_secs = md_index.split_sections(long_doc)
        self.assertGreater(len(long_secs), 1)
        self.assertTrue(all(len(s["text"]) <= md_index.MAX_SECTION_CHARS + 50
                            for s in long_secs))

    def test_rebuild_idempotent_and_search(self):
        res = md_index.rebuild(self.store, str(self.code), with_vectors=False)
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["sections"], 10)
        rows = md_index.list_md_rows(self.store)
        self.assertIn("status", {r["kind"] for r in rows})
        self.assertIn("log", {r["kind"] for r in rows})
        self.assertIn("rule", {r["kind"] for r in rows})
        self.assertIn("prose", {r["kind"] for r in rows})
        self.assertIn("journal", {r["kind"] for r in rows})

        md_ids = [r["id"] for r in rows]
        placeholders = ",".join("?" * len(md_ids))
        half_lives = self.store.conn.execute(
            f"SELECT half_life_days FROM memory WHERE id IN ({placeholders})", md_ids,
        ).fetchall()
        self.assertTrue(all(r["half_life_days"] is None for r in half_lives))

        personal = [r for r in rows if r["scope"] == "personal"]
        self.assertTrue(personal)
        for r in personal:
            vis = self.store.conn.execute(
                "SELECT visibility FROM memory WHERE id=?", (r["id"],)).fetchone()
            self.assertEqual(vis["visibility"], "owner_only")

        # 重建不能碰对话记忆
        self.assertIsNotNone(self.store.get_memory(self.conv_id))
        before = self.store.conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
        md_index.rebuild(self.store, str(self.code), with_vectors=False)
        after = self.store.conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
        self.assertEqual(before, after)

        hits = md_index.search(self.store, "密钥", limit=10)
        self.assertIsNotNone(hits)
        self.assertTrue(any("密钥" in h["text"] for h in hits))
        self.assertTrue(all(h["rel"] in {r["rel"] for r in rows} for h in hits))

        hits = md_index.search(self.store, "牛奶", scope="personal", limit=10)
        self.assertIsNotNone(hits)
        self.assertTrue(any("牛奶" in h["text"] for h in hits))

        hits = md_index.search(self.store, "密钥", kind="rule", limit=10)
        self.assertIsNotNone(hits)
        self.assertTrue(all(h["kind"] == "rule" for h in hits))

        stats = md_index.stats(self.store)
        self.assertGreater(stats["total"], 0)
        self.assertTrue(all(not k.startswith("mdline:") for k in stats["byKind"]))

    def test_incremental_and_marker(self):
        first = md_index.rebuild_incremental(self.store, str(self.code), with_vectors=False)
        self.assertGreater(first["added"], 0)
        snap = first["snapshot"]
        second = md_index.rebuild_incremental(
            self.store, str(self.code), with_vectors=False, prev=snap)
        self.assertEqual(second["changed"], 0)
        self.assertEqual(second["added"], 0)

        path = self.eng / "memory" / "repos" / "A.md"
        path.write_text(path.read_text(encoding="utf-8") + "\n- 新增一条结论\n", encoding="utf-8")
        third = md_index.rebuild_incremental(
            self.store, str(self.code), with_vectors=False, prev=second["snapshot"])
        self.assertEqual(third["changed"], 1)
        self.assertGreaterEqual(third["added"], 1)

        home = self.tmp / "mcp-home"
        md_index.ensure_index(self.store, str(self.code), mcp_home=str(home))
        self.assertTrue(Path(md_index.marker_path(str(home))).exists())
        again = md_index.ensure_index(self.store, str(self.code), mcp_home=str(home))
        self.assertTrue(again.get("up_to_date"))

    def test_no_index_returns_none_and_dry_run_does_not_write(self):
        empty = mc.MemoryStore(
            str(self.tmp / "empty.db"), schema_path=str(ROOT / "schema.sql"))
        self.assertIsNone(md_index.search(empty, "密钥"))
        dry = md_index.rebuild(empty, str(self.code), dry_run=True)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(
            empty.conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
