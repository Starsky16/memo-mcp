"""memo_write：front matter 解析、追加与拆分零丢失测试。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import memo_write as mw  # noqa: E402


class MemoWriteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_frontmatter_insert_roundtrip(self):
        raw = ("---\ndescription: 测试记忆\n---\n\n"
               "# A\n\n## 关键坑\n\n- 坑一\n")
        meta = mw.parse_frontmatter(raw)
        self.assertEqual(meta["description"], "测试记忆")
        res = mw.insert_bullet(meta["body"], "关键坑", "坑二")
        self.assertTrue(res["ok"])
        self.assertIn("- 坑一", res["text"])
        self.assertIn("- 坑二", res["text"])

        target = self.tmp / "A.md"
        mw.write_memo(str(target), res["text"], meta=meta)
        got = mw.read_memo(str(target))
        self.assertTrue(got["exists"])
        self.assertEqual(got["meta"]["description"], "测试记忆")
        self.assertIn("- 坑一", got["body"])
        self.assertIn("- 坑二", got["body"])

    def test_append_log_entry_preserves_history(self):
        text = "# A\n\n## 2026-12-01\n\n- 旧事件\n"
        res = mw.append_log_entry(text, "2026-12-02", "新事件")
        self.assertTrue(res["ok"])
        out = res["text"]
        self.assertIn("- 旧事件", out)
        self.assertIn("## 2026-12-02", out)
        self.assertIn("- 新事件", out)

        res = mw.append_log_entry(out, "2026-12-02", "再加一条")
        self.assertTrue(res["ok"])
        self.assertEqual(res["text"].count("## 2026-12-02"), 1)
        self.assertIn("- 再加一条", res["text"])
        self.assertIn("- 新事件", res["text"])

    def test_split_plan_and_apply_keep_all_lines(self):
        original = (
            "---\ndescription: 拆分测试\n---\n\n"
            "# A\n\n"
            "## 关键坑\n\n- 坑一\n\n"
            "## 工程惯例\n\n- 惯例一\n\n"
            "## 历史归档\n\n"
            "| 序号 | 文件 | 摘要 | 大小 |\n"
            "| --- | --- | --- | --- |\n"
            "| 0 | `old.md` | 旧 | 1 |\n"
        )
        plan = mw.plan_split_history(original, name="A.md", move=["关键坑", "工程惯例"])
        self.assertEqual(len(plan["parts"]), 2)
        self.assertTrue(mw.verify_no_loss(original, plan)["ok"])

        rel = "memory/repos/A.md"
        target = self.tmp / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(original, encoding="utf-8")
        res = mw.apply_split(str(self.tmp), rel, move=["关键坑", "工程惯例"],
                             topic="旧事", summary="旧摘要")
        self.assertTrue(res["ok"], res)
        history = self.tmp / res["parts"][0]["rel"]
        self.assertTrue(history.exists())
        self.assertEqual(len(res["parts"]), 1)
        main_text = target.read_text(encoding="utf-8")
        history_text = history.read_text(encoding="utf-8")
        for line in ("- 坑一", "- 惯例一"):
            self.assertIn(line, history_text)
            self.assertNotIn(line, main_text)
        self.assertIn("# A", main_text)
        self.assertIn("## 历史归档", main_text)
        self.assertIn("A.history-01-旧事.md", main_text)
        self.assertIn("旧摘要", main_text)


if __name__ == "__main__":
    unittest.main()
