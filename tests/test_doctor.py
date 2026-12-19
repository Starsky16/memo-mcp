"""memo_doctor（工程记忆体检）最小测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import doctor  # noqa: E402

FM = "---\ndescription: 测试文档\n---\n\n"
BODY = "# A\n\n## 关键坑\n\n- 坑一\n"


class DoctorTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.code = self.tmp / "code"
        self.eng = self.code / "eng"
        (self.eng / "memory" / "repos").mkdir(parents=True)
        (self.eng / "rules").mkdir(parents=True)
        (self.code / "A" / ".git").mkdir(parents=True)
        (self.code / "personal" / "journal").mkdir(parents=True)
        self._old = os.environ.get("MEMO_ENGINEERING_DIR")
        os.environ["MEMO_ENGINEERING_DIR"] = "eng"
        self._write("eng/memory/repos/A.md", FM + BODY)

    def tearDown(self):
        if self._old is None:
            os.environ.pop("MEMO_ENGINEERING_DIR", None)
        else:
            os.environ["MEMO_ENGINEERING_DIR"] = self._old
        self._tmp.cleanup()

    def _write(self, rel: str, text: str) -> None:
        p = self.code / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def test_clean_report(self):
        rep = doctor.report(str(self.code))
        self.assertTrue(rep["ok"], rep["issues"])
        self.assertEqual(rep["docs"], 1)
        self.assertEqual(rep["repos"], 1)
        self.assertEqual(rep["repoDirs"], 1)

    def test_missing_description_and_oversize(self):
        self._write("eng/memory/repos/B.md", "# B\n\n## 坑\n\n- x\n")
        self._write("eng/memory/repos/C.md", FM + "x" * 20500)
        rep = doctor.report(str(self.code))
        self.assertFalse(rep["ok"])
        self.assertTrue(any("缺 description" in i for i in rep["issues"]), rep["issues"])
        self.assertTrue(any("超上限" in i for i in rep["issues"]), rep["issues"])

    def test_repo_without_dir_not_reported_dir_without_memory_reported(self):
        self._write("eng/memory/repos/Ghost.md", FM + BODY)
        (self.code / "lonely" / ".git").mkdir(parents=True)
        rep = doctor.report(str(self.code))
        self.assertFalse(any("有记忆无仓库" in i for i in rep["issues"]), rep["issues"])
        self.assertTrue(any("有 .git 无记忆文件" in i for i in rep["issues"]), rep["issues"])

    def test_personal_scope_skipped(self):
        self._write("personal/memory/01.md", "# 私人\n\n- 无 description\n")
        rep = doctor.report(str(self.code))
        self.assertTrue(rep["ok"], rep["issues"])


if __name__ == "__main__":
    unittest.main()
