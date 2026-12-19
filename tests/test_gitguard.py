"""gitguard：staged 口径的 description / log 只追加 / 体积 / typechange 测试。"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gitguard  # noqa: E402

FM = "---\ndescription: 测试结论\n---\n\n"
BODY = "# A\n\n## 关键坑\n\n- 坑一\n"


class GitGuardTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._git("init", "-q")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test")
        self._git("commit", "-q", "--allow-empty", "-m", "init")

    def tearDown(self):
        self._tmp.cleanup()

    def _git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=self.root, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            self.fail(f"git {' '.join(args)} 失败：{proc.stderr}")
        return proc.stdout

    def _write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _stage_check(self, rel: str, text: str) -> dict:
        self._write(rel, text)
        self._git("add", rel)
        return gitguard.check(str(self.root))

    def test_status_requires_description_and_rejects_long(self):
        res = self._stage_check("memory/repos/A.md", BODY)
        self.assertFalse(res["ok"])
        self.assertTrue(any("description" in e["message"] for e in res["errors"]))
        self._git("reset", "-q")

        res = self._stage_check("memory/repos/B.md", FM + BODY)
        self.assertTrue(res["ok"])

        long_desc = "长" * 81
        res = self._stage_check(
            "memory/repos/C.md", f"---\ndescription: {long_desc}\n---\n\n# C\n")
        self.assertFalse(res["ok"])
        self.assertTrue(any("description 过长" in e["message"] for e in res["errors"]))

    def test_personal_prose_and_index_require_description(self):
        res = self._stage_check("memory/01-note.md", "# 私人\n\n## 事实\n\n- 喜欢牛奶\n")
        self.assertFalse(res["ok"])
        self.assertTrue(any(e["rel"] == "memory/01-note.md" for e in res["errors"]))

        res = self._stage_check("memory/INDEX.md", "# 目录\n")
        self.assertFalse(res["ok"])
        self.assertTrue(any(e["rel"] == "memory/INDEX.md" for e in res["errors"]))

    def test_log_append_only(self):
        log = "memory/repos/A.log.md"
        self._write(log, "# A.log\n\n## 2026-12-01\n\n- 旧事件\n")
        self._git("add", log)
        self._git("commit", "-q", "-m", "add log")

        res = self._stage_check(log, "# A.log\n\n## 2026-12-01\n\n- 旧事件\n\n- 新事件\n")
        self.assertTrue(res["ok"])
        self._git("commit", "-q", "-m", "append log")

        res = self._stage_check(log, "# A.log\n\n## 2026-12-01\n\n- 旧事件改字\n\n- 新事件\n")
        self.assertFalse(res["ok"])
        self.assertTrue(any("只追加" in e["message"] for e in res["errors"]))

    def test_status_volume_limit(self):
        res = self._stage_check("memory/repos/Big.md", FM + "x" * 20500)
        self.assertFalse(res["ok"])
        self.assertTrue(any("超过上限" in e["message"] for e in res["errors"]))
        self._git("reset", "-q")

        res = self._stage_check("memory/repos/Warn.md", FM + "x" * 18440)
        self.assertTrue(res["ok"])
        self.assertTrue(res["warnings"])

    def test_typechange(self):
        target = self.root / "memory/repos/A.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(FM + BODY, encoding="utf-8")
        link = self.root / "memory/repos/Link.md"
        try:
            link.symlink_to("A.md")
        except OSError:
            self.skipTest("当前文件系统不支持软链")
        self._git("add", "memory/repos/A.md", "memory/repos/Link.md")
        self._git("commit", "-q", "-m", "add link")
        link.unlink()
        link.write_text(FM + BODY, encoding="utf-8")
        self._git("add", "memory/repos/Link.md")
        res = gitguard.check(str(self.root))
        self.assertFalse(res["ok"])
        self.assertTrue(any("typechange" in e["message"] for e in res["errors"]))


if __name__ == "__main__":
    unittest.main()
