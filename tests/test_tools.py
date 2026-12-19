"""tools/ 脚本最小测试：backup 三命令与 fetch 脚本语法/路径检查。"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import memory_core as mc  # noqa: E402


class BackupToolTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / "memo-home"
        self.home.mkdir()
        self.env = os.environ.copy()
        self.env.update({
            "MEMO_MCP_HOME": str(self.home),
            "DSH_HOME": str(self.tmp / ".dsh"),
        })
        store = mc.MemoryStore(
            str(self.home / "memories.db"), schema_path=str(ROOT / "schema.sql"))
        store.add(mc.MemoryInput(
            text="备份测试记忆", tier="L1", scope="global", no_decay=True))
        store.close()

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(ROOT / "tools" / "backup.py"), *args],
            env=self.env, cwd=str(ROOT), capture_output=True, text=True, timeout=60)

    def test_backup_list_restore(self):
        p = self._run("backup")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("完整性 OK", p.stdout)
        backups = sorted((self.home / "backups").glob("memories-*.db"))
        self.assertEqual(len(backups), 1)

        p = self._run("list")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(backups[0].name, p.stdout)

        store = mc.MemoryStore(
            str(self.home / "memories.db"), schema_path=str(ROOT / "schema.sql"))
        store.add(mc.MemoryInput(
            text="恢复后不该存在", tier="L1", scope="global", no_decay=True))
        store.close()

        p = self._run("restore", backups[0].name)
        self.assertEqual(p.returncode, 0, p.stderr)
        con = sqlite3.connect(str(self.home / "memories.db"))
        try:
            texts = [r[0] for r in con.execute("SELECT text FROM memory").fetchall()]
        finally:
            con.close()
        self.assertIn("备份测试记忆", texts)
        self.assertNotIn("恢复后不该存在", texts)
        self.assertTrue(list((self.home / "backups").glob("pre-restore-*.db")))


class FetchScriptTest(unittest.TestCase):
    def test_syntax_and_paths(self):
        script = ROOT / "tools" / "fetch-embed-model.sh"
        text = script.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#!/bin/sh\n"))
        self.assertIn("MEMO_MCP_MODEL_DIR", text)
        self.assertIn("requirements-embed.txt", text)
        self.assertIn("tools/embed-model.sha256", text)
        self.assertNotIn("/usr/bin/env", text)
        self.assertTrue((ROOT / "tools" / "embed-model.sha256").is_file())
        self.assertTrue((ROOT / "requirements-embed.txt").is_file())

        for shell in ("sh", "bash"):
            path = shutil.which(shell)
            if not path:
                continue
            p = subprocess.run(
                [path, "-n", str(script)], capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)


if __name__ == "__main__":
    unittest.main()
