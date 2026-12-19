"""tools/web.py 管理端口的最小测试：认证、端点、只读性。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOKEN = "test-token-123"


class WebTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        eng = root / "code" / "eng"
        (eng / "memory" / "repos").mkdir(parents=True)
        (eng / "rules").mkdir(parents=True)
        (root / "code" / "personal" / "journal").mkdir(parents=True)
        (root / "memo-home").mkdir(parents=True)
        (eng / "memory" / "repos" / "Demo.md").write_text(
            "---\ndescription: 测试文档\n---\n\n# Demo\n\n## 关键坑\n\n- 独特关键词\n",
            encoding="utf-8")
        cls._proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "web.py"),
             "--host", "127.0.0.1", "--port", "18090"],
            env={
                **os.environ,
                "MEMO_WEB_TOKEN": TOKEN,
                "CODE_ROOT": str(root / "code"),
                "MEMO_ENGINEERING_DIR": "eng",
                "MEMO_MCP_HOME": str(root / "memo-home"),
                "DSH_HOME": str(root / ".dsh"),
            },
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=str(ROOT))
        for _ in range(50):
            try:
                cls._get("/api/status", token=TOKEN)
                return
            except Exception:
                time.sleep(0.1)
        cls.fail("web 管理端口没起来")

    @classmethod
    def tearDownClass(cls):
        cls._proc.terminate()
        try:
            cls._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls._proc.kill()
        cls._tmp.cleanup()

    @classmethod
    def _get(cls, path: str, token: str | None = None):
        # 中文 query 要编码，否则 http.client 用 ascii 编码 URL 会炸
        url = "http://127.0.0.1:18090" + urllib.parse.quote(path, safe="/?=&")
        if token:
            url += ("&" if "?" in url else "?") + f"token={token}"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def test_auth_required(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/status")
        self.assertEqual(ctx.exception.code, 401)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/status", token="wrong")
        self.assertEqual(ctx.exception.code, 401)

    def test_status_and_tools(self):
        d = self._get("/api/status", token=TOKEN)
        self.assertTrue(d["ok"])
        self.assertEqual(len(d["tools"]), 10)
        self.assertIn("memo_doctor", d["tools"])

    def test_catalog_search_open(self):
        cat = self._get("/api/catalog", token=TOKEN)
        self.assertTrue(cat["ok"])
        self.assertIn("memory/repos/Demo.md", cat["text"])
        s = self._get("/api/search?q=独特关键词", token=TOKEN)
        self.assertEqual(s["count"], 1)
        o = self._get("/api/open?rel=memory/repos/Demo.md", token=TOKEN)
        self.assertTrue(o["ok"])
        self.assertIn("独特关键词", o["text"])

    def test_doctor_and_git(self):
        d = self._get("/api/doctor", token=TOKEN)
        self.assertTrue(d["ok"])
        self.assertIn("issues", d)
        g = self._get("/api/git", token=TOKEN)
        self.assertTrue(g["ok"])
        self.assertIn("repos", g)

    def test_index_html_requires_token_and_has_panes(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen("http://127.0.0.1:18090/", timeout=5)
        self.assertEqual(ctx.exception.code, 401)
        with urllib.request.urlopen(
                f"http://127.0.0.1:18090/?token={TOKEN}", timeout=5) as r:
            html = r.read().decode("utf-8")
        self.assertIn("memo-mcp", html)
        for pane in ("概览", "工程记忆", "检索", "体检", "Git 同步"):
            self.assertIn(pane, html)
        self.assertIn("--accent", html)  # 主题变量


if __name__ == "__main__":
    unittest.main()
