"""tools/web.py 管理端口测试：PIN 登录、会话、限流/锁定、端点、HTML。"""
from __future__ import annotations

import http.cookiejar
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

PIN = "1234"


def _must_start(proc, port):
    for _ in range(80):
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            raise RuntimeError("web 管理端口没起来：" + err)
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/auth-info")
            with urllib.request.urlopen(req, timeout=1) as r:
                json.loads(r.read())
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("web 管理端口超时未就绪")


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
        import memory_core as mc
        with mc.MemoryStore(str(root / "memo-home" / "memories.db"),
                            schema_path=str(ROOT / "schema.sql")):
            pass
        (eng / "memory" / "repos" / "Demo.md").write_text(
            "---\ndescription: 测试文档\n---\n\n# Demo\n\n## 关键坑\n\n- 独特关键词\n",
            encoding="utf-8")
        cls.root = root
        cls.port = 18090
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls._proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "web.py"),
             "--host", "127.0.0.1", "--port", str(cls.port)],
            env={
                **os.environ,
                "MEMO_WEB_PIN": PIN,
                "MEMO_WEB_PASSWORD": "",
                "CODE_ROOT": str(root / "code"),
                "MEMO_ENGINEERING_DIR": "eng",
                "MEMO_MCP_HOME": str(root / "memo-home"),
                "DSH_HOME": str(root / ".dsh"),
            },
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=str(ROOT))
        _must_start(cls._proc, cls.port)

    @classmethod
    def tearDownClass(cls):
        cls._proc.terminate()
        try:
            cls._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls._proc.kill()
        cls._tmp.cleanup()

    def _opener(self):
        return urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))

    def _get(self, path, opener=None, raw=False):
        opener = opener or urllib.request.build_opener()
        url = self.base + urllib.parse.quote(path, safe="/?=&")
        with opener.open(url, timeout=5) as r:
            body = r.read().decode("utf-8")
            return body if raw else json.loads(body)

    def _post(self, path, payload, opener=None):
        opener = opener or urllib.request.build_opener()
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base + path, data=data, method="POST",
            headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def _login_opener(self):
        op = self._opener()
        self._post("/api/login", {"secret": PIN}, opener=op)
        return op

    def test_auth_required_and_login(self):
        # index 静态页可无认证访问；API 必须登录
        html = self._get("/", raw=True)
        self.assertIn("memo-mcp", html)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/status")
        self.assertEqual(ctx.exception.code, 401)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/login", {"secret": "0000"})
        self.assertEqual(ctx.exception.code, 401)
        op = self._login_opener()
        d = self._get("/api/status", opener=op)
        self.assertTrue(d["ok"])
        self.assertEqual(len(d["tools"]), 10)
        self.assertIn("memo_doctor", d["tools"])

    def test_catalog_search_open(self):
        op = self._login_opener()
        cat = self._get("/api/catalog?group_by=scope", opener=op)
        self.assertTrue(cat["ok"])
        self.assertIn("memory/repos/Demo.md", cat["text"])
        self.assertTrue(any(d["rel"] == "memory/repos/Demo.md" for d in cat["docs"]))
        self.assertIn("groups", cat)
        s = self._get("/api/search?q=独特关键词", opener=op)
        self.assertEqual(s["count"], 1)
        o = self._get("/api/open?rel=memory/repos/Demo.md", opener=op)
        self.assertTrue(o["ok"])
        self.assertIn("独特关键词", o["text"])

    def test_doctor_health_git(self):
        op = self._login_opener()
        d = self._get("/api/doctor", opener=op)
        self.assertTrue(d["ok"])
        self.assertIn("details", d)
        h = self._get("/api/health", opener=op)
        self.assertTrue(h["ok"])
        self.assertEqual(h["db_integrity"], "ok")
        g = self._get("/api/git", opener=op)
        self.assertTrue(g["ok"])
        self.assertIn("repos", g)
        st = self._get("/api/status", opener=op)
        self.assertIn("health", st)
        self.assertIn("docScopes", st)

    def test_index_html_has_panes(self):
        html = self._get("/", raw=True)
        for pane in ("概览", "工程记忆", "检索", "体检", "Git 同步"):
            self.assertIn(pane, html)
        self.assertIn("--accent", html)
        self.assertIn("login", html.lower())


class LockoutTest(unittest.TestCase):
    """独立进程测 PIN 锁定与默认 PIN 生成（不污染 WebTest 的登录状态）。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        (root / "memo-home").mkdir(parents=True)
        cls.root = root
        cls.port = 18091
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls._proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "web.py"),
             "--host", "127.0.0.1", "--port", str(cls.port)],
            env={**os.environ, "MEMO_WEB_PIN": "4321", "MEMO_WEB_PASSWORD": "",
                 "MEMO_MCP_HOME": str(root / "memo-home"),
                 "CODE_ROOT": str(root / "code"),
                 "MEMO_ENGINEERING_DIR": "eng",
                 "DSH_HOME": str(root / ".dsh")},
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=str(ROOT))
        _must_start(cls._proc, cls.port)

    @classmethod
    def tearDownClass(cls):
        cls._proc.terminate()
        try:
            cls._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls._proc.kill()
        cls._tmp.cleanup()

    def test_lockout(self):
        def attempt(secret):
            data = json.dumps({"secret": secret}).encode("utf-8")
            req = urllib.request.Request(
                self.base + "/api/login", data=data, method="POST",
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status
            except urllib.error.HTTPError as exc:
                return exc.code
        for _ in range(5):
            self.assertEqual(attempt("0000"), 401)
        self.assertEqual(attempt("4321"), 429)


class DefaultPinTest(unittest.TestCase):
    """没设 PIN/密码时自动生成默认 PIN，不静默启动失败。"""

    def test_default_pin_generated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "memo-home").mkdir()
            port = 18092
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "tools" / "web.py"),
                 "--host", "127.0.0.1", "--port", str(port)],
                env={**os.environ, "MEMO_WEB_PIN": "", "MEMO_WEB_PASSWORD": "",
                     "MEMO_MCP_HOME": str(root / "memo-home"),
                     "CODE_ROOT": str(root / "code"),
                     "MEMO_ENGINEERING_DIR": "eng",
                     "DSH_HOME": str(root / ".dsh")},
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=str(ROOT))
            try:
                _must_start(proc, port)
                pin_file = root / "memo-home" / "web-pin.txt"
                self.assertTrue(pin_file.exists(), "web-pin.txt 应被生成")
                pin = pin_file.read_text(encoding="utf-8").strip()
                self.assertTrue(pin.isdigit() and 4 <= len(pin) <= 6, pin)
                self.assertEqual(oct(pin_file.stat().st_mode & 0o777), "0o600")
                # 用默认 PIN 能登录
                data = json.dumps({"secret": pin}).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/login", data=data, method="POST",
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
