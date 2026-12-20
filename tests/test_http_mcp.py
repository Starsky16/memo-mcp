"""Streamable HTTP MCP 端点测试：Bearer 认证、initialize、tools/list、tools/call。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "1234"


def _post(url, payload, headers=None):
    data = json.dumps(payload).encode("utf-8")
    h = {"Content-Type": "application/json",
         "Accept": "application/json, text/event-stream"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, method="POST", headers=h)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            raw = r.read().decode("utf-8")
            return r.status, dict(r.headers), (json.loads(raw) if raw.strip() else None)
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), None
    except urllib.error.URLError:
        return 0, {}, None


class HttpMcpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        (root / "tmp").mkdir()
        cls.port = 18094
        cls.url = f"http://127.0.0.1:{cls.port}/mcp"
        cls._proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py"), "--http",
             "--host", "127.0.0.1", "--port", str(cls.port)],
            env={**os.environ, "MEMO_WEB_PIN": PIN, "MEMO_WEB_PASSWORD": "",
                 "MEMO_MCP_AUTH_TOKEN": "",
                 "MEMO_MCP_HOME": str(root / "memo-home"),
                 "DSH_HOME": str(root / ".dsh"),
                 "CODE_ROOT": str(root / "code"),
                 "MEMO_ENGINEERING_DIR": "eng"},
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=str(ROOT))
        for _ in range(60):
            if cls._proc.poll() is not None:
                raise RuntimeError("HTTP MCP 没起来：" + cls._proc.stderr.read().decode("utf-8", "replace"))
            st, _, _ = _post(cls.url, {"jsonrpc": "2.0", "id": 0, "method": "ping"},
                             {"Authorization": f"Bearer {PIN}"})
            if st in (200, 401):
                return
            time.sleep(0.1)
        raise RuntimeError("HTTP MCP 超时未就绪")

    @classmethod
    def tearDownClass(cls):
        cls._proc.terminate()
        try:
            cls._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls._proc.kill()
        cls._tmp.cleanup()

    def _auth(self):
        return {"Authorization": f"Bearer {PIN}"}

    def _init(self):
        st, headers, data = _post(self.url, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                       "clientInfo": {"name": "t", "version": "0"}}}, self._auth())
        self.assertEqual(st, 200)
        self.assertIn("result", data)
        return headers.get("Mcp-Session-Id") or headers.get("mcp-session-id")

    def test_auth_required(self):
        st, _, _ = _post(self.url, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                    "params": {"protocolVersion": "2025-11-25",
                                               "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}})
        self.assertEqual(st, 401)
        st, _, _ = _post(self.url, {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                         {"Authorization": "Bearer wrong"})
        self.assertEqual(st, 401)

    def test_initialize_tools_list_and_call(self):
        sid = self._init()
        self.assertTrue(sid)
        headers = self._auth()
        if sid:
            headers["Mcp-Session-Id"] = sid
        _post(self.url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, headers)
        st, _, data = _post(self.url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers)
        self.assertEqual(st, 200)
        tools = data["result"]["tools"]
        self.assertEqual(len(tools), 10)
        self.assertIn("memo_doctor", [t["name"] for t in tools])
        st, _, data = _post(self.url, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                       "params": {"name": "memo_doctor", "arguments": {}}}, headers)
        self.assertEqual(st, 200)
        self.assertIn("result", data)
        payload = json.loads(data["result"]["content"][0]["text"])
        self.assertIn("issues", payload)


if __name__ == "__main__":
    unittest.main()
