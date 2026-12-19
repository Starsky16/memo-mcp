"""stdio 协议最小测试：迁移到 zeromcp 后握手与 10 个工具契约保持不变。

只依赖标准库和运行时的 zeromcp，不需要 mcp / pydantic / onnxruntime。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from version import __version__  # noqa: E402

EXPECTED_TOOLS = [
    "memories_search",
    "memories_open",
    "memories_catalog",
    "memories_recall",
    "memories_read",
    "remember_conclusion",
    "append_log",
    "split_history",
    "memo_status",
    "memo_doctor",
]


class StdioProtocolTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        memo_home = root / ".dsh" / "memo-mcp"
        memo_home.mkdir(parents=True, exist_ok=True)
        demo = root / "code" / "eng" / "memory" / "repos" / "Demo.md"
        demo.parent.mkdir(parents=True, exist_ok=True)
        demo.write_text(
            "---\ndescription: 测试文档\n---\n\n"
            "# Demo\n\n## 关键坑\n\n- 独特关键词只在索引里出现\n",
            encoding="utf-8",
        )
        self._memo_home = memo_home
        env = os.environ.copy()
        env.update({
            "DSH_HOME": str(root / ".dsh"),
            "MEMO_MCP_HOME": str(memo_home),
            "CODE_ROOT": str(root / "code"),
            "MEMO_MCP_MODEL_DIR": str(root / "models"),
        })
        self._proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT),
            env=env,
            text=True,
            encoding="utf-8",
        )
        self._next_id = 0

    def tearDown(self):
        proc = self._proc
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        finally:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            finally:
                for stream in (proc.stdout, proc.stderr):
                    if stream:
                        stream.close()
                self._tmp.cleanup()

    def _send(self, message: dict) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _read(self) -> dict:
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            detail = ""
            if self._proc.poll() is not None and self._proc.stderr:
                detail = self._proc.stderr.read()
            self.fail(f"server 没有响应：{detail}")
        return json.loads(line)

    def _request(self, method: str, params: dict | None = None) -> dict:
        self._next_id += 1
        message = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        return self._read()

    def _initialize(self, protocol_version: str = "2025-11-25") -> dict:
        res = self._request("initialize", {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": {"name": "memo-mcp-test", "version": "0.0.0"},
        })
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return res

    def test_initialize_and_list_tools(self):
        init = self._initialize()
        self.assertIn("result", init)
        self.assertEqual(init["result"]["serverInfo"]["name"], "memo-mcp")
        self.assertEqual(init["result"]["serverInfo"]["version"], __version__)
        self.assertEqual(init["result"]["protocolVersion"], "2025-11-25")

        res = self._request("tools/list", {})
        tools = res["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], EXPECTED_TOOLS)
        by_name = {t["name"]: t for t in tools}
        self.assertEqual(by_name["memories_search"]["inputSchema"]["required"], ["query"])
        self.assertEqual(by_name["memo_status"]["inputSchema"]["required"], [])
        paths = by_name["memo_status"]["inputSchema"]["properties"]["paths"]
        self.assertIsNone(paths["default"])

    def test_tool_call_and_validation_error(self):
        self._initialize()
        res = self._request("tools/call", {"name": "memories_catalog", "arguments": {}})
        self.assertFalse(res["result"].get("isError"))
        payload = json.loads(res["result"]["content"][0]["text"])
        self.assertTrue(payload["ok"])

        bad = self._request("tools/call", {"name": "memories_open", "arguments": {}})
        self.assertTrue(bad["result"]["isError"])
        self.assertIn("rel", bad["result"]["content"][0]["text"])

    def test_ping_and_unknown_method(self):
        self._initialize()
        self.assertEqual(self._request("ping", {})["result"], {})
        unknown = self._request("no/such/method", {})
        self.assertEqual(unknown["error"]["code"], -32601)

    def test_memories_search_uses_md_index(self):
        self._initialize()
        res = self._request("tools/call", {
            "name": "memories_search", "arguments": {"query": "独特关键词"},
        })
        self.assertFalse(res["result"].get("isError"))
        payload = json.loads(res["result"]["content"][0]["text"])
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["hits"][0]["rel"], "memory/repos/Demo.md")
        self.assertTrue((self._memo_home / ".md-index.json").exists())

    def test_memo_doctor_callable(self):
        self._initialize()
        res = self._request("tools/call", {"name": "memo_doctor", "arguments": {}})
        self.assertFalse(res["result"].get("isError"))
        payload = json.loads(res["result"]["content"][0]["text"])
        self.assertIn("issues", payload)
        self.assertIn("docs", payload)


if __name__ == "__main__":
    unittest.main()
