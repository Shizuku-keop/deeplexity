"""MCP server 协议回归：握手、工具表、错误路径。

跑法：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kernel.mcp_server import (  # noqa: E402
    HANDLERS, LATEST_PROTOCOL, TOOLS, handle, tool_ask,
)
from kernel.models import Answer, Claim, Evidence  # noqa: E402
from kernel.store import Store  # noqa: E402


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, msg: dict) -> dict | None:
        return handle(msg, self.store)

    def test_tool_table_matches_handlers(self):
        names = {t["name"] for t in TOOLS}
        self.assertEqual(names, set(HANDLERS))
        for t in TOOLS:
            self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertIn("required", t["inputSchema"])

    def test_initialize_echoes_supported_version(self):
        resp = self.call({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": LATEST_PROTOCOL, "capabilities": {},
                       "clientInfo": {"name": "t", "version": "0"}},
        })
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"]["protocolVersion"], LATEST_PROTOCOL)
        self.assertEqual(resp["result"]["serverInfo"]["name"], "deeplexity")

    def test_initialize_falls_back_for_unknown_version(self):
        resp = self.call({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "1999-01-01"},
        })
        self.assertEqual(resp["result"]["protocolVersion"], LATEST_PROTOCOL)

    def test_notifications_get_no_response(self):
        self.assertIsNone(self.call({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_unknown_method_is_jsonrpc_error(self):
        resp = self.call({"jsonrpc": "2.0", "id": 7, "method": "nope"})
        self.assertEqual(resp["error"]["code"], -32601)

    def test_unknown_tool_is_tool_error_not_crash(self):
        resp = self.call({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        })
        self.assertTrue(resp["result"]["isError"])

    def test_verify_missing_run_id_returns_tool_error(self):
        resp = self.call({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "verify", "arguments": {"run_id": "no-such-run"}},
        })
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("找不到", resp["result"]["content"][0]["text"])

    def test_search_rejects_empty_query_before_network(self):
        resp = self.call({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "search", "arguments": {"query": "  "}},
        })
        self.assertTrue(resp["result"]["isError"])

    def test_fetch_rejects_non_http_scheme_before_network(self):
        resp = self.call({
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "fetch", "arguments": {"url": "file:///etc/passwd"}},
        })
        self.assertTrue(resp["result"]["isError"])

    def test_ask_shapes_claims_with_sources(self):
        ev = Evidence.build(
            url="https://example.com/x",
            final_url="https://example.com/x",
            fetched_at="2026-12-06T00:00:00+00:00",
            http_status=200,
            markdown="alpha beta",
            title="Example",
        )
        ans = Answer(
            query="测试问题", verdict="这是判定",
            claims=[Claim(text="一条事实", evidence_ids=[ev.evidence_id],
                          quote="alpha beta", verified=True)],
            gaps=["资料没覆盖的部分"], model="deepseek-flash",
        )
        rec = {"run_id": "r1", "query": "测试问题", "pool_grade": "ok",
               "median_relevance": 0.5}
        fake = {"rec": rec, "answer": ans, "evidences": [ev],
                "run_id": "r1", "elapsed": 1.2, "grade": "ok"}
        from unittest.mock import patch
        with patch("kernel.mcp_server._run_ask", return_value=fake):
            out = tool_ask({"query": "测试问题"}, self.store)
        self.assertEqual(out["run_id"], "r1")
        self.assertEqual(out["verdict"], "这是判定")
        self.assertEqual(out["claims"][0]["sources"][0]["url"],
                         "https://example.com/x")
        self.assertEqual(out["claims"][0]["independent_sources"], 1)
        self.assertEqual(out["evidence_health"]["n"], 1)
        self.assertEqual(out["followups"], ["资料没覆盖的部分"])


class StdioSmokeTest(unittest.TestCase):
    """真的起一个进程，验证一行一消息的 stdio 传输。"""

    def test_handshake_over_stdio(self):
        env = dict(os.environ)
        env["DEEPLEXITY_DATA"] = tempfile.mkdtemp()
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "dp"), "mcp"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, cwd=str(ROOT), env=env,
        )
        try:
            proc.stdin.write(json.dumps({
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": LATEST_PROTOCOL, "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}},
            }) + "\n")
            proc.stdin.flush()
            init = json.loads(proc.stdout.readline())
            self.assertEqual(init["result"]["serverInfo"]["name"], "deeplexity")

            proc.stdin.write(json.dumps({
                "jsonrpc": "2.0", "id": 2, "method": "tools/list",
            }) + "\n")
            proc.stdin.flush()
            listed = json.loads(proc.stdout.readline())
            self.assertEqual({t["name"] for t in listed["result"]["tools"]},
                             {"search", "fetch", "ask", "verify"})
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
            proc.stdout.close()
            proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
