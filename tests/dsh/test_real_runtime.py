"""Real DSH + a local scripted OpenAI server. No model/GPU/credentials required.

Set LEGO_DSH_TEST_BINARY to the pinned dsh executable and put Node >=24.9 on
PATH. Without it these integration tests skip, while adapter tests remain usable.
"""

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from harbor_patch.agents.deepseek_harness.config import build_patch

BINARY = os.environ.get("LEGO_DSH_TEST_BINARY")
pytestmark = pytest.mark.skipif(
    not BINARY, reason="Set LEGO_DSH_TEST_BINARY for real DSH smoke tests"
)


@pytest.mark.parametrize("mode", ["tool", "budget", "failure", "native_config"])
def test_real_dsh_against_scripted_model(tmp_path, mode):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            if mode == "failure":
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"error":{"message":"scripted failure","type":"invalid_request_error"}}'
                )
                return
            tool_reply = any(m.get("role") == "tool" for m in body["messages"])
            if tool_reply and mode != "budget":
                delta = {"role": "assistant", "content": "Smoke task complete."}
                finish = "stop"
            else:
                delta = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call_{len(requests)}",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps(
                                    {
                                        "description": "Write the local smoke test marker",
                                        "command": "printf dsh-smoke-ok > dsh-smoke.txt",
                                    }
                                ),
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for d, reason in [(delta, None), ({}, finish)]:
                chunk = {
                    "id": "chatcmpl-smoke",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": d, "finish_reason": reason}],
                }
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    plugin = (
        Path(__file__).parents[2]
        / "src/harbor_patch/agents/deepseek_harness/controls.mjs"
    )
    budget_file = tmp_path / "budget.json"
    patch = build_patch(
        api_base=f"http://127.0.0.1:{server.server_port}/sess/smoke/v1",
        model="lego-smoke",
        plugin_path=str(plugin.resolve()),
        budget_path=str(budget_file),
        temperature=0.7,
        max_turns=2,
        max_tokens=1024,
        compaction_threshold=32000 if mode == "native_config" else None,
        enable_subagents=mode == "native_config",
    )
    patch_file = tmp_path / "cordis.patch.yml"
    patch_file.write_text(json.dumps(patch))
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "DSH_HOME": str(tmp_path / "home"),
        "DSH_PROXY_API_KEY": "test-key",
    }
    try:
        result = subprocess.run(
            [
                BINARY,
                "--profile",
                "headless",
                "--patch",
                str(patch_file),
                "--json",
                "--permission-mode",
                "danger-full-access",
                "--approval-policy",
                "never",
                "-",
            ],
            input="Write dsh-smoke.txt containing dsh-smoke-ok using bash, then report done.",
            text=True,
            capture_output=True,
            check=False,
            env=env,
            cwd=tmp_path,
            timeout=45,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    (tmp_path / "stdout.jsonl").write_text(result.stdout)
    (tmp_path / "stderr.log").write_text(result.stderr)
    (tmp_path / "requests.json").write_text(json.dumps(requests, indent=2))
    assert requests, result.stderr
    for path, body in requests:
        assert path == "/sess/smoke/v1/chat/completions"
        assert body["model"] == "lego-smoke"
        assert body["temperature"] == 0.7
        assert body["max_tokens"] == 1024
        names = {t["function"]["name"] for t in body.get("tools", [])}
        assert "bash" in names
        assert ("subagent" in names) == (mode == "native_config")
        assert ("subagent_fork" in names) == (mode == "native_config")
    if mode == "failure":
        assert result.returncode != 0
        assert len(requests) == 1
        return
    assert result.returncode == (1 if mode == "budget" else 0), result.stderr
    assert len(requests) == 2
    assert (tmp_path / "dsh-smoke.txt").read_text() == "dsh-smoke-ok"
    events = [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]
    final = next(e for e in reversed(events) if e.get("type") == "final")
    assert final["reason"]["kind"] == ("blocked" if mode == "budget" else "completed")
    if mode == "budget":
        assert json.loads(budget_file.read_text())["reason"] == "max_turns_reached"
    else:
        assert not budget_file.exists()
