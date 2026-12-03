"""Native DSH through the real Lego-RL Chat Completions HTTP handler."""

import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import MethodType

import pytest


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.environ.get("LEGO_DSH_TEST_BINARY"),
    reason="Requires pinned DSH and ML proxy dependencies",
)
async def test_native_dsh_tool_roundtrip_through_proxy(tmp_path):
    from aiohttp import web

    from harbor_patch.agents.deepseek_harness.config import build_patch
    from verl_patch.agent_loop.vllm_chat_completion_proxy import (
        _VLLMChatCompletionsProxy,
    )

    calls = []
    proxy = object.__new__(_VLLMChatCompletionsProxy)

    async def generate(self, sid, messages, tools, body, **kwargs):
        calls.append(body)
        if any(m.get("role") == "tool" for m in messages):
            return {"role": "assistant", "content": "Done."}, "stop", 100, 10
        return (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tool-1",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {
                                    "description": "Write the proxy transport smoke marker",
                                    "command": "printf proxy-smoke > proxy-smoke.txt",
                                }
                            ),
                        },
                    }
                ],
            },
            "tool_calls",
            100,
            20,
        )

    proxy._generate_assistant_message = MethodType(generate, proxy)
    app = web.Application()
    app.router.add_post("/sess/{session_id}/v1/chat/completions", proxy._handle_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    plugin = (
        Path(__file__).parents[2]
        / "src/harbor_patch/agents/deepseek_harness/controls.mjs"
    )
    patch = build_patch(
        api_base=f"http://127.0.0.1:{port}/sess/transport/v1",
        model="proxy-smoke",
        plugin_path=str(plugin.resolve()),
        budget_path=str(tmp_path / "budget.json"),
        temperature=0.7,
    )
    config = tmp_path / "patch.yml"
    config.write_text(json.dumps(patch))
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "DSH_HOME": str(tmp_path / "home"),
        "DSH_PROXY_API_KEY": "dummy",
    }
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            [
                os.environ["LEGO_DSH_TEST_BINARY"],
                "--profile",
                "headless",
                "--patch",
                str(config),
                "--json",
                "--permission-mode",
                "danger-full-access",
                "--approval-policy",
                "never",
                "-",
            ],
            input="Write the marker and report done.",
            text=True,
            capture_output=True,
            check=False,
            env=env,
            cwd=tmp_path,
            timeout=45,
        )
    finally:
        await runner.cleanup()
    assert result.returncode == 0, result.stderr + result.stdout
    assert len(calls) == 2
    assert all(c["stream"] is True and c["temperature"] == 0.7 for c in calls)
    assert (tmp_path / "proxy-smoke.txt").read_text() == "proxy-smoke"
    final = json.loads(result.stdout.splitlines()[-1])
    assert final["reason"]["kind"] == "completed"
