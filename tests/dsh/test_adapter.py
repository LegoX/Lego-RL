import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.models.agent.context import AgentContext
from omegaconf import OmegaConf

from harbor_patch.agents.deepseek_harness import DeepSeekHarness
from harbor_patch.agents.deepseek_harness.config import DSH_VERSION, build_patch
from verl_patch.agent_loop.harness import (
    inject_harness_endpoint,
    normalize_harness_definitions,
)


def patch(**kwargs):
    return build_patch(
        api_base="http://proxy:8000/sess/trial/v1",
        model="model/with-slash",
        plugin_path="/logs/agent/dsh/controls.mjs",
        budget_path="/logs/agent/dsh/budget.json",
        **kwargs,
    )


def test_patch_uses_explicit_route_and_excludes_auxiliary_model_calls():
    rows = {row["id"]: row for row in patch() if "id" in row}
    route = rows["llm-pi-ai"]["config"]["providers"]["lego-rl"]
    assert route["baseURL"] == "http://proxy:8000/sess/trial/v1"
    assert route["models"][0]["id"] == "model/with-slash"
    assert route["apiKeyEnv"] == "DSH_PROXY_API_KEY"
    for name in (
        "session-title-llm",
        "llm-deepseek",
        "tool-subagent",
        "compaction-basic",
    ):
        assert rows[name]["disabled"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_p": 0.9},
        {"temperature": float("nan")},
        {"temperature": -1},
        {"max_turns": 0},
        {"max_turns": True},
        {"context_window": 4096, "max_tokens": 8192},
    ],
)
def test_rejects_invalid_sampling_or_budgets(kwargs):
    with pytest.raises(ValueError):
        patch(**kwargs)


def test_training_config_resolves_and_injects_trial_endpoint(monkeypatch):
    monkeypatch.setenv("SERVED_MODEL_NAME", "model/with-slash")
    path = (
        Path(__file__).parents[2] / "src/verl_patch/config/agent_loop_config_dsh.yaml"
    )
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)[0]
    cfg = config["harbor_cfg"]
    definitions = normalize_harness_definitions(harbor_cfg=cfg, harnesses=None)
    assert set(definitions) == {"dsh"}
    definition = definitions["dsh"]
    inject_harness_endpoint(
        cfg,
        definition,
        openai_base="http://worker:123/sess/unique/v1",
        anthropic_base="http://worker:123/sess/unique",
        openai_api_key="test-proxy-key",
        anthropic_api_key="unused",
    )
    agent = cfg["agent"]
    assert agent["name"] is None
    assert agent["kwargs"]["api_base"] == "http://worker:123/sess/unique/v1"
    assert agent["env"]["DSH_BASE_URL"] == agent["kwargs"]["api_base"]
    assert agent["env"]["DSH_PROXY_API_KEY"] == "test-proxy-key"
    assert "worker" in agent["extra_allowed_hosts"]


class FakeEnvironment:
    def __init__(
        self, version=DSH_VERSION, exit_code=0, reason="completed", budget=None
    ):
        self.version = version
        self.exit_code = exit_code
        self.reason = reason
        self.budget = budget
        self.uploads = {}
        self.commands = []

    async def exec(self, command, **kwargs):
        self.commands.append((command, kwargs))
        if command.endswith(" --version"):
            return SimpleNamespace(stdout=self.version + "\n", stderr="", return_code=0)
        if command.startswith("test -f"):
            return SimpleNamespace(
                stdout="", stderr="", return_code=0 if self.budget else 1
            )
        return SimpleNamespace(
            stdout="",
            stderr="",
            return_code=self.exit_code if "--json" in command else 0,
        )

    async def upload_file(self, source_path, target_path):
        self.uploads[target_path] = Path(source_path).read_text()

    async def download_file(self, source_path, target_path):
        if source_path.endswith("budget.json"):
            Path(target_path).write_text(json.dumps(self.budget))
            return
        Path(target_path).write_text(
            json.dumps(
                {
                    "type": "final",
                    "sessionId": "session-test",
                    "reason": {"kind": self.reason},
                }
            )
            + "\n"
        )


def agent(tmp_path, **kwargs):
    return DeepSeekHarness(
        logs_dir=tmp_path,
        model_name="vllm_model",
        api_base="http://proxy:8000/sess/trial/v1",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_adapter_uploads_verbatim_task_and_isolates_home(tmp_path):
    harness = agent(tmp_path, extra_env={"DSH_PROXY_API_KEY": "test-secret"})
    env = FakeEnvironment()
    await harness.install(env)
    task = "Fix `parser`; $(touch /unexpected)\nquoted 'text'\n"
    context = AgentContext()
    await harness.run(task, env, context)
    assert env.uploads["/logs/agent/dsh/task.txt"] == task
    assert all("test-secret" not in content for content in env.uploads.values())
    command, opts = next(item for item in env.commands if "--json" in item[0])
    assert "$(touch" not in command
    assert opts["env"]["DSH_HOME"] == "/logs/agent/dsh/home"
    assert opts["env"]["DSH_PROXY_API_KEY"] == "test-secret"
    assert context.metadata["dsh_session_id"] == "session-test"


@pytest.mark.asyncio
async def test_rejects_runtime_drift(tmp_path):
    with pytest.raises(RuntimeError, match="version mismatch"):
        await agent(tmp_path).install(FakeEnvironment(version="0.0.0"))


@pytest.mark.asyncio
async def test_nonzero_exit_is_not_success(tmp_path):
    with pytest.raises(NonZeroAgentExitCodeError):
        await agent(tmp_path).run("task", FakeEnvironment(exit_code=1), AgentContext())


@pytest.mark.asyncio
async def test_zero_exit_requires_completed_final_event(tmp_path):
    with pytest.raises(RuntimeError, match="without a completed"):
        await agent(tmp_path).run(
            "task", FakeEnvironment(reason="error"), AgentContext()
        )


@pytest.mark.asyncio
async def test_budget_exit_can_reach_verifier_but_other_blocks_fail(tmp_path):
    context = AgentContext()
    env = FakeEnvironment(
        exit_code=1,
        reason="blocked",
        budget={"reason": "max_turns_reached", "modelSteps": 100},
    )
    await agent(tmp_path).run("task", env, context)
    assert context.metadata["dsh_budget_exhausted"] is True
    assert context.metadata["termination_reason"] == "max_turns_reached"
    assert context.metadata["dsh_exit_code"] == 1
    assert context.metadata["dsh_final_reason"] == {"kind": "blocked"}
    with pytest.raises(NonZeroAgentExitCodeError):
        await agent(tmp_path).run(
            "task", FakeEnvironment(exit_code=1, reason="blocked"), AgentContext()
        )


def test_native_eval_profile_matches_reference_context_threshold():
    rows = patch(
        context_window=160000, compaction_threshold=96000, enable_subagents=True
    )
    by_id = {row["id"]: row for row in rows if "id" in row}
    native = by_id["compaction-basic"]
    assert native["disabled"] is False
    policy = native["config"]
    actual = min(
        160000 * policy["thresholdRatio"], 160000 - 8192 - policy["headroomTokens"]
    )
    assert actual == 96000
    assert not any(row.get("id") == "tool-subagent" for row in rows)
