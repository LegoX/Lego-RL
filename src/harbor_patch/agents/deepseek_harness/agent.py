"""Run a preinstalled, pinned DSH headless runtime inside a Harbor sandbox.

Training trajectories come from Lego-RL's inference proxy, not the human-facing
NDJSON stream (DSH can truncate that stream). The latter is retained for diagnosis.
"""

import json
import shlex
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, NonZeroAgentExitCodeError
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths

from .config import DEFAULT_RUNTIME_ROOT, DSH_VERSION, build_patch


class DeepSeekHarness(BaseInstalledAgent):
    def __init__(
        self,
        *args,
        api_base: str | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_turns: int = 100,
        context_window: int = 65536,
        max_tokens: int = 8192,
        compaction_threshold: int | None = None,
        enable_subagents: bool = False,
        version: str = DSH_VERSION,
        **kwargs,
    ):
        super().__init__(*args, version=version, **kwargs)
        if version != DSH_VERSION:
            raise ValueError(
                f"DSH adapter is validated only for {DSH_VERSION}, got {version!r}"
            )
        if self.mcp_servers or self.skills_dir:
            raise ValueError(
                "DSH MVP does not yet map Harbor MCP servers or skills_dir"
            )
        self.api_base = (
            api_base or self._get_env("DSH_BASE_URL") or self._get_env("LLM_BASE_URL")
        )
        self.remote_dir = EnvironmentPaths.agent_dir / "dsh"
        self._binary = self._get_env("DSH_BINARY") or f"{DEFAULT_RUNTIME_ROOT}/bin/dsh"
        self.patch = build_patch(
            api_base=self.api_base or "",
            model=self.model_name or "",
            plugin_path=str(self.remote_dir / "controls.mjs"),
            budget_path=str(self.remote_dir / "budget.json"),
            temperature=temperature,
            top_p=top_p,
            max_turns=max_turns,
            context_window=context_window,
            max_tokens=max_tokens,
            compaction_threshold=compaction_threshold,
            enable_subagents=enable_subagents,
        )
        self._exit_code: int | None = None
        self._max_turns = max_turns

    @staticmethod
    def name() -> str:
        return "deepseek-harness"

    async def install(self, environment: BaseEnvironment) -> None:
        # No live npm installation in a trial: provision the runtime in the task
        # image or through Harbor's runtime mount, then fail early on drift.
        result = await environment.exec(
            command=f"{shlex.quote(self._binary)} --version"
        )
        reported = (result.stdout or "").strip()
        if result.return_code != 0 or reported != DSH_VERSION:
            raise RuntimeError(
                f"DSH runtime unavailable or version mismatch at {self._binary!r}: "
                f"expected {DSH_VERSION}, got {reported!r} (exit {result.return_code}). "
                "Provision scripts/agent_runtimes/dsh before launching trials."
            )
        local_dir = self.logs_dir / "dsh"
        local_dir.mkdir(parents=True, exist_ok=True)
        patch_file = local_dir / "cordis.patch.yml"
        patch_file.write_text(json.dumps(self.patch, indent=2) + "\n")
        result = await environment.exec(
            command=f"mkdir -p {shlex.quote(str(self.remote_dir))}"
        )
        if result.return_code:
            raise RuntimeError("Cannot create the DSH trial configuration directory")
        await environment.upload_file(
            patch_file, str(self.remote_dir / patch_file.name)
        )
        await environment.upload_file(
            Path(__file__).with_name("controls.mjs"),
            str(self.remote_dir / "controls.mjs"),
        )

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        local_dir = self.logs_dir / "dsh"
        local_dir.mkdir(parents=True, exist_ok=True)
        task_file = local_dir / "task.txt"
        task_file.write_text(self.render_instruction(instruction))
        await environment.upload_file(task_file, str(self.remote_dir / "task.txt"))
        command = shlex.join(
            [
                self._binary,
                "--profile",
                "headless",
                "--patch",
                str(self.remote_dir / "cordis.patch.yml"),
                "--json",
                "--permission-mode",
                "danger-full-access",
                "--approval-policy",
                "never",
                "-",
            ]
        )
        command += (
            f" < {shlex.quote(str(self.remote_dir / 'task.txt'))}"
            f" > {shlex.quote(str(self.remote_dir / 'events.jsonl'))}"
            f" 2> {shlex.quote(str(self.remote_dir / 'stderr.log'))}"
        )
        # Full access applies only inside the Harbor task sandbox. DSH_HOME is
        # private per trial, preventing cached sessions/settings from crossing tasks.
        env = {
            **self._extra_env,
            "DSH_HOME": str(self.remote_dir / "home"),
            "DSH_PROXY_API_KEY": self._get_env("DSH_PROXY_API_KEY")
            or self._get_env("LLM_API_KEY")
            or "sk-lego-proxy",
        }
        result = await environment.exec(command=command, env=env)
        self._exit_code = result.return_code
        # The logs may not be host-mounted (e.g. a Kubernetes sandbox). Check
        # completion inside the environment; post-run metadata uses downloaded logs.
        final_file = local_dir / "events.jsonl"
        try:
            await environment.download_file(
                str(self.remote_dir / "events.jsonl"), final_file
            )
        except Exception:
            if result.return_code == 0:
                raise
        final = self._read_final(final_file)
        budget_probe = await environment.exec(
            command=f"test -f {shlex.quote(str(self.remote_dir / 'budget.json'))}"
        )
        budget = None
        if budget_probe.return_code == 0:
            budget_file = local_dir / "budget.json"
            await environment.download_file(
                str(self.remote_dir / "budget.json"), budget_file
            )
            budget = json.loads(budget_file.read_text())
        # A deliberate pre-step rejection is 'blocked' + exit 1 in pinned DSH.
        # Preserve this native outcome in metadata, but let Harbor verify the
        # bounded attempt; BuiltinSWEAgentLoop labels it max_turns_reached.
        exhausted = (
            result.return_code == 1
            and final
            and (final.get("reason") or {}).get("kind") == "blocked"
            and isinstance(budget, dict)
            and budget.get("reason") == "max_turns_reached"
            and budget.get("modelSteps") == self._max_turns
        )
        if exhausted:
            self.populate_context_post_run(context)
            context.metadata["dsh_budget_exhausted"] = True
            context.metadata["termination_reason"] = "max_turns_reached"
            return
        if result.return_code != 0:
            raise NonZeroAgentExitCodeError(
                f"DSH exited {result.return_code}; inspect agent/dsh/stderr.log and events.jsonl"
            )
        if not final or (final.get("reason") or {}).get("kind") != "completed":
            raise RuntimeError("DSH exited zero without a completed final event")
        self.populate_context_post_run(context)

    @staticmethod
    def _read_final(path: Path) -> dict | None:
        final = None
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("type") == "final":
                    final = event
        return final

    def populate_context_post_run(self, context: AgentContext) -> None:
        if context.metadata is None:
            context.metadata = {}
        context.metadata.update(
            {"dsh_version": self.version(), "dsh_exit_code": self._exit_code}
        )
        final = self._read_final(self.logs_dir / "dsh" / "events.jsonl")
        if final:
            context.metadata["dsh_session_id"] = final.get("sessionId")
            context.metadata["dsh_final_reason"] = final.get("reason")
        context.metadata.setdefault("all_messages", [])
        context.metadata.setdefault("tools", [])
