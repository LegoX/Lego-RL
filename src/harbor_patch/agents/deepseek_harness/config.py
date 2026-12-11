"""Pinned DSH headless composition for a single trainable conversation."""

import math
from pathlib import PurePosixPath
from urllib.parse import urlsplit

DSH_VERSION = "0.2.2-alpha.2"
DEFAULT_RUNTIME_ROOT = "/opt/custom-agent-runtime/dsh"


def build_patch(
    *,
    api_base: str,
    model: str,
    plugin_path: str,
    budget_path: str,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_turns: int = 100,
    context_window: int = 65536,
    max_tokens: int = 8192,
    compaction_threshold: int | None = None,
    enable_subagents: bool = False,
) -> list[dict]:
    """Return JSON-compatible Cordis patch rows (JSON is valid YAML).

    DSH's pinned call controls expose temperature but not top_p. Reject an
    unsupported sampling distribution rather than silently training on it.
    The API key is resolved from the process environment, never serialized.
    """
    url = urlsplit(api_base)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username
        or url.password
    ):
        raise ValueError(
            "api_base must be an HTTP(S) endpoint without embedded credentials"
        )
    if url.query or url.fragment:
        raise ValueError("api_base must not contain a query or fragment")
    if not model or not isinstance(model, str):
        raise ValueError("model must be a nonempty served model name")
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be finite and between 0 and 2")
    if top_p != 1.0:
        raise ValueError("DSH 0.2.2-alpha.2 adapter currently requires top_p=1.0")
    for name, value in (
        ("max_turns", max_turns),
        ("context_window", context_window),
        ("max_tokens", max_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if max_tokens >= context_window:
        raise ValueError("max_tokens must be smaller than context_window")
    if (
        compaction_threshold is not None
        and not max_tokens < compaction_threshold < context_window - max_tokens
    ):
        raise ValueError(
            "compaction_threshold must fit between output cap and context capacity"
        )
    for path in (plugin_path, budget_path):
        if not PurePosixPath(path).is_absolute():
            raise ValueError("plugin and budget paths must be absolute")

    rows = [
        {
            "id": "agent-default-model",
            "config": {"provider": "lego-rl", "model": model},
        },
        {
            "id": "llm-pi-ai",
            "config": {
                "providers": {
                    "lego-rl": {
                        "api": "openai-completions",
                        "baseURL": api_base.rstrip("/"),
                        "apiKeyEnv": "DSH_PROXY_API_KEY",
                        "models": [
                            {
                                "id": model,
                                "contextWindow": context_window,
                                "maxTokens": max_tokens,
                                "reasoningEfforts": False,
                            }
                        ],
                        "compat": {
                            "supportsDeveloperRole": False,
                            "maxTokensField": "max_tokens",
                        },
                        "retryPolicy": {"mode": "normal", "maxRetries": 0},
                    }
                }
            },
        },
        {
            "insert": [
                {
                    "id": "lego-rl-controls",
                    "name": plugin_path,
                    "config": {
                        "temperature": temperature,
                        "maxTokens": max_tokens,
                        "maxTurns": max_turns,
                        "budgetPath": budget_path,
                    },
                }
            ]
        },
    ]
    # Start with one native DSH conversation. Auxiliary LLM calls would otherwise
    # share the trial URL and could be mistaken for the trainable main session.
    for name in (
        "llm-deepseek",
        "llm-deepseek-account",
        "session-title-llm",
        "session-telemetry-otel",
        "compaction-basic",
        "command-compact",
        "tool-subagent",
        "tool-subagent-fork",
        "tool-subagent-control",
        "tool-plugin-manager",
    ):
        if compaction_threshold is not None and name == "compaction-basic":
            rows.append(
                {
                    "id": name,
                    "disabled": False,
                    "config": {
                        "thresholdRatio": compaction_threshold / context_window,
                        "headroomTokens": 0,
                        "maxTokens": max_tokens,
                        "retainRatio": 0.16,
                        "compactionRetries": 0,
                        "maxOverflowRetries": 0,
                    },
                }
            )
            continue
        if enable_subagents and name in {
            "tool-subagent",
            "tool-subagent-fork",
            "tool-subagent-control",
        }:
            continue
        rows.append({"id": name, "disabled": True})
    return rows
