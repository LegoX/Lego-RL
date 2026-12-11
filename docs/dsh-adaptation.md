# DeepSeek Harness

The adapter runs **one native DSH headless conversation per Harbor trial**.
Its model route points at the existing per-trial Lego-RL proxy; training tokens,
masks and log probabilities remain the proxy's responsibility. DSH's NDJSON is
diagnostic output, not a source to re-tokenize for training.

Implemented:

- Harbor adapter: `harbor_patch.agents.deepseek_harness:DeepSeekHarness`.
- Runtime version check, isolated per-trial `DSH_HOME`, configuration and task
  upload, final-event validation, and explicit error propagation.
- OpenAI Chat Completions route, exact served model name and temperature,
  per-request output-token cap, and an enforced model-step budget.
- `dsh` harness inference and per-trial endpoint injection, compatible with the
  existing mixed-harness definition format.
- Kubernetes loop config, scaffold template, small training example, preflight
  checks, and a runtime image recipe with an npm dependency lock.
- Offline tests using the actual published DSH runtime and a local scripted
  model server, including Bash tool execution, budget exhaustion, and HTTP errors.

This initial profile disables compaction, subagent tools, title-generation LLM
calls, built-in DeepSeek model routes and telemetry. That keeps auxiliary
conversations from contaminating the main training trajectory. The adapter also accepts optional `compaction_threshold` and
`enable_subagents` kwargs for evaluation. Harbor-provided MCP servers and `skills_dir` are rejected
until their mapping is implemented.

## Version contract

- DSH npm package: `@deepseek-ai/dsh@0.2.2-alpha.2`.
- Node runtime: `24.9.0` (DSH requires Node >=24.9).
- Upstream source inspected: `ce7073d51254c26cd63b22a60835b8f948deb447`.
- Install the Harbor fork and patches pinned in `scripts/setup_env.sh`.

The `controls.mjs` plugin uses the pinned version's `agent/request` waterfall to
set temperature and maxTokens. That upstream hook is deprecated, but this version
does not expose a replacement temperature control. Upgrade only with the real
runtime tests passing.

**top_p must be 1.0**, including validation. The pinned DSH call interface has no
top_p control; the adapter rejects unsupported values instead of ignoring them.
Choose the tool parser and chat template for the model you actually train.

DSH reports deliberate pre-step rejection as `blocked` with exit code 1. The
adapter accepts this as a bounded attempt only when its own budget marker
matches the configured step count. Harbor then runs the verifier, and the
existing loop classifies the captured trial as `max_turns_reached`. Other
nonzero exits remain errors. Agent completion does not imply verifier success.

## Build the runtime

On a machine with Docker:

```bash
docker build -t YOUR_REGISTRY/lego/dsh:0.2.2-alpha.2 \
  scripts/agent_runtimes/dsh
```

Distribute this image to the sandbox cluster through your normal image workflow.
The payload lives under `/opt/custom-agent-runtime/dsh`; the wrapper includes a
Node binary and the locked npm dependency tree. The initial image supports
**glibc Linux task images with Node's required shared libraries, including
libstdc++**. It does not yet support Alpine/musl.

The adapter intentionally does not install npm packages inside each trial. It
expects the mounted runtime, or an explicitly configured absolute `DSH_BINARY`
in a prebuilt task image. It fails setup if the executable is absent or reports
a different version. Pin the resulting image digest for reproducible training.

## Training configuration

Copy `scripts/train/examples/dsh.env` to an experiment config. Supply
`MODEL_PATH`, `TRAIN_FILES`, `VAL_FILES`, `TOOL_CALL_PARSER`, `K8S_KUBECONFIG`,
`HARBOR_AGENT_RUNTIME_IMAGE`, and the normal training environment from
`scripts/setup_env.sh`. Adjust GPU topology and sequence lengths for the model.

```bash
bash scripts/train/train.sh --preflight-only scripts/train/examples/dsh.env
# After preflight and a sandbox smoke test:
bash scripts/train/train.sh scripts/train/examples/dsh.env
```

The example uses synchronous FSDP, four prompts and two responses per prompt.
Its selected loop config is `src/verl_patch/config/agent_loop_config_dsh.yaml`.
The common training runner supplies the policy sampling temperature for each
trial. `DSH_CONTEXT_WINDOW` must fit `ROLLOUT_MAX_MODEL_LEN` and
`DSH_MAX_OUTPUT_TOKENS` must be smaller than that context window. There is no
automatic compaction in this profile.

For mixed training, place the DSH config's `harbor_cfg` under a `dsh` entry in
the existing `harnesses` map with `protocol: openai`, then add its selection
weight. Mixed training itself has not yet been exercised with DSH.

## Local verification without a GPU

With a compatible Harbor checkout and pytest, pytest-asyncio, numpy and
omegaconf installed:

```bash
PYTHONPATH=src:/path/to/harbor/src python -m pytest \
  tests/dsh/test_adapter.py tests/agent_loop/test_harness.py -q
```

With Node 24.9+ on PATH, install the locked runtime into its dedicated directory:

```bash
npm ci --prefix scripts/agent_runtimes/dsh --no-audit --no-fund
LEGO_DSH_TEST_BINARY="$PWD/scripts/agent_runtimes/dsh/node_modules/.bin/dsh" \
  PYTHONPATH=src:/path/to/harbor/src python -m pytest tests/dsh -q
```

The real-runtime tests use a local HTTP server, a temporary working directory,
and synthetic replies. They use no model credentials and require no GPU.
Without `LEGO_DSH_TEST_BINARY`, the native runtime and proxy tests skip.
