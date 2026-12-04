// Pinned to @deepseek-ai/dsh 0.2.2-alpha.2. agent/request is deprecated upstream,
// but this version has no replacement for per-request temperature controls.
import { writeFileSync } from 'node:fs';

export default function legoRlControls(ctx, config) {
  const counts = new WeakMap();
  const lastSteps = new WeakMap();
  ctx.on('agent/request', async ({ agent, turn, step }, next) => {
    const proposed = await next();
    const key = `${turn}:${step}`;
    if (lastSteps.get(agent) !== key) {
      counts.set(agent, (counts.get(agent) ?? 0) + 1);
      lastSteps.set(agent, key);
    }
    return { ...proposed, temperature: config.temperature, maxTokens: config.maxTokens };
  });
  ctx.on('agent/pre-step', async ({ agent }, next) => {
    if ((counts.get(agent) ?? 0) >= config.maxTurns) {
      writeFileSync(config.budgetPath, JSON.stringify({
        reason: 'max_turns_reached', modelSteps: counts.get(agent),
      }) + '\n');
      return { kind: 'reject' };
    }
    return next();
  });
}
