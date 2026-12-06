import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';

// `aiEval` starts `criterion.evaluate()` as soon as its segment runs, but `evaluate()` only
// collects the eval promises after the last segment. A criterion that rejects while a later
// segment is still waiting on I/O must not surface as an unhandled rejection, which under
// Node's default (and strict) mode terminates the process.
//
// Each scenario runs in a child process under `--unhandled-rejections=strict`, so a regression
// shows up as a crashed child instead of crashing (or being swallowed by) the test runner.

const corePath = createRequire(import.meta.url).resolve('@zevals/core');

const childScript = `
const { evaluate, message, aiEval } = require(process.env.ZEVALS_CORE);
const { scenario, criterionDelayMs } = JSON.parse(process.env.ZEVALS_SCENARIO);

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const rejecting = {
  name: 'rejecting',
  evaluate: async () => {
    if (criterionDelayMs > 0) await delay(criterionDelayMs);
    throw new Error('criterion failed');
  },
};
// Later segments wait on a timer, like a real agent or LLM call would.
const later =
  scenario === 'pending'
    ? { evaluate: async () => { await delay(50); return []; } }
    : { evaluate: async () => { await delay(20); throw new Error('later segment failed'); } };

const agent = { invoke: async () => ({ message: { role: 'assistant', content: 'hi' } }) };

evaluate({
  agent,
  segments: [message({ role: 'user', content: 'Hello' }), aiEval(rejecting), later],
}).then(
  () => console.log(JSON.stringify({ outcome: 'resolved' })),
  (error) => console.log(JSON.stringify({ outcome: 'rejected', message: error.message })),
);
`;

function runScenario(scenario: { scenario: 'pending' | 'throwing'; criterionDelayMs: number }) {
  const child = spawnSync(process.execPath, ['--unhandled-rejections=strict', '-e', childScript], {
    encoding: 'utf8',
    timeout: 10_000,
    env: {
      ...process.env,
      ZEVALS_CORE: corePath,
      ZEVALS_SCENARIO: JSON.stringify(scenario),
    },
  });

  return { status: child.status, stdout: child.stdout.trim(), stderr: child.stderr };
}

describe('eval promise rejections', () => {
  it('does not crash when a criterion rejects while a later segment is pending', () => {
    const child = runScenario({ scenario: 'pending', criterionDelayMs: 0 });

    expect(child.stderr).toBe('');
    expect(child.status).toBe(0);
    // The criterion's rejection still fails the evaluation; it is not turned into a result.
    expect(JSON.parse(child.stdout)).toEqual({ outcome: 'rejected', message: 'criterion failed' });
  });

  it.each([
    { when: 'before', criterionDelayMs: 0 },
    { when: 'after', criterionDelayMs: 60 },
  ])(
    'surfaces the later segment error when a criterion rejects $when it throws',
    ({ criterionDelayMs }) => {
      const child = runScenario({ scenario: 'throwing', criterionDelayMs });

      expect(child.stderr).toBe('');
      expect(child.status).toBe(0);
      expect(JSON.parse(child.stdout)).toEqual({
        outcome: 'rejected',
        message: 'later segment failed',
      });
    },
  );
});
