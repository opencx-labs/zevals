import { faithfulnessCriterion, Judge, Message } from '@zevals/core';

/** A judge that returns the given outputs in order: claim extraction first, then verification. */
function scriptedJudge(outputs: Array<unknown>): Judge {
  let call = 0;
  return {
    async invoke({ schema }) {
      return { output: schema.parse(outputs[call++]) };
    },
  };
}

const messages: Array<Message> = [
  { role: 'user', content: 'Tell me about order 42.' },
  {
    role: 'assistant',
    content: 'Order 42 shipped. It weighs 2kg. It is blue. It was gift-wrapped.',
  },
];

const claims = ['Order 42 shipped', 'It weighs 2kg', 'It is blue', 'It was gift-wrapped'];

/** Evaluates with four claims, of which the first `supportedCount` are supported. */
function evaluateWith(supportedCount: number, scoreThreshold?: number) {
  const results = claims.map((_, i) => ({ claim_index: i, supported: i < supportedCount }));
  return faithfulnessCriterion({
    judge: scriptedJudge([{ claims }, { results }]),
    scoreThreshold,
  }).evaluate({ messages });
}

describe('faithfulnessCriterion score', () => {
  it('passes the default threshold when every claim is supported', async () => {
    const result = await evaluateWith(4);

    expect(result.status).toBe('success');
    expect(result.reason).toBe('100% of claims supported by context');
  });

  it('fails the default threshold when any claim is unsupported', async () => {
    const result = await evaluateWith(3);

    expect(result.status).toBe('failure');
    expect(result.reason).toBe('75% of claims supported by context');
  });

  it('keeps fractional scores and passes above the threshold', async () => {
    const result = await evaluateWith(3, 0.5);

    expect(result.status).toBe('success');
    expect(result.reason).toBe('75% of claims supported by context');
  });

  it('passes when the score equals the threshold exactly', async () => {
    const result = await evaluateWith(2, 0.5);

    expect(result.status).toBe('success');
    expect(result.reason).toBe('50% of claims supported by context');
  });

  it('fails when the score is below the threshold', async () => {
    const result = await evaluateWith(1, 0.5);

    expect(result.status).toBe('failure');
    expect(result.reason).toBe('25% of claims supported by context');
  });

  it('passes a zero threshold when the judge judged every claim', async () => {
    const result = await evaluateWith(0, 0);

    expect(result.status).toBe('success');
    expect(result.reason).toBe('0% of claims supported by context');
  });

  it('fails when the judge returns no verdicts, even with a zero threshold', async () => {
    for (const scoreThreshold of [undefined, 0]) {
      const result = await faithfulnessCriterion({
        judge: scriptedJudge([{ claims }, { results: [] }]),
        scoreThreshold,
      }).evaluate({ messages });

      expect(result.status).toBe('failure');
      expect(result.reason).toMatch(/no verdict/);
    }
  });

  it('fails when the judge leaves some claims without a verdict, even with a zero threshold', async () => {
    const result = await faithfulnessCriterion({
      judge: scriptedJudge([
        { claims },
        {
          results: [
            { claim_index: 0, supported: true },
            { claim_index: 0, supported: true },
            { claim_index: 1, supported: true },
            { claim_index: 7, supported: true },
          ],
        },
      ]),
      scoreThreshold: 0,
    }).evaluate({ messages });

    expect(result.status).toBe('failure');
    expect(result.reason).toMatch(/no verdict/);
    expect(result.reason).toContain('[Claim 2]');
    expect(result.reason).toContain('[Claim 3]');
  });

  it('counts a claim with conflicting duplicate verdicts as unsupported', async () => {
    const result = await faithfulnessCriterion({
      judge: scriptedJudge([
        { claims },
        {
          results: [
            ...claims.map((_, i) => ({ claim_index: i, supported: true })),
            { claim_index: 2, supported: false },
          ],
        },
      ]),
    }).evaluate({ messages });

    expect(result.status).toBe('failure');
    expect(result.reason).toBe('75% of claims supported by context');
  });

  it('ignores verdicts for claim indexes that do not exist, in the score and the output', async () => {
    const result = await faithfulnessCriterion({
      judge: scriptedJudge([
        { claims },
        {
          results: [
            { claim_index: 0, supported: true },
            { claim_index: -1, supported: false },
            { claim_index: 1, supported: true },
            { claim_index: 9, supported: false },
            { claim_index: 2, supported: true },
            { claim_index: 2.5, supported: false },
            { claim_index: 3, supported: true },
          ],
        },
      ]),
    }).evaluate({ messages });

    expect(result.status).toBe('success');
    expect(result.reason).toBe('100% of claims supported by context');
    expect(result.output.results).toEqual(claims.map((claim) => ({ claim, supported: true })));
  });

  it('does not count invalid claim indexes as verdicts for real claims', async () => {
    const result = await faithfulnessCriterion({
      judge: scriptedJudge([
        { claims },
        {
          results: [
            { claim_index: 0, supported: true },
            { claim_index: 1, supported: true },
            { claim_index: -1, supported: true },
            { claim_index: 4, supported: true },
            { claim_index: 2.5, supported: true },
          ],
        },
      ]),
    }).evaluate({ messages });

    expect(result.status).toBe('failure');
    expect(result.reason).toBe('Judge returned no verdict for [Claim 2], [Claim 3]');
    expect(result.output.results).toEqual([
      { claim: 'Order 42 shipped', supported: true },
      { claim: 'It weighs 2kg', supported: true },
    ]);
  });

  it('fails the default threshold when every returned verdict is supported but some claims have none', async () => {
    const result = await faithfulnessCriterion({
      judge: scriptedJudge([
        { claims },
        {
          results: [
            { claim_index: 0, supported: true },
            { claim_index: 1, supported: true },
          ],
        },
      ]),
    }).evaluate({ messages });

    expect(result.status).toBe('failure');
    expect(result.reason).toBe('Judge returned no verdict for [Claim 2], [Claim 3]');
    expect(result.output.results).toEqual([
      { claim: 'Order 42 shipped', supported: true },
      { claim: 'It weighs 2kg', supported: true },
    ]);
  });

  it('still passes when the text makes no claims', async () => {
    const result = await faithfulnessCriterion({
      judge: scriptedJudge([{ claims: [] }]),
    }).evaluate({ messages });

    expect(result).toEqual({ status: 'success', output: { results: [] } });
  });
});
