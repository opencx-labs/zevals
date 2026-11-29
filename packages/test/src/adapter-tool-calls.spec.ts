import { createOpenAI } from '@ai-sdk/openai';
import { AIMessage, BaseMessage, HumanMessage } from '@langchain/core/messages';
import { _convertMessagesToOpenAIParams } from '@langchain/openai';
import zevals, { Agent, Message } from '@zevals/core';
import {
  langChainMessageFromZEvals,
  langChainMessagesFromZEvals,
  langChainMessagesToZEvals,
  langChainMessageToZEvals,
  langChainZEvalsAgent,
} from '@zevals/langchain';
import { vercelCoreMessageFromZEvalsMessage, vercelZEvalsAgent } from '@zevals/vercel';
import { CoreMessage, generateText } from 'ai';

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

const lookup = { id: 'call_1', name: 'lookup_order', args: { orderId: '42' } };
const refund = { id: 'call_2', name: 'refund_order', args: { orderId: '42', amount: 10 } };

/** One assistant turn with text and two calls, both answered, then a final answer. */
const completeExchange: Array<Message> = [
  { role: 'user', content: 'Refund order 42' },
  { role: 'assistant', content: 'Looking it up.', tool_calls: [lookup, refund] },
  { role: 'tool', tool_call_id: 'call_1', name: 'lookup_order', content: { status: 'shipped' } },
  { role: 'tool', tool_call_id: 'call_2', name: 'refund_order', content: { refunded: true } },
  { role: 'assistant', content: 'Order 42 was refunded.' },
  { role: 'user', content: 'Thanks' },
];

/** What a zevals agent turn leaves behind: calls are recorded, their results are not. */
const unansweredOnly: Array<Message> = [
  { role: 'user', content: 'Where is order 42?' },
  { role: 'assistant', content: 'On it.', tool_calls: [lookup, refund] },
  { role: 'user', content: 'Hello?' },
];

/** An assistant turn with one answered call, one unanswered call and one id-less call. */
const partlyAnswered: Array<Message> = [
  { role: 'user', content: 'Refund order 42' },
  { role: 'assistant', content: '', tool_calls: [lookup, refund, { name: 'audit', args: {} }] },
  { role: 'tool', tool_call_id: 'call_1', name: 'lookup_order', content: { ok: true } },
  { role: 'tool', name: 'audit', content: { ok: true } },
];

// ---------------------------------------------------------------------------------------------
// OpenAI's tool pairing rule, checked on the request body a provider would actually receive
// ---------------------------------------------------------------------------------------------

type OpenAIChatMessage = {
  role: string;
  tool_call_id?: string;
  tool_calls?: Array<{ id?: string }>;
};

/**
 * OpenAI Chat Completions rejects (HTTP 400) a request in which an assistant message's tool calls
 * are not all answered by the tool messages directly after it, or a tool message answers no call
 * of the assistant message before that run of tool messages.
 */
function toolPairingViolations(messages: Array<OpenAIChatMessage>): Array<string> {
  const violations: Array<string> = [];
  let open: Array<string> = [];
  for (const message of messages) {
    if (message.role === 'tool') {
      const i = message.tool_call_id === undefined ? -1 : open.indexOf(message.tool_call_id);
      if (i === -1) violations.push(`result ${message.tool_call_id ?? '<no id>'} answers no call`);
      else open.splice(i, 1);
      continue;
    }
    violations.push(...open.map((id) => `call ${id} is never answered`));
    open = (message.tool_calls ?? []).map((tc) => tc.id ?? '<no id>');
  }
  violations.push(...open.map((id) => `call ${id} is never answered`));
  return violations;
}

/** The body ChatOpenAI would send for these messages (it builds it with this function). */
function openAIRequestFromLangChain(messages: Array<BaseMessage>): Array<OpenAIChatMessage> {
  return _convertMessagesToOpenAIParams(messages);
}

/** An OpenAI endpoint stand-in for @ai-sdk/openai: records request bodies, answers "ok". */
function mockOpenAI() {
  const requests: Array<Array<OpenAIChatMessage>> = [];
  const fetch = async (_url: unknown, init?: { body?: unknown }) => {
    const body: { messages: Array<OpenAIChatMessage> } = JSON.parse(String(init?.body));
    requests.push(body.messages);
    const reply = {
      id: 'chatcmpl-test',
      object: 'chat.completion',
      created: 0,
      model: 'gpt-4.1-mini',
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    };
    return new Response(JSON.stringify(reply), {
      headers: { 'content-type': 'application/json' },
    });
  };
  const model = createOpenAI({ apiKey: 'test', fetch }).chat('gpt-4.1-mini');
  return { model, requests };
}

describe('toolPairingViolations (the checker itself)', () => {
  it('flags an unanswered call and an orphaned result, and accepts a paired exchange', () => {
    expect(
      toolPairingViolations([
        { role: 'assistant', tool_calls: [{ id: 'a' }] },
        { role: 'user' },
        { role: 'tool', tool_call_id: 'b' },
      ]),
    ).toEqual(['call a is never answered', 'result b answers no call']);
    expect(
      toolPairingViolations([
        { role: 'assistant', tool_calls: [{ id: 'a' }, { id: 'a' }] },
        { role: 'tool', tool_call_id: 'a' },
      ]),
    ).toEqual(['call a is never answered']);
    expect(
      toolPairingViolations([
        { role: 'assistant', tool_calls: [{ id: 'a' }] },
        { role: 'tool', tool_call_id: 'a' },
        { role: 'assistant' },
      ]),
    ).toEqual([]);
  });
});

// ---------------------------------------------------------------------------------------------
// LangChain
// ---------------------------------------------------------------------------------------------

// `@zevals/langchain` is CommonJS and loads LangChain's CJS build, while this ESM test file loads
// its ESM build, so the message classes differ. Compare by type and fields, never by class.
function isMessage(value: unknown): value is BaseMessage {
  return (
    typeof value === 'object' &&
    value !== null &&
    'getType' in value &&
    typeof value.getType === 'function'
  );
}

function toolCallsOf(message: BaseMessage | undefined): Array<unknown> {
  if (message?.getType() !== 'ai' || !('tool_calls' in message)) {
    throw new Error('expected an AI message');
  }
  if (!Array.isArray(message.tool_calls)) throw new Error('expected tool_calls to be an array');
  return message.tool_calls;
}

function toolCallIdOf(message: BaseMessage | undefined): string {
  if (message?.getType() !== 'tool' || !('tool_call_id' in message)) {
    throw new Error('expected a tool message');
  }
  if (typeof message.tool_call_id !== 'string') throw new Error('expected a tool_call_id');
  return message.tool_call_id;
}

/** A LangChain runnable stand-in: records each input and answers with the given replies in turn. */
function recordingRunnable(replies: Array<AIMessage>) {
  const inputs: Array<Array<BaseMessage>> = [];
  return {
    inputs,
    async invoke(input: unknown) {
      if (!Array.isArray(input) || !input.every(isMessage)) {
        throw new Error('expected the runnable to receive messages');
      }
      inputs.push(input);
      return replies[Math.min(inputs.length - 1, replies.length - 1)];
    },
  };
}

describe('LangChain adapter: assistant tool calls', () => {
  it('keeps answered calls (id, name, args, text) paired with their results', () => {
    const lc = langChainMessagesFromZEvals(completeExchange);

    expect(lc[1].content).toBe('Looking it up.');
    expect(toolCallsOf(lc[1])).toEqual([lookup, refund]);
    expect(toolCallIdOf(lc[2])).toBe('call_1');
    expect(toolCallIdOf(lc[3])).toBe('call_2');
    expect(toolPairingViolations(openAIRequestFromLangChain(lc))).toEqual([]);
  });

  it('keeps only the answered call, and invents no id for the id-less one', () => {
    const lc = langChainMessagesFromZEvals(partlyAnswered);

    expect(lc[1].content).toBe('');
    expect(toolCallsOf(lc[1])).toEqual([lookup]);
  });

  it('does not keep a call whose result does not directly follow it', () => {
    const lc = langChainMessagesFromZEvals([
      { role: 'assistant', content: 'Checking', tool_calls: [lookup] },
      { role: 'user', content: 'Any news?' },
      { role: 'tool', tool_call_id: 'call_1', name: 'lookup_order', content: { ok: true } },
    ]);

    expect(toolCallsOf(lc[0])).toEqual([]);
  });

  it('does not copy the zevals-only `result` field into the LangChain call', () => {
    const lc = langChainMessagesFromZEvals([
      {
        role: 'assistant',
        content: '',
        tool_calls: [{ ...lookup, result: { status: 'shipped' } }],
      },
      {
        role: 'tool',
        tool_call_id: 'call_1',
        name: 'lookup_order',
        content: { status: 'shipped' },
      },
    ]);

    expect(toolCallsOf(lc[0])).toEqual([lookup]);
  });

  it('converts a transcript without tool messages exactly as before', () => {
    expect(JSON.stringify(langChainMessagesFromZEvals(unansweredOnly))).toBe(
      JSON.stringify([
        new HumanMessage('Where is order 42?'),
        new AIMessage('On it.'),
        new HumanMessage('Hello?'),
      ]),
    );
  });

  it('round-trips a complete exchange through langChainMessagesToZEvals', () => {
    expect(langChainMessagesToZEvals(langChainMessagesFromZEvals(completeExchange))).toMatchObject(
      completeExchange,
    );
  });

  it('leaves langChainMessageFromZEvals unchanged: one message cannot tell if its calls are answered', () => {
    expect(JSON.stringify(langChainMessageFromZEvals(completeExchange[1]))).toBe(
      JSON.stringify(new AIMessage('Looking it up.')),
    );
  });

  it('sends the agent runnable answered calls only', async () => {
    const runnable = recordingRunnable([new AIMessage('ok')]);
    await langChainZEvalsAgent({ runnable }).invoke({ messages: partlyAnswered });

    expect(toolCallsOf(runnable.inputs[0][1])).toEqual([lookup]);
  });

  it("does not resend the agent's own unanswered calls on the next turn", async () => {
    const runnable = recordingRunnable([
      new AIMessage({ content: '', tool_calls: [{ id: 'call_agent', name: 'lookup', args: {} }] }),
      new AIMessage('ok'),
    ]);

    const { messages } = await zevals.evaluate({
      agent: langChainZEvalsAgent({ runnable }),
      segments: [
        zevals.message({ role: 'user', content: 'Where is order 42?' }),
        zevals.agentResponse(),
        zevals.message({ role: 'user', content: 'Hello?' }),
        zevals.agentResponse(),
      ],
    });

    // The transcript still records the call for criteria such as aiToolsCalled...
    expect(messages[1]).toMatchObject({ tool_calls: [{ id: 'call_agent' }] });
    // ...but the model is never sent a call that has no result.
    expect(runnable.inputs).toHaveLength(2);
    expect(toolPairingViolations(openAIRequestFromLangChain(runnable.inputs[1]))).toEqual([]);
  });

  // The pattern of examples/simple-example-agent.ts with a tool-bound model: session state keeps
  // the model's replies (with their calls) but not the tool results the agent handled itself.
  it('does not resend unanswered calls kept in agent session state', async () => {
    const runnable = recordingRunnable([
      new AIMessage({ content: '', tool_calls: [{ id: 'call_1', name: 'get_date', args: {} }] }),
      new AIMessage('ok'),
    ]);
    const sessionState: Array<Message> = [];
    const agent: Agent = {
      async invoke({ messages }) {
        const userMessage = messages.findLast((m) => m.role === 'user');
        if (userMessage) sessionState.push(userMessage);
        const response = await runnable.invoke(langChainMessagesFromZEvals(sessionState));
        const zevalsResponse = langChainMessageToZEvals(response);
        if (zevalsResponse) sessionState.push(zevalsResponse);
        return { message: { role: 'assistant', content: response.content.toString() } };
      },
    };

    await zevals.evaluate({
      agent,
      segments: [
        zevals.message({ role: 'user', content: 'What day is it?' }),
        zevals.agentResponse(),
        zevals.message({ role: 'user', content: 'And tomorrow?' }),
        zevals.agentResponse(),
      ],
    });

    expect(sessionState[1]).toMatchObject({ tool_calls: [{ id: 'call_1' }] });
    expect(toolPairingViolations(openAIRequestFromLangChain(runnable.inputs[1]))).toEqual([]);
  });

  it('does not mutate the transcript', async () => {
    const transcript = structuredClone([...completeExchange, ...partlyAnswered]);
    const snapshot = structuredClone(transcript);

    const runnable = recordingRunnable([new AIMessage('ok')]);
    await langChainZEvalsAgent({ runnable }).invoke({ messages: transcript });
    openAIRequestFromLangChain(runnable.inputs[0]);

    expect(transcript).toEqual(snapshot);
  });
});

// ---------------------------------------------------------------------------------------------
// Vercel AI SDK (ai@4)
// ---------------------------------------------------------------------------------------------

/** The messages a vercelZEvalsAgent hands its runnable for this transcript. */
async function vercelAgentInput(messages: Array<Message>): Promise<Array<CoreMessage>> {
  const inputs: Array<Array<CoreMessage>> = [];
  await vercelZEvalsAgent({
    async runnable({ messages }) {
      inputs.push(messages);
      return { text: 'ok' };
    },
  }).invoke({ messages });
  return inputs[0];
}

describe('Vercel adapter: assistant tool calls', () => {
  it('turns answered calls into tool-call parts paired with their results', async () => {
    const input = await vercelAgentInput(completeExchange);

    expect(input[1]).toMatchObject({
      role: 'assistant',
      content: [
        { type: 'text', text: 'Looking it up.' },
        { type: 'tool-call', toolCallId: 'call_1', toolName: 'lookup_order', args: lookup.args },
        { type: 'tool-call', toolCallId: 'call_2', toolName: 'refund_order', args: refund.args },
      ],
    });
    expect(input[2]).toMatchObject({ role: 'tool', content: [{ toolCallId: 'call_1' }] });
    expect(input[3]).toMatchObject({ role: 'tool', content: [{ toolCallId: 'call_2' }] });
  });

  it('keeps only the answered call, with no empty text part and no invented id', async () => {
    const input = await vercelAgentInput(partlyAnswered);

    expect(input[1].content).toEqual([
      { type: 'tool-call', toolCallId: 'call_1', toolName: 'lookup_order', args: lookup.args },
    ]);
  });

  it('does not let an id-less result (sent as toolCallId "") answer an empty-id call', async () => {
    const assistant: Message = {
      role: 'assistant',
      content: 'Checking',
      tool_calls: [{ id: '', name: 'lookup_order', args: {} }],
    };
    const input = await vercelAgentInput([
      assistant,
      { role: 'tool', name: 'lookup_order', content: { ok: true } },
    ]);

    expect(input[0]).toBe(assistant);
  });

  it('does not keep a call whose result does not directly follow it', async () => {
    const assistant: Message = { role: 'assistant', content: 'Checking', tool_calls: [lookup] };
    const input = await vercelAgentInput([
      assistant,
      { role: 'user', content: 'Any news?' },
      { role: 'tool', tool_call_id: 'call_1', name: 'lookup_order', content: { ok: true } },
    ]);

    expect(input[0]).toBe(assistant);
  });

  it('converts a transcript without tool messages exactly as before (same objects)', async () => {
    const input = await vercelAgentInput(unansweredOnly);

    expect(input).toHaveLength(unansweredOnly.length);
    input.forEach((message, i) => expect(message).toBe(unansweredOnly[i]));
  });

  it('leaves vercelCoreMessageFromZEvalsMessage unchanged: one message cannot tell if its calls are answered', () => {
    expect(vercelCoreMessageFromZEvalsMessage(completeExchange[1])).toBe(completeExchange[1]);
  });

  it('produces an OpenAI request that satisfies the tool pairing rule', async () => {
    const openAI = mockOpenAI();
    await vercelZEvalsAgent({
      runnable: ({ messages }) => generateText({ model: openAI.model, messages }),
    }).invoke({ messages: completeExchange });

    expect(openAI.requests[0][1].tool_calls?.map((tc) => tc.id)).toEqual(['call_1', 'call_2']);
    expect(toolPairingViolations(openAI.requests[0])).toEqual([]);
  });

  it("does not resend the agent's own unanswered calls on the next turn", async () => {
    const openAI = mockOpenAI();
    let turn = 0;

    const { messages } = await zevals.evaluate({
      agent: vercelZEvalsAgent({
        async runnable({ messages }) {
          // Turn 1 stands in for a tool-using generateText step whose results stay in the agent.
          if (turn++ === 0) {
            return {
              text: '',
              toolCalls: [
                { type: 'tool-call', toolCallId: 'call_agent', toolName: 'lookup', args: {} },
              ],
            };
          }
          return generateText({ model: openAI.model, messages });
        },
      }),
      segments: [
        zevals.message({ role: 'user', content: 'Where is order 42?' }),
        zevals.agentResponse(),
        zevals.message({ role: 'user', content: 'Hello?' }),
        zevals.agentResponse(),
      ],
    });

    expect(messages[1]).toMatchObject({ tool_calls: [{ id: 'call_agent' }] });
    expect(openAI.requests).toHaveLength(1);
    expect(toolPairingViolations(openAI.requests[0])).toEqual([]);
  });

  it('does not mutate the transcript', async () => {
    const transcript = structuredClone([...completeExchange, ...partlyAnswered]);
    const snapshot = structuredClone(transcript);
    const openAI = mockOpenAI();

    await vercelZEvalsAgent({
      runnable: ({ messages }) => generateText({ model: openAI.model, messages }),
    }).invoke({ messages: transcript });

    expect(transcript).toEqual(snapshot);
  });
});
