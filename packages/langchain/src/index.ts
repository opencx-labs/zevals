import {
  AIMessage as LCAIMessage,
  BaseMessage as LCBaseMessage,
  HumanMessage as LCHumanMessage,
  SystemMessage as LCSystemMessage,
  ToolMessage as LCToolMessage,
} from '@langchain/core/messages';
import { Agent, Judge, Message, SyntheticUser, z } from '@zevals/core';

/**
 * Minimal structural interface for a LangChain runnable that maps messages to a message.
 *
 * Intentionally loose so that runnables/models from any `@langchain/core` version are
 * accepted without casts, even when the installed version differs from the one zevals
 * was built against.
 */
export interface LangChainMessagesRunnableLike {
  invoke(
    messages: unknown,
    options?: unknown,
  ): Promise<{
    content: { toString(): string };
    tool_calls?: Array<{ id?: string; name: string; args: Record<string, unknown> }>;
  }>;
}

/**
 * Minimal structural interface for a LangChain chat model that supports structured output.
 * See {@link LangChainMessagesRunnableLike} for why this is not typed as `BaseChatModel`.
 */
export interface LangChainStructuredOutputModelLike {
  withStructuredOutput?(
    schema: unknown,
    config?: unknown,
  ): { invoke(messages: unknown, options?: unknown): Promise<unknown> };
}

export function langChainMessageToZEvals(message: LCBaseMessage): Message | undefined {
  if (message.getType() === 'system') {
    return {
      role: 'system',
      content: message.content.toString(),
    };
  }
  if (message.getType() === 'ai') {
    const aiMessage = message as LCAIMessage;
    return {
      role: 'assistant',
      content: message.content.toString(),
      tool_calls: aiMessage.tool_calls?.map((tc) => ({ id: tc.id, name: tc.name, args: tc.args })),
    };
  } else if (message.getType() === 'human') {
    return {
      role: 'user',
      content: message.content.toString(),
    };
  } else if (message.getType() === 'tool') {
    const m = message as LCToolMessage;
    return {
      role: 'tool',
      name: m.name ?? '_unknown_',
      tool_call_id: m.tool_call_id,
      content: JSON.parse(m.content.toString()),
    };
  }
}

export function langChainMessagesToZEvals(messages: LCBaseMessage[]): Message[] {
  return messages.flatMap((m) => {
    const zevalsMessage = langChainMessageToZEvals(m);
    return zevalsMessage ? [zevalsMessage] : [];
  });
}

/**
 * Converts one message. Assistant tool calls are not converted: a single message cannot tell
 * whether its calls are answered, and providers reject unanswered ones. Convert whole transcripts
 * with {@link langChainMessagesFromZEvals}, which keeps the answered calls.
 */
export function langChainMessageFromZEvals(messages: Message): LCBaseMessage | undefined {
  if (messages.role === 'system') {
    return new LCSystemMessage(messages.content);
  } else if (messages.role === 'user') {
    return new LCHumanMessage(messages.content);
  } else if (messages.role === 'assistant') {
    return new LCAIMessage(messages.content);
  } else if (messages.role === 'tool') {
    return new LCToolMessage({
      tool_call_id: messages.tool_call_id ?? crypto.randomUUID(),
      name: messages.name,
      content: JSON.stringify(messages.content),
    });
  }
}

/** Ids answered by the run of tool messages directly after `messages[index]`. */
function answeredToolCallIds(messages: Message[], index: number): Set<string> {
  const ids = new Set<string>();
  for (let i = index + 1; i < messages.length; i++) {
    const next = messages[i];
    if (next.role !== 'tool') break;
    if (next.tool_call_id !== undefined) ids.add(next.tool_call_id);
  }
  return ids;
}

/**
 * Converts a transcript. An assistant tool call is kept (id, name and args) only when the tool
 * messages directly after it answer it by id, as providers such as OpenAI require. Other calls are
 * left out, as before: a zevals agent turn records the calls it made but not their results, and an
 * id-less call cannot be matched to a result.
 */
export function langChainMessagesFromZEvals(messages: Message[]): LCBaseMessage[] {
  return messages.flatMap((m, index) => {
    if (m.role === 'assistant' && m.tool_calls?.length) {
      const answered = answeredToolCallIds(messages, index);
      return [
        new LCAIMessage({
          content: m.content,
          tool_calls: m.tool_calls
            .filter((tc) => tc.id !== undefined && answered.has(tc.id))
            .map(({ id, name, args }) => ({ id, name, args })),
        }),
      ];
    }
    const lcMessage = langChainMessageFromZEvals(m);
    return lcMessage ? [lcMessage] : [];
  });
}

export function langChainZEvalsSyntheticUser({
  runnable,
}: {
  runnable: LangChainMessagesRunnableLike;
}): SyntheticUser {
  return {
    async respond(params) {
      const lcMessages = langChainMessagesFromZEvals(params.messages);

      const userResponse = await runnable.invoke(lcMessages);

      return { role: 'user', content: userResponse.content.toString() };
    },
  };
}

export function langChainZEvalsAgent({
  runnable,
}: {
  runnable: LangChainMessagesRunnableLike;
}): Agent {
  return {
    async invoke({ messages }) {
      const lcMessages = langChainMessagesFromZEvals(messages);

      const response = await runnable.invoke(lcMessages);

      return {
        message: {
          role: 'assistant',
          content: response.content.toString(),
          tool_calls: response.tool_calls?.map((tc) => ({
            id: tc.id,
            name: tc.name,
            args: tc.args,
          })),
        },
      };
    },
  };
}

export function langChainZEvalsJudge({
  model,
}: {
  model: LangChainStructuredOutputModelLike;
}): Judge {
  return {
    async invoke({ messages, schema }) {
      const lcMessages = langChainMessagesFromZEvals(messages);

      // `schema` is a zod 4 schema (the zod @zevals/core ships). LangChain integrations built
      // for zod 3 turn it into an empty JSON Schema, so pass JSON Schema (draft-07, the
      // dialect LangChain itself emits) and validate the answer with zod here.
      // `strict: true` keeps OpenAI on strict structured outputs, which LangChain only turns on
      // by itself for zod schemas; providers without a strict mode ignore the option.
      const structuredModel = model.withStructuredOutput?.(
        z.toJSONSchema(schema, { target: 'draft-7' }),
        { strict: true },
      );
      if (!structuredModel) {
        throw new Error('Given model does not support structured output');
      }

      const output = schema.parse(await structuredModel.invoke(lcMessages));

      return { output };
    },
  };
}
