import type { JSONSchema7 } from '@ai-sdk/provider';
import { Agent, Judge, Message, SyntheticUser, z } from '@zevals/core';
import {
  CoreMessage,
  generateObject,
  jsonSchema,
  LanguageModelV1,
  TextPart,
  ToolCallPart,
  ToolCallUnion,
  ToolSet,
} from 'ai';

/**
 * Converts one message. Assistant tool calls are not converted: a single message cannot tell
 * whether its calls are answered, and providers reject unanswered ones. The agent, judge and
 * synthetic user from this package convert whole transcripts and keep the answered calls.
 */
export function vercelCoreMessageFromZEvalsMessage(message: Message): CoreMessage {
  if (message.role === 'system' || message.role === 'user' || message.role === 'assistant') {
    return message;
  }

  return {
    role: 'tool',
    content: [
      {
        result: message.content,
        toolCallId: message.tool_call_id ?? '',
        toolName: message.name,
        type: 'tool-result',
      },
    ],
  };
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
 * Converts a transcript. An assistant tool call becomes a `tool-call` part only when the tool
 * messages directly after it answer it by id, as providers such as OpenAI require. Other calls are
 * left out, as before: a zevals agent turn records the calls it made but not their results, and an
 * id-less call cannot be matched to a result (AI SDK 4 requires `toolCallId`).
 */
function vercelCoreMessagesFromZEvalsMessages(messages: Message[]): Array<CoreMessage> {
  return messages.map((message, index) => {
    if (message.role !== 'assistant' || !message.tool_calls?.length) {
      return vercelCoreMessageFromZEvalsMessage(message);
    }
    const answered = answeredToolCallIds(messages, index);
    const toolCallParts = message.tool_calls.flatMap(
      ({ id, name, args }): Array<ToolCallPart> =>
        id !== undefined && answered.has(id)
          ? [{ type: 'tool-call', toolCallId: id, toolName: name, args }]
          : [],
    );
    if (toolCallParts.length === 0) return message;

    const textParts: Array<TextPart> =
      message.content === '' ? [] : [{ type: 'text', text: message.content }];
    // Only `content` changes; the rest of the message is passed through as before.
    return { ...message, content: [...textParts, ...toolCallParts] };
  });
}

export function vercelZEvalsJudge({ model }: { model: LanguageModelV1 }): Judge {
  return {
    async invoke(params) {
      const messages = vercelCoreMessagesFromZEvalsMessages(params.messages);
      const schema = params.schema;
      // `schema` is a zod 4 schema (the zod @zevals/core ships). AI SDK 4 can only convert
      // zod 3 schemas itself, so pass JSON Schema (draft-07, the dialect AI SDK 4 emits) and
      // validate the answer with zod here.
      const { object } = await generateObject({
        model,
        schema: jsonSchema<z.infer<typeof schema>>(
          // zod's payload type is its own JSON Schema type; the value is plain draft-07 JSON Schema.
          z.toJSONSchema(schema, { target: 'draft-7' }) as JSONSchema7,
          {
            validate(value) {
              const result = schema.safeParse(value);
              return result.success
                ? { success: true, value: result.data }
                : { success: false, error: result.error };
            },
          },
        ),
        messages,
      });

      return { output: object };
    },
  };
}

export function vercelZEvalsSyntheticUser({
  runnable,
}: {
  runnable: (params: { messages: Array<CoreMessage> }) => Promise<{ text: string }>;
}): SyntheticUser {
  return {
    async respond(params) {
      const messages = vercelCoreMessagesFromZEvalsMessages(params.messages);
      const { text } = await runnable({ messages });

      return {
        role: 'user',
        content: text,
      };
    },
  };
}

export function vercelZEvalsAgent({
  runnable,
}: {
  runnable: (params: {
    messages: Array<CoreMessage>;
  }) => Promise<{ text: string; toolCalls?: Array<ToolCallUnion<ToolSet>> }>;
}): Agent {
  return {
    async invoke(params) {
      const messages = vercelCoreMessagesFromZEvalsMessages(params.messages);
      const { text, toolCalls } = await runnable({ messages });

      return {
        message: {
          role: 'assistant',
          content: text,
          tool_calls: toolCalls?.map((tc) => ({
            args: tc.args,
            name: tc.toolName,
            id: tc.toolCallId,
          })),
        },
      };
    },
  };
}
