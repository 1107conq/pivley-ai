/** Shared by the browser and the server. */

export type Role = "user" | "assistant";

export interface ChatMessage {
  role: Role;
  content: string;
}

/** The reply is streamed as one JSON object per line. */
export type StreamEvent =
  | { type: "text"; text: string }
  /** The answer hit the length limit. */
  | { type: "truncated" }
  /** The model declined. Anything streamed so far should be discarded. */
  | { type: "refused" }
  | { type: "error"; message: string }
  | { type: "done" };

export const MAX_MESSAGE_CHARS = 50_000;
export const MAX_HISTORY_MESSAGES = 40;
export const MAX_HISTORY_CHARS = 200_000;

/** Keeps the newest messages that fit, always starting on a user message. */
export function trimHistory(messages: ChatMessage[]): ChatMessage[] {
  let total = 0;
  let start = messages.length;
  while (start > 0 && messages.length - start < MAX_HISTORY_MESSAGES) {
    total += messages[start - 1].content.length;
    if (total > MAX_HISTORY_CHARS) break;
    start--;
  }
  while (start < messages.length && messages[start].role !== "user") start++;
  return messages.slice(start);
}

/** Splits a byte stream into StreamEvents, whatever the chunk boundaries. */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) if (line) yield JSON.parse(line) as StreamEvent;
      if (done) return;
    }
  } finally {
    reader.releaseLock();
  }
}
