import type { ChatMessage, StreamEvent } from "@/lib/protocol";

export interface ChatRequest {
  apiKey: string;
  model: string;
  system: string;
  messages: ChatMessage[];
  signal: AbortSignal;
}

export interface Provider {
  /** Company name, used when someone asks Pivley what it runs on. */
  maker: string;
  keyName: string;
  defaultModel: string;
  stream(request: ChatRequest): AsyncIterable<StreamEvent>;
}

/** Upper limit on one reply, including the model's thinking. */
export const MAX_OUTPUT_TOKENS = 16_000;
