import type { ChatMessage, StreamEvent } from "@/lib/protocol";

export interface ChatRequest {
  apiKey: string;
  model: string;
  /** Where to send the request, for providers whose address is a setting. */
  baseURL?: string;
  system: string;
  messages: ChatMessage[];
  signal: AbortSignal;
}

export interface Provider {
  /** Company name, used when someone asks Pivley what it runs on. */
  maker: string;
  keyName: string;
  /** For self-hosted models: the setting that holds the server's address. */
  urlName?: string;
  defaultModel: string;
  stream(request: ChatRequest): AsyncIterable<StreamEvent>;
}

/** Upper limit on one reply, including the model's thinking. */
export const MAX_OUTPUT_TOKENS = 16_000;
