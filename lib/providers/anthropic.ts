import Anthropic from "@anthropic-ai/sdk";
import { MAX_OUTPUT_TOKENS, type Provider } from "./types";

/** Models that can hand a declined request to another Claude model. */
const SUPPORTS_FALLBACK = new Set([
  "claude-fable-5-2",
  "claude-fable-5-1",
  "claude-opus-5-6",
  "claude-opus-5-5",
  "claude-opus-5",
  "claude-sonnet-5-6",
  "claude-sonnet-5-5",
]);

export const anthropic: Provider = {
  maker: "Anthropic",
  keyName: "ANTHROPIC_API_KEY",
  defaultModel: "claude-opus-5-6",

  async *stream({ apiKey, model, system, messages, signal }) {
    const client = new Anthropic({ apiKey });
    const stream = client.beta.messages.stream(
      {
        model,
        max_tokens: MAX_OUTPUT_TOKENS,
        system,
        messages,
        cache_control: { type: "ephemeral" },
        output_config: { effort: "medium" },
        ...(SUPPORTS_FALLBACK.has(model) && {
          betas: ["server-side-fallback-2026-07-01"],
          fallbacks: "default" as const,
        }),
      },
      { signal },
    );

    for await (const event of stream) {
      if (event.type === "content_block_delta" && event.delta.type === "text_delta") {
        yield { type: "text", text: event.delta.text };
      } else if (event.type === "message_delta") {
        if (event.delta.stop_reason === "refusal") yield { type: "refused" };
        if (event.delta.stop_reason === "max_tokens") yield { type: "truncated" };
      }
    }
  },
};
