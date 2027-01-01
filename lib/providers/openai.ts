import OpenAI from "openai";
import { MAX_OUTPUT_TOKENS, type Provider } from "./types";

/** Works for OpenAI and for any service with an OpenAI-compatible API. */
function openAICompatible(
  options: Omit<Provider, "stream"> & { baseURL?: string },
): Provider {
  const { baseURL, ...provider } = options;
  return {
    ...provider,
    async *stream({ apiKey, model, system, messages, signal, baseURL: url }) {
      const client = new OpenAI({ apiKey, baseURL: url ?? baseURL });
      const stream = await client.chat.completions.create(
        {
          model,
          max_completion_tokens: MAX_OUTPUT_TOKENS,
          stream: true,
          messages: [{ role: "system", content: system }, ...messages],
        },
        { signal },
      );
      for await (const chunk of stream) {
        const choice = chunk.choices[0];
        if (!choice) continue;
        if (choice.delta?.content) yield { type: "text", text: choice.delta.content };
        if (choice.finish_reason === "length") yield { type: "truncated" };
        if (choice.finish_reason === "content_filter") yield { type: "refused" };
      }
    },
  };
}

/** Pivley's own model, trained from scratch (see model/README.md). */
export const pivley = openAICompatible({
  maker: "Pivley",
  keyName: "PIVLEY_API_KEY",
  urlName: "PIVLEY_MODEL_URL",
  defaultModel: "pivley",
});

export const openai = openAICompatible({
  maker: "OpenAI",
  keyName: "OPENAI_API_KEY",
  defaultModel: "gpt-6.2-sol",
  baseURL: "https://api.openai.com/v1",
});

export const gemini = openAICompatible({
  maker: "Google",
  keyName: "GEMINI_API_KEY",
  defaultModel: "gemini-3.8-flash",
  baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
});
