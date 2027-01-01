import { anthropic } from "./anthropic";
import { gemini, openai } from "./openai";
import type { Provider } from "./types";

const providers: Record<string, Provider> = { anthropic, openai, gemini };

export class SetupError extends Error {}

/** Picks the provider from AI_PROVIDER, or else the first one that has a key. */
export function resolveProvider(env: Record<string, string | undefined> = process.env) {
  const named = env.AI_PROVIDER?.trim().toLowerCase();
  const provider = named
    ? providers[named]
    : Object.values(providers).find((p) => env[p.keyName]?.trim());

  if (named && !provider) {
    throw new SetupError(`AI_PROVIDER must be one of: ${Object.keys(providers).join(", ")}`);
  }
  const apiKey = provider && env[provider.keyName]?.trim();
  if (!provider || !apiKey) {
    throw new SetupError(`${(provider ?? anthropic).keyName} is not set`);
  }
  return { provider, apiKey, model: env.AI_MODEL?.trim() || provider.defaultModel };
}
