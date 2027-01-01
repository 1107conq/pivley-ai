import { anthropic } from "./anthropic";
import { gemini, openai, pivley } from "./openai";
import type { Provider } from "./types";

/** In order of preference when AI_PROVIDER isn't set. */
const providers: Record<string, Provider> = { pivley, anthropic, openai, gemini };

export class SetupError extends Error {}

/** The setting that shows a provider has been set up. */
const marker = (p: Provider) => p.urlName ?? p.keyName;

/** Picks the provider from AI_PROVIDER, or else the first one that is set up. */
export function resolveProvider(env: Record<string, string | undefined> = process.env) {
  const named = env.AI_PROVIDER?.trim().toLowerCase();
  const provider = named
    ? providers[named]
    : Object.values(providers).find((p) => env[marker(p)]?.trim());

  if (named && !provider) {
    throw new SetupError(`AI_PROVIDER must be one of: ${Object.keys(providers).join(", ")}`);
  }
  const chosen = provider ?? anthropic;
  const baseURL = chosen.urlName ? env[chosen.urlName]?.trim() : undefined;
  if (chosen.urlName && !baseURL) throw new SetupError(`${chosen.urlName} is not set`);
  const apiKey = env[chosen.keyName]?.trim();
  if (!provider || !apiKey) throw new SetupError(`${chosen.keyName} is not set`);
  return { provider, apiKey, baseURL, model: env.AI_MODEL?.trim() || provider.defaultModel };
}
