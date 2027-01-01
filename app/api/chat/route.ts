import { systemPrompt } from "@/lib/prompt";
import { MAX_MESSAGE_CHARS, trimHistory, type ChatMessage, type StreamEvent } from "@/lib/protocol";
import { resolveProvider, SetupError } from "@/lib/providers";
import { createRateLimiter } from "@/lib/rate-limit";

export const maxDuration = 300;

const checkRate = createRateLimiter(15, 60_000);

function fail(status: number, message: string, headers?: HeadersInit) {
  return Response.json({ error: message }, { status, headers });
}

function parseMessages(body: unknown): ChatMessage[] | null {
  const messages = (body as { messages?: unknown } | null)?.messages;
  if (!Array.isArray(messages) || messages.length === 0) return null;
  const clean: ChatMessage[] = [];
  for (const m of messages) {
    if (m?.role !== "user" && m?.role !== "assistant") return null;
    if (typeof m.content !== "string" || !m.content.trim()) return null;
    clean.push({ role: m.role, content: m.content });
  }
  return clean.at(-1)?.role === "user" ? clean : null;
}

/** Turns a provider error into something a visitor can act on. */
function describe(error: unknown): string {
  const status = (error as { status?: number } | null)?.status;
  if (status === 401 || status === 403) {
    return "Pivley's AI key was rejected. The site owner needs to check it.";
  }
  if (status === 429) return "Pivley is very busy right now. Wait a moment, then try again.";
  if (status === 502 || status === 503) {
    return "Pivley's AI is starting up or busy. Wait a minute, then try again.";
  }
  if (status === 400 || status === 404) {
    return "The AI service didn't accept this request. Try a new chat. If that fails too, the site owner needs to check the AI settings.";
  }
  return "The connection to the AI service broke. Try again.";
}

export async function POST(request: Request) {
  // Browsers always send Origin on a POST. Turn away pages on other sites.
  const origin = request.headers.get("origin");
  if (origin && URL.parse(origin)?.host !== request.headers.get("host")) {
    return fail(403, "Requests from other sites aren't allowed.");
  }

  const ip = request.headers.get("x-forwarded-for")?.split(",")[0].trim() || "unknown";
  const wait = checkRate(ip);
  if (wait) {
    return fail(429, `You're sending messages quickly. Try again in ${wait} seconds.`, {
      "Retry-After": String(wait),
    });
  }

  const messages = parseMessages(await request.json().catch(() => null));
  if (!messages) return fail(400, "That message couldn't be read.");
  if (messages.at(-1)!.content.length > MAX_MESSAGE_CHARS) {
    return fail(413, `That message is too long. Keep it under ${MAX_MESSAGE_CHARS.toLocaleString("en")} characters.`);
  }

  let resolved;
  try {
    resolved = resolveProvider();
  } catch (error) {
    if (!(error instanceof SetupError)) throw error;
    console.error("Pivley setup:", error.message);
    return fail(503, "Pivley isn't connected to an AI service yet. The site owner needs to add an API key.");
  }

  const { provider, apiKey, baseURL, model } = resolved;
  const abort = new AbortController();
  request.signal.addEventListener("abort", () => abort.abort());
  const encoder = new TextEncoder();

  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: StreamEvent) =>
        controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
      try {
        const events = provider.stream({
          apiKey,
          baseURL,
          model,
          system: systemPrompt(provider.maker),
          messages: trimHistory(messages),
          signal: abort.signal,
        });
        for await (const event of events) send(event);
        send({ type: "done" });
      } catch (error) {
        if (abort.signal.aborted) return;
        console.error("Pivley chat error:", error);
        send({ type: "error", message: describe(error) });
      }
      controller.close();
    },
    // The visitor pressed Stop or left: stop paying for the rest of the reply.
    cancel() {
      abort.abort();
    },
  });

  return new Response(body, {
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-store, no-transform",
    },
  });
}
