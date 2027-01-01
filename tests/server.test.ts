import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { POST } from "@/app/api/chat/route";
import { MAX_HISTORY_MESSAGES, readEvents, trimHistory, type ChatMessage, type StreamEvent } from "@/lib/protocol";
import { resolveProvider } from "@/lib/providers";
import { createRateLimiter } from "@/lib/rate-limit";

const user = (content: string): ChatMessage => ({ role: "user", content });
const bot = (content: string): ChatMessage => ({ role: "assistant", content });

describe("resolveProvider", () => {
  it("defaults to Claude when several keys are set", () => {
    const r = resolveProvider({ OPENAI_API_KEY: "o", ANTHROPIC_API_KEY: "a" });
    expect([r.provider.maker, r.apiKey, r.model]).toEqual(["Anthropic", "a", "claude-opus-5-6"]);
  });
  it("uses the only key there is", () => {
    expect(resolveProvider({ ANTHROPIC_API_KEY: "", GEMINI_API_KEY: "g" }).provider.maker).toBe("Google");
  });
  it("honours AI_PROVIDER and AI_MODEL", () => {
    const r = resolveProvider({ AI_PROVIDER: "OpenAI", AI_MODEL: "m", OPENAI_API_KEY: "o", ANTHROPIC_API_KEY: "a" });
    expect([r.provider.maker, r.model]).toEqual(["OpenAI", "m"]);
  });
  it("names what is missing", () => {
    expect(() => resolveProvider({})).toThrow("ANTHROPIC_API_KEY");
    expect(() => resolveProvider({ AI_PROVIDER: "openai", ANTHROPIC_API_KEY: "a" })).toThrow("OPENAI_API_KEY");
    expect(() => resolveProvider({ AI_PROVIDER: "nope" })).toThrow("AI_PROVIDER");
  });
});

describe("trimHistory", () => {
  it("keeps the newest messages and starts on a user message", () => {
    const long = Array.from({ length: 61 }, (_, i) => (i % 2 ? bot(`${i}`) : user(`${i}`)));
    const trimmed = trimHistory(long);
    expect(trimmed.length).toBeLessThanOrEqual(MAX_HISTORY_MESSAGES);
    expect(trimmed[0].role).toBe("user");
    expect(trimmed.at(-1)).toEqual(user("60"));
  });
  it("drops old messages that don't fit", () => {
    expect(trimHistory([user("x".repeat(199_999)), bot("ok"), user("new")])).toEqual([user("new")]);
  });
});

it("readEvents copes with characters and lines split across chunks", async () => {
  const bytes = new TextEncoder().encode('{"type":"text","text":"Привет 👋"}\n{"type":"done"}\n');
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      for (const b of bytes) c.enqueue(new Uint8Array([b]));
      c.close();
    },
  });
  const events: StreamEvent[] = [];
  for await (const e of readEvents(body)) events.push(e);
  expect(events).toEqual([{ type: "text", text: "Привет 👋" }, { type: "done" }]);
});

it("rate limiter blocks, then resets", () => {
  const check = createRateLimiter(2, 1000);
  expect([check("a", 0), check("a", 1), check("a", 2), check("b", 2), check("a", 1001)]).toEqual([0, 0, 1, 0, 0]);
});

describe("POST /api/chat", () => {
  let server: Server;
  let base: string;
  let reply: { status: number; stop: string };
  let received: any;
  let ip = 0;

  beforeAll(async () => {
    server = createServer(async (req, res) => {
      let raw = "";
      for await (const chunk of req) raw += chunk;
      received = { body: JSON.parse(raw), headers: req.headers };
      if (reply.status !== 200) {
        res.writeHead(reply.status, { "content-type": "application/json", "x-should-retry": "false" });
        return res.end(JSON.stringify({ type: "error", error: { type: "e", message: "secret detail" } }));
      }
      res.writeHead(200, { "content-type": "text/event-stream" });
      const send = (e: { type: string }) => res.write(`event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`);
      send({ type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [], model: "x", stop_reason: null, usage: { input_tokens: 1, output_tokens: 1 } } } as never);
      send({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } } as never);
      for (const text of ["Hel", "lo"]) send({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text } } as never);
      send({ type: "content_block_stop", index: 0 } as never);
      send({ type: "message_delta", delta: { stop_reason: reply.stop }, usage: { output_tokens: 2 } } as never);
      send({ type: "message_stop" });
      res.end();
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  });
  afterAll(() => void server.close());
  beforeEach(() => {
    reply = { status: 200, stop: "end_turn" };
    vi.spyOn(console, "error").mockImplementation(() => {});
    for (const k of ["AI_PROVIDER", "AI_MODEL", "OPENAI_API_KEY", "GEMINI_API_KEY"]) vi.stubEnv(k, "");
    vi.stubEnv("ANTHROPIC_API_KEY", "test-key");
    vi.stubEnv("ANTHROPIC_BASE_URL", base);
  });
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  const post = (body: unknown, headers: Record<string, string> = {}) =>
    POST(new Request("http://pivley.test/api/chat", {
      method: "POST",
      headers: { host: "pivley.test", "x-forwarded-for": `10.0.0.${ip++}`, ...headers },
      body: JSON.stringify(body),
    }));
  const events = async (res: Response) => {
    const out: StreamEvent[] = [];
    for await (const e of readEvents(res.body!)) out.push(e);
    return out;
  };
  const hi = { messages: [user("hi")] };

  it("streams the answer and sends a valid request", async () => {
    const res = await post(hi, { origin: "http://pivley.test" });
    expect(await events(res)).toEqual([{ type: "text", text: "Hel" }, { type: "text", text: "lo" }, { type: "done" }]);
    expect(received.headers.authorization).toBe("Bearer test-key");
    expect(received.headers["anthropic-beta"]).toContain("server-side-fallback-2026-07-01");
    expect(received.body).toMatchObject({ model: "claude-opus-5-6", fallbacks: "default", messages: [user("hi")], stream: true });
    expect(received.body.betas).toBeUndefined();
  });
  it("leaves out fallbacks for models without them", async () => {
    vi.stubEnv("AI_MODEL", "claude-haiku-5-5");
    await events(await post(hi));
    expect(received.body.model).toBe("claude-haiku-5-5");
    expect(received.body.fallbacks).toBeUndefined();
  });
  it("reports a refusal and a cut-off answer", async () => {
    reply.stop = "refusal";
    expect(await events(await post(hi))).toContainEqual({ type: "refused" });
    reply.stop = "max_tokens";
    expect(await events(await post(hi))).toContainEqual({ type: "truncated" });
  });
  it("explains a bad key without leaking details", async () => {
    reply.status = 401;
    const [event] = await events(await post(hi));
    expect(event.type).toBe("error");
    expect(JSON.stringify(event)).not.toContain("secret detail");
  });
  it("rejects bad input, other sites, and a missing key", async () => {
    expect((await post({ messages: [bot("hi")] })).status).toBe(400);
    expect((await post({ messages: [{ role: "system", content: "x" }] })).status).toBe(400);
    expect((await post({ messages: [user("x".repeat(50_001))] })).status).toBe(413);
    expect((await post(hi, { origin: "https://evil.example" })).status).toBe(403);
    vi.stubEnv("ANTHROPIC_API_KEY", "");
    expect((await post(hi)).status).toBe(503);
  });
  it("limits how fast one visitor can send", async () => {
    const statuses = [];
    for (let i = 0; i < 16; i++) statuses.push((await post({}, { "x-forwarded-for": "1.1.1.1" })).status);
    expect(statuses.slice(0, 15).every((s) => s === 400)).toBe(true);
    expect(statuses[15]).toBe(429);
  });
});

describe("OpenAI-compatible providers", () => {
  let server: Server;
  let base: string;
  let received: any;

  beforeAll(async () => {
    server = createServer(async (req, res) => {
      let raw = "";
      for await (const chunk of req) raw += chunk;
      received = { url: req.url, body: JSON.parse(raw), headers: req.headers };
      res.writeHead(200, { "content-type": "text/event-stream" });
      const chunk = (delta: object, finish_reason: string | null = null) =>
        res.write(`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "pivley",
          choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
      chunk({ role: "assistant", content: "" });
      chunk({ content: "Hi " });
      chunk({ content: "there" });
      chunk({}, "length");
      res.end("data: [DONE]\n\n");
    });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
  });
  afterAll(() => void server.close());
  afterEach(() => vi.unstubAllEnvs());

  it("prefers Pivley's own model and needs its key", () => {
    const env = { PIVLEY_MODEL_URL: "https://x.hf.space/v1", PIVLEY_API_KEY: "p", ANTHROPIC_API_KEY: "a" };
    const r = resolveProvider(env);
    expect([r.provider.maker, r.baseURL, r.apiKey, r.model]).toEqual(["Pivley", "https://x.hf.space/v1", "p", "pivley"]);
    expect(() => resolveProvider({ ...env, PIVLEY_API_KEY: "" })).toThrow("PIVLEY_API_KEY");
    expect(() => resolveProvider({ AI_PROVIDER: "pivley", PIVLEY_API_KEY: "p" })).toThrow("PIVLEY_MODEL_URL");
    expect(resolveProvider({ ...env, AI_PROVIDER: "anthropic" }).provider.maker).toBe("Anthropic");
  });

  it("streams a reply from the Pivley model server", async () => {
    for (const k of ["AI_PROVIDER", "AI_MODEL", "ANTHROPIC_API_KEY"]) vi.stubEnv(k, "");
    vi.stubEnv("PIVLEY_MODEL_URL", base);
    vi.stubEnv("PIVLEY_API_KEY", "pk");
    const res = await POST(new Request("http://pivley.test/api/chat", {
      method: "POST",
      headers: { host: "pivley.test", "x-forwarded-for": "10.9.9.9" },
      body: JSON.stringify({ messages: [user("hi")] }),
    }));
    const out: StreamEvent[] = [];
    for await (const e of readEvents(res.body!)) out.push(e);
    expect(out).toEqual([{ type: "text", text: "Hi " }, { type: "text", text: "there" }, { type: "truncated" }, { type: "done" }]);
    expect(received.url).toBe("/v1/chat/completions");
    expect(received.headers.authorization).toBe("Bearer pk");
    expect(received.body).toMatchObject({ model: "pivley", stream: true, messages: [{ role: "system" }, user("hi")] });
  });
});
