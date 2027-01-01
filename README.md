# Pivley

The AI chat website for [pivley.com](https://pivley.com), and Pivley's own language model, built from scratch in PyTorch in [`model/`](model/README.md). Answers stream in as they're written, with formatted code, tables and math. People can keep several chats, stop or redo an answer, and use it on a phone or in dark mode.

## Put it online with Vercel

1. In Vercel, choose **Add New > Project** and import `1107conq/pivley-ai`. Vercel detects Next.js, so leave the build settings as they are.
2. Under **Environment Variables**, add `ANTHROPIC_API_KEY`. Get a key from the [Claude Console](https://platform.claude.com/). Never put a key in this repository or in a chat.
3. Deploy, then add `pivley.com` under **Settings > Domains** and follow the DNS steps Vercel shows you.

If you add or change a variable later, redeploy for it to take effect.

### Before you share the link

Anyone who opens the site can use it, and every answer is charged to your API key.

- Set a monthly spend limit in your AI provider's console. This is the only hard cap on cost.
- The app allows each visitor 15 messages a minute, but it counts per server instance, so a determined person can get past it. For a stricter limit, add a [rate limiting rule](https://vercel.com/docs/vercel-firewall/vercel-waf/rate-limiting) for `/api/chat` in Vercel's firewall. The free plan includes one.

## Choose the AI

The site can answer with Pivley's own model or with a hosted AI. To train and host Pivley's model, follow [`model/README.md`](model/README.md). It is much weaker than the hosted options, so read what to expect there first.

| Setting | What it does |
| --- | --- |
| `PIVLEY_MODEL_URL` | Uses Pivley's own model, served from this address. Takes priority over the keys below |
| `PIVLEY_API_KEY` | The password of Pivley's model server |
| `ANTHROPIC_API_KEY` | Uses Claude (`claude-opus-5-6` by default) |
| `OPENAI_API_KEY` | Uses OpenAI (`gpt-6.2-sol` by default) |
| `GEMINI_API_KEY` | Uses Google Gemini (`gemini-3.8-flash` by default) |
| `AI_PROVIDER` | `pivley`, `anthropic`, `openai` or `gemini`. Only needed to pick one when several are set up |
| `AI_MODEL` | Uses another model from the same provider. `claude-haiku-5-5` costs far less than the default |

On Claude Opus and Sonnet 5.5 and later, if the model's safety checks decline a message, the request is automatically retried on another Claude model (`fallbacks` in `lib/providers/anthropic.ts`). Claude Opus 5.6 requires Anthropic to keep request data for 30 days.

To change Pivley's personality or rules, edit `lib/prompt.ts`.

## Where chats are kept

Chats are saved in each visitor's own browser. There are no accounts and no database, so chats don't follow someone to another device. Messages are sent to the AI provider to get an answer.

## Run it on your computer

You need Node.js 22 or later.

```bash
npm install
cp .env.example .env.local   # then add your key
npm run dev                  # http://localhost:3000
```

`npm test` runs the server tests and `npm run typecheck` checks types. Neither needs an API key. The model's tests are in `model/tests`.
