# Using Grok (xAI) instead

Claude is the default and needs no change. Codex is the ChatGPT-plan option. Grok is a third choice: [xAI's API](https://api.x.ai), which speaks the same kind of request as OpenAI's Responses API. It is **not** the Grok chat app, and it is **not** covered by a Claude or ChatGPT subscription.

```yaml
brain:
  provider: grok
  model: grok-4.7          # blank means this model
  reasoning_effort: ""     # optional: low (the default Sellbird sends) | medium | high | xhigh
```

Put the key in `.env` (never in `sellbird.yaml`):

```bash
XAI_API_KEY=            # https://console.x.ai → API Keys
# XAI_BASE_URL=         # optional; default https://api.x.ai/v1; https only
```

Or pick **grok** in `sellbird setup`, or run `sellbird train <url> --provider grok`. Setup checks that the key is present. It does not ask you to paste the key.

What to know:

- **It's the one you configure.** If Grok fails, the call fails with a log line. Sellbird does not fall back to Claude or Codex.
- **Text only.** Each call sends the prompt and reads the text answer. Tools, web search, X search and code execution are not requested. If the model tries to call a tool, Sellbird throws that answer away.
- **Your prospect text is sent to xAI, and not stored as a conversation.** `store` is off, so xAI is asked not to keep the thread for 30 days. xAI still receives the prompt (the same way Claude and Codex receive prompts on their own services).
- **Reasoning.** `grok-4.7` always thinks a little; xAI's own default is `high`. Sellbird sends `low` unless you set `reasoning_effort`, to keep drafts faster and cheaper. `minimal` (a Codex word) is sent as `low`.
- **Quota.** There is no subscription gauge to read. `usage.max_daily_claude_percent` becomes a call cap: 80 means 160 Grok calls in a day, then Sellbird waits. `sellbird usage` and the dashboard count calls and tokens. They do not show the dollar charge; that is on the xAI console.
- **A missing or rejected key pauses Sellbird.** Nothing is sent or marked handled until `XAI_API_KEY` works. `sellbird status --check` looks at the key only, and does not spend a call.
- **What this costs (estimate, published rates, they change).** On the [xAI pricing page](https://docs.x.ai/developers/pricing) checked December 2026, `grok-4.7` is about **$2 per million input tokens** and **$6 per million output tokens** when the prompt is under 200,000 tokens, and about double that above it. A short email draft is often a few cents. A full day at the default cap is more likely a few dollars than a large bill, because of that cap. Prepaid credit is on the xAI account. This is not a quote.

You still need a mailbox to send from, and an address checker if you want mail to actually go out. Grok only replaces the model that writes and reads.
