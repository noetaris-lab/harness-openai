# @noetaris/harness-openai

OpenAI adapter for [@noetaris/harness](../core).

## Overview

`@noetaris/harness-openai` provides an `OpenAI` class that implements the `LLM` and `ObserverAware` interfaces from `@noetaris/harness`. It handles translation between the harness message format and the OpenAI `chat.completions.create` format, and emits telemetry events (token usage, model ID) through an attached `Observer`.

## Installation

```sh
pnpm add @noetaris/harness-openai
```

Peer dependencies:

```sh
pnpm add @noetaris/harness @noetaris/harness-types @noetaris/harness-openai-models
```

`@noetaris/harness-openai-models` supplies the OpenAI model facts the adapter looks up by model ID:
the context window that populates `contextWindowSize` on responses and usage events, and whether
the model accepts cache breakpoints.

Requires Node.js ≥ 22, `@noetaris/harness` 0.7.0 or later (the provider request runs inside `TelemetryContext.within`), `@noetaris/harness-types` 0.9.0 or later, and `@noetaris/harness-openai-models` 0.2.0 or later. The adapter uses the `openai` SDK 7.32 or later.

## Usage

```ts
import { createHarness, createAgent, field, runtime } from '@noetaris/harness'
import type { LLM, Message } from '@noetaris/harness-types'
import { OpenAI } from '@noetaris/harness-openai'

// The model ID is the required first argument; options are optional.
const llm = new OpenAI('gpt-4o-mini') // apiKey defaults to the OPENAI_API_KEY env var

const h = createHarness<{ llm: LLM }>()({
  messages: field<Message[]>({ default: () => [], reduce: (a, b) => [...a, ...b] }),
})
  .provide('llm', runtime()) // supplied at agent.run()
  .loop((loop) => {
    loop.start().step('reply', {
      run: async (state, ctx) => {
        const res = await ctx.llm.invoke(state.messages, {
          system: 'You are a helpful assistant.',
          signal: ctx.signal, // let run.stop() cut the call
        })
        return { messages: [{ role: 'assistant', content: res.text }] }
      },
      route: () => 'done',
    }).on('done').end()
  })

const agent = createAgent('my-agent', h, {})
const outcome = await agent.run({ messages: [{ role: 'user', content: 'Hello' }] }, { llm })
```

## API

### `OpenAI`

```ts
new OpenAI(model: string, options?: OpenAIOptions)
```

Implements `LLM` and `ObserverAware`. `OpenAIOptions` accepts `apiKey` and the
generation parameters `temperature`, `maxTokens`, `topP`, and `seed`, `captureIO` (below), and
`promptCacheRetention` and `promptCacheKey` (see [Prompt caching](#prompt-caching)).
`maxTokens` is sent as `max_completion_tokens` (reasoning tokens included), which every Chat
Completions model accepts; gpt-5.6 and the reasoning models reject the older `max_tokens`.

- **`invoke(messages, options?)`** — `options` is `{ tools?, signal?, system? }` ([`InvokeOptions`](https://github.com/noetaris-lab/harness-types#types)). Translates harness `Message[]` and `Tool[]` to OpenAI format, calls `chat.completions.create()`, and maps the response back to an `LLMResponse` (including `tool_calls` extraction and a required `usage: { inputTokens, outputTokens, reasoningTokens?, cacheReadTokens, cacheWriteTokens?, cacheWriteTokensByTtl?, contextWindowSize? }` field; `contextWindowSize` is resolved from `@noetaris/harness-openai-models`; see [Prompt caching](#prompt-caching)). `reasoningTokens` is OpenAI's `completion_tokens_details.reasoning_tokens`, a part of `outputTokens`, present when OpenAI reports it. `reasoning` is never set: Chat Completions does not return the reasoning text.
- **`withTelemetry(telemetry)`** — returns a per-call-scoped view of the adapter (an `LLM`). The harness calls it once per step, and once per branch, and installs the result as `ctx.llm`, so telemetry travels with each call — concurrent fork branches that share one instance are attributed to their own branch, with no shared field to race on. Callers outside `agent.run()` can instead pass `telemetry` on `invoke`'s options. Each `invoke` emits an `"llm.request"` event (`{ modelId, providerName: 'openai', callId }`) before the call and an `"llm.response"` event (`{ tokens: { input, output, reasoning?, cacheRead, cacheWrite? }, modelId, stopReason, providerName, contextWindowSize?, callId }`) from the response `usage` after it. If the call throws after `"llm.request"`, an `"llm.error"` event (`{ modelId, providerName, callId, error }`, with the thrown value) is emitted instead of `"llm.response"`, and the error then propagates unchanged. Each `"llm.request"` is followed by exactly one of the two, with the same `callId`, so an observer can pair them.
- **Request scope** — inside `agent.run()`, the provider request (`chat.completions.create()`) runs inside `tc.within('llm.request', { callId })`, the scope of the `"llm.request"` event. With the OTel observer and its GenAI extension ([`@noetaris/harness-otel-genai`](https://github.com/noetaris-lab/harness-otel-genai)) the `chat` span is the active span there, so auto-instrumented HTTP calls nest under it. A provider error emits `"llm.error"` instead of `"llm.response"` and propagates unchanged.
- **`captureIO`** (default `false`) — with `true`, `"llm.request"` also carries `messages`, `tools` and `system` (the harness values passed to `invoke`, not the translated provider payload; `tools` and `system` only when you passed them) and `"llm.response"` carries `output`, the `LLMResponse` returned to you. They may contain sensitive data. The GenAI extension records them only when its `captureInputs` / `captureOutputs` option is on as well — see [Content capture](https://github.com/noetaris-lab/harness-otel-genai#content-capture).

### Image input

Image input needs `@noetaris/harness-types` 0.5.0 or later.

A `user` message can carry images next to text. Pass blocks instead of a string:

```ts
import { readFileSync } from 'node:fs'
import { OpenAI } from '@noetaris/harness-openai'

const llm = new OpenAI('gpt-4o-mini')

const response = await llm.invoke([
  {
    role: 'user',
    content: [
      { type: 'text', text: 'What is in this picture?' },
      { type: 'image', data: readFileSync('photo.png').toString('base64'), mediaType: 'image/png' },
    ],
  },
])
```

- **Accepted types:** `image/jpeg`, `image/png`, `image/gif`, `image/webp`. The match is exact and case-sensitive. OpenAI's vision guide lists PNG, JPEG, WEBP and non-animated GIF.
- **Anything else throws** before any request is sent, and no `llm.request` event is emitted:
  `Error: Unsupported image media type "image/bmp" for OpenAI. Supported: image/jpeg, image/png, image/gif, image/webp.`
- **`data`** is raw base64. The adapter builds the `data:<mediaType>;base64,<data>` URL itself and sends it as an `image_url` part, with no `detail` field. If `data` already starts with `data:`, the prefix is not removed and ends up doubled.
- **API shape:** the adapter calls Chat Completions (`image_url` parts). OpenAI's vision guide shows the Responses API (`input_image`), so do not copy its snippet.
- **String content** is sent as before. An array becomes one part per block, in the same order.
- The adapter does not check that the model can read images. The provider decides.
- Images kept in session state are stored again on every run. See [Large media in session state](https://github.com/noetaris-lab/harness/blob/main/LIMITATIONS.md).

### System prompt

Pass `system` to `invoke`. The adapter sends it as the first message, with role `developer`:

```ts
await llm.invoke(messages, { system: 'You are a careful code reviewer.' })
// → [{ role: 'developer', content: 'You are a careful code reviewer.' }, ...messages]

await llm.invoke(messages, {
  system: [{ type: 'text', text: styleGuide }, { type: 'text', text: 'Review the diff below.' }],
})
// → [{ role: 'developer', content: [{ type: 'text', text: … }, { type: 'text', text: … }] }, ...messages]
```

- The role is always `developer`. OpenAI's API reference says that with o1 models and newer, `developer` messages replace `system` messages.
- A string is sent as a string; text blocks are sent as text parts, in order. A block's `cachePoint` becomes a cache breakpoint on its part (see below).
- No `system` option: no developer message is added. An empty string or empty array is sent as given.
- The meaning of the option is in the [`types` README](https://github.com/noetaris-lab/harness-types#system-prompt).

### Prompt caching

OpenAI caches the start of long prompts by itself. On gpt-5.6 and later, the end of each message, the developer (system) message included, is cached with nothing marked.

**Cache points.** `cachePoint: true` on a text block (system or user) or an image block is sent as `prompt_cache_breakpoint: { mode: 'explicit' }` on that part. It ends a reusable prefix inside a message, for example a system prompt split into a stable block (marked) and a per-session block:

```ts
await llm.invoke(messages, {
  system: [{ type: 'text', text: styleGuide, cachePoint: true }, { type: 'text', text: sessionNotes }],
})
// → developer content: [{ type: 'text', text: …, prompt_cache_breakpoint: { mode: 'explicit' } }, { type: 'text', text: … }]
```

- Observed on gpt-5.6 (October 2026): only the first cache point of a request takes effect, and a cache point earlier in the developer message stops the end of that message from being cached. OpenAI documents up to three. Put the most valuable cache point first.
- At most 3 cache points per request (system and messages together) on models that get the field; more throws before the call, with no events. Until 0.11.0 cache points were ignored, so an agent with 4 (allowed on Anthropic) now throws on gpt-5.6 and later.
- Models before gpt-5.6 reject the field. The adapter leaves it out, and does not count cache points, for models known by name to be older: gpt-3.5, gpt-4.x, chatgpt-, o1/o3/o4, gpt-5 through gpt-5.5, and `ft:` fine-tunes of them (`acceptsCacheBreakpoints` in `@noetaris/harness-openai-models`). There `cachePoint` has no effect.
- Other names (Azure deployments, new models) get the field. If such a model is older than gpt-5.6, OpenAI returns a 400 `prompt_cache_breakpoint is not supported on this model`; remove `cachePoint` for it.

**Usage.**

- `usage.cacheReadTokens` is always present: the `cached_tokens` OpenAI reports, or `0` when it reports none.
- `usage.cacheWriteTokens` is present only when OpenAI reports `cache_write_tokens`. When it is absent, the number of tokens written is unknown, not `0`.
- `usage.inputTokens` is OpenAI's `prompt_tokens`, which already includes the cached tokens. Both cache counts are parts of it.
- `usage.cacheWriteTokensByTtl` is `{ '30m': cacheWriteTokens }` when OpenAI reports writes (gpt-5.6 and later; 30 minutes is the only cache TTL there), and absent otherwise.
- The `"llm.response"` event carries the same numbers as `tokens.cacheRead` / `tokens.cacheWrite` / `tokens.cacheWriteByTtl`.

**Retention.** `promptCacheRetention` sets how long OpenAI may keep the cached prefixes, sent as `prompt_cache_retention`: `'in_memory'` (about 5–10 minutes idle, at most 1 hour) or `'24h'` (up to 24 hours). It is a maximum. When absent, OpenAI's default applies: `24h`, or `in_memory` for organizations with zero data retention. gpt-5.5 and later accept only `'24h'`; the adapter does not check the model. OpenAI's SDK marks `prompt_cache_retention` deprecated in favour of `prompt_cache_options.ttl`, a minimum lifetime for gpt-5.6 and later that this adapter does not send; the two are independent, and retention remains the only choice for older models.

**Cache key.** `promptCacheKey` is sent as `prompt_cache_key`. Requests with the same prefix and key go to the same cache, which raises the hit rate. Keep each key under about 15 requests per minute; above that, requests spread over more machines and hit less often. On gpt-5.6, requests with different keys do not share cache entries (observed October 2026), so a per-tenant key also keeps tenants' cached prefixes apart. The key is a constructor option, so use one instance per tenant:

```ts
const llmFor = (tenantId: string) =>
  new OpenAI('gpt-5.5', { promptCacheRetention: '24h', promptCacheKey: tenantId })
```

The price formula is in the [`types` README](https://github.com/noetaris-lab/harness-types#prompt-caching).

### Cancelling a call

Pass an `AbortSignal` as `signal`. The adapter hands it to the OpenAI SDK, which closes the HTTP request when it aborts:

```ts
await llm.invoke(messages, { signal: AbortSignal.timeout(30_000) })

// inside a step: let run.stop() cut the call
await ctx.llm.invoke(state.messages, { signal: ctx.signal })
```

- `invoke` rejects with `signal.reason` (an `AbortError` or `TimeoutError` `DOMException` for the default reasons), not with the SDK's `APIUserAbortError`.
- Already aborted when `invoke` is called: it rejects at once, with no event and no request.
- Aborted after `"llm.request"`: `"llm.error"` is emitted with `error: signal.reason`, then `invoke` rejects with it.
- Aborting frees the caller and closes the connection. It does not guarantee that OpenAI stops billing for the request.

The full rules are in the [`types` README](https://github.com/noetaris-lab/harness-types#cancelling-a-call).

### `MockOpenAI`

A deterministic test double for use in tests and demos without a real API key.

`new MockOpenAI(responses?, { captureIO, latencyMs })`:

- **`captureIO: true`** — `"llm.request"` carries the `messages`, `tools` and `system` passed to `invoke` as given (the mock does no translation) and `"llm.response"` carries the returned response as `output`.
- **`latencyMs`** — waits that long before answering. The wait listens to the call's `signal`, so a test can cut a slow call with `AbortSignal.timeout()` or `ctx.signal`.
- **Abort** behaves as in the adapter: already aborted → rejects with `signal.reason` and emits nothing; aborted while waiting → `"llm.error"` with `signal.reason`, then rejects with it.
- **`"llm.response"` `tokens`** are the `usage` of the returned response (`reasoning` / `cacheRead` / `cacheWrite` / `cacheWriteByTtl` only when that usage has them).
- **`lastMessages` and `lastOptions`** hold the messages and the options (`tools`, `signal`, `system`; not `telemetry`) of the last call. Both are set when the call starts, so they are there even when it fails:

```ts
const llm = new MockOpenAI(response, { latencyMs: 5_000 })
// ... run a step that calls ctx.llm.invoke(messages, { signal: ctx.signal })
expect(llm.lastOptions.signal).toBeDefined()
```

Like the adapter, it answers inside `tc.within('llm.request', { callId })`. When its queue is empty it emits `"llm.error"` with the empty-queue error, then throws it.

## Related Packages

- [`@noetaris/harness`](https://github.com/noetaris-lab/harness) — core execution engine
- [`@noetaris/harness-types`](https://github.com/noetaris-lab/harness-types) — shared LLM type contract
- [`@noetaris/harness-openai-models`](https://github.com/noetaris-lab/harness-openai-models) — OpenAI model facts: context windows and cache-breakpoint support
- [`@noetaris/harness-anthropic`](https://github.com/noetaris-lab/harness-anthropic) — Anthropic Claude adapter
- [`@noetaris/harness-google`](https://github.com/noetaris-lab/harness-google) — Google Gemini adapter
- [`@noetaris/harness-otel`](https://github.com/noetaris-lab/harness-otel) — OpenTelemetry observer bridge
- [`@noetaris/harness-otel-genai`](https://github.com/noetaris-lab/harness-otel-genai) — GenAI semantic-conventions extension (`chat` spans, token metrics)

## License

MIT
