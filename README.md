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

`@noetaris/harness-openai-models` supplies the context-window lookup table used to
populate `contextWindowSize` on responses and usage events.

Requires Node.js ≥ 22 and `@noetaris/harness` 0.7.0 or later (the provider request runs inside `TelemetryContext.within`).

## Usage

```ts
import { OpenAI } from '@noetaris/harness-openai'

// The model ID is the required first argument; options are optional.
const llm = new OpenAI('gpt-4o-mini', {
  apiKey: process.env.OPENAI_API_KEY, // defaults to the OPENAI_API_KEY env var
})

// Wire into a harness provider slot
h.provide('model', runtime())

const agent = createAgent(h, { prompts: { system: '...' } })
const run = agent.run(initialState, { model: llm })
```

## API

### `OpenAI`

```ts
new OpenAI(model: string, options?: OpenAIOptions)
```

Implements `LLM` and `ObserverAware`. `OpenAIOptions` accepts `apiKey` and the
generation parameters `temperature`, `maxTokens`, `topP`, and `seed`, and `captureIO` (below).

- **`invoke(messages, options?)`** — translates harness `Message[]` and `Tool[]` to OpenAI format, calls `chat.completions.create()`, and maps the response back to an `LLMResponse` (including `tool_calls` extraction and a required `usage: { inputTokens, outputTokens, contextWindowSize? }` field; `contextWindowSize` is resolved from `@noetaris/harness-openai-models`).
- **`withTelemetry(telemetry)`** — returns a per-call-scoped view of the adapter (an `LLM`). The harness calls it once per step, and once per branch, and installs the result as `ctx.llm`, so telemetry travels with each call — concurrent fork branches that share one instance are attributed to their own branch, with no shared field to race on. Callers outside `agent.run()` can instead pass `telemetry` on `invoke`'s options. Each `invoke` emits an `"llm.request"` event (`{ modelId, providerName: 'openai', callId }`) before the call and an `"llm.response"` event (`{ tokens: { input, output }, modelId, stopReason, providerName, contextWindowSize?, callId }`) from the response `usage` after it. If the call throws after `"llm.request"`, an `"llm.error"` event (`{ modelId, providerName, callId, error }`, with the thrown value) is emitted instead of `"llm.response"`, and the error then propagates unchanged. Each `"llm.request"` is followed by exactly one of the two, with the same `callId`, so an observer can pair them.
- **Request scope** — inside `agent.run()`, the provider request (`chat.completions.create()`) runs inside `tc.within('llm.request', { callId })`, the scope of the `"llm.request"` event. With the OTel observer and its GenAI extension ([`@noetaris/harness-otel-genai`](https://github.com/noetaris-lab/harness-otel-genai)) the `chat` span is the active span there, so auto-instrumented HTTP calls nest under it. A provider error emits `"llm.error"` instead of `"llm.response"` and propagates unchanged.
- **`captureIO`** (default `false`) — with `true`, `"llm.request"` also carries `messages` and `tools` (the harness `messages` and `tools` passed to `invoke`, not the translated provider payload; `tools` only when you passed some) and `"llm.response"` carries `output`, the `LLMResponse` returned to you. They may contain sensitive data. The GenAI extension records them only when its `captureInputs` / `captureOutputs` option is on as well — see [Content capture](https://github.com/noetaris-lab/harness-otel-genai#content-capture).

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

### `MockOpenAI`

A deterministic test double for use in tests and demos without a real API key.

`new MockOpenAI(responses?, { captureIO })` — with `captureIO: true`, `"llm.request"` carries the `messages` and `tools` passed to `invoke` as given (the mock does no translation) and `"llm.response"` carries the returned response as `output`. Like the adapter, it answers inside `tc.within('llm.request', { callId })`. When its queue is empty it emits `"llm.error"` with the empty-queue error, then throws it.

## Related Packages

- [`@noetaris/harness`](https://github.com/noetaris-lab/harness) — core execution engine
- [`@noetaris/harness-types`](https://github.com/noetaris-lab/harness-types) — shared LLM type contract
- [`@noetaris/harness-openai-models`](https://github.com/noetaris-lab/harness-openai-models) — OpenAI context-window lookup table
- [`@noetaris/harness-anthropic`](https://github.com/noetaris-lab/harness-anthropic) — Anthropic Claude adapter
- [`@noetaris/harness-google`](https://github.com/noetaris-lab/harness-google) — Google Gemini adapter
- [`@noetaris/harness-otel`](https://github.com/noetaris-lab/harness-otel) — OpenTelemetry observer bridge
- [`@noetaris/harness-otel-genai`](https://github.com/noetaris-lab/harness-otel-genai) — GenAI semantic-conventions extension (`chat` spans, token metrics)

## License

MIT
