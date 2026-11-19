# Supported models

Which OpenAI models work with `@noetaris/harness-openai`, and what is missing.

- Last checked: 2026-11-19
- Versions: `@noetaris/harness-openai` 0.11.0, `@noetaris/harness-openai-models` 0.2.1
- Model list: `GET /v1/models` on the test account, plus OpenAI's models page

The adapter uses the Chat Completions API. Context windows come from the static table in
`@noetaris/harness-openai-models`.

## How a model is checked

Each model runs through the real adapter (`invoke`) on the live API, with the workspace spike
script (`scripts/model-spike.mjs` at the workspace root: `node scripts/model-spike.mjs openai <model> ...`):

1. **text**: a one-line prompt; also records `usage.contextWindowSize`.
2. **tool call**: a prompt with one tool; the model must return a tool call.
3. **tool result**: the tool result is sent back; the model must answer.
4. **options**: a `cachePoint` with `maxTokens`, and `temperature: 0`.

Dated snapshots (`gpt-5.4-2026-03-05`) behave like their base ID and are not listed one by one.
Non-chat models (audio, realtime, transcribe, TTS, image, embedding, moderation) are out of scope.

Reasoning models spend `maxTokens` on reasoning first: with `maxTokens: 50`, `gpt-5.5` and
`gpt-6.2-sol` return empty text and `stopReason: 'max_tokens'`. That is the API's behaviour, not a gap.

## Legend

| Mark | Meaning |
|------|---------|
| ✅ | Supported: text and the tool loop work; no known gap |
| ⚠️ | Partial: works with a limit (see notes) |
| ❌ | Not supported by the current adapter |

## Models

| Model | Status | Notes |
|-------|--------|-------|
| `gpt-4o`, `gpt-4o-mini` | ✅ | |
| `gpt-4.1`, `gpt-4.1-mini` | ✅ | |
| `o3` | ✅ | Rejects `temperature` other than 1 |
| `gpt-5`, `gpt-5-mini`, `gpt-5-nano` | ✅ | Rejects `temperature` other than 1 |
| `gpt-5.1`, `gpt-5.2` | ✅ | |
| `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano` | ✅ | |
| `gpt-5.5` | ✅ | Rejects `temperature` other than 1 |
| `chat-latest` | ⚠️ | Tools work. A `cachePoint` gives 400 `prompt_cache_breakpoint is not supported` (O4). No context window |
| `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna` | ⚠️ | Text only. Any call with tools gives 400 `Function tools with reasoning_effort are not supported ... in /v1/chat/completions` (O1). Works with `reasoning_effort: 'none'`, which the adapter cannot send (O2). Rejects `temperature` other than 1 |
| `gpt-6-sol`, `gpt-6-luna` | ⚠️ | Same as gpt-5.6 |
| `gpt-6.1-terra` | ⚠️ | Same as gpt-5.6. No context window (O3) |
| `gpt-6-astra`, `gpt-6.1-sol` | ⚠️ | Text only. Tools need the Responses API: these models reject `reasoning_effort: 'none'` (O1) |
| `gpt-6.2-astra`, `gpt-6.2-sol` | ⚠️ | Same as gpt-6-astra. No context window (O3; docs: 1.05M) |
| `gpt-5-search-api` | ⚠️ | Text only by design: the model rejects `tools` and `temperature` |
| `gpt-5-pro`, `gpt-5.2-pro`, `gpt-5.4-pro`, `gpt-5.5-pro` | ❌ | Responses API only: 404 on Chat Completions (O1) |
| `gpt-5.3-codex` | ❌ | Responses API only: 404 on Chat Completions (O1) |

Not on the test account, so not run: `gpt-3.5-turbo`, `gpt-4`, `gpt-4-turbo`, `gpt-4.1-nano`,
`o1`, `o1-mini`, `o1-pro`, `o3-mini`, `o4-mini`, `gpt-5-codex`, `gpt-5.1-codex*`, `gpt-5.2-codex`,
`gpt-6-cyber`, `gpt-5.6-cyber`. The codex and pro models are expected to be Responses-only too.

## Known gaps

| ID | Gap | Models hit | Tracked in |
|----|-----|------------|------------|
| O1 | Chat Completions cannot call tools on gpt-5.6+ / gpt-6.x with reasoning on; pro and codex models are Responses-only | gpt-5.6+, gpt-6.x, `*-pro`, `*-codex` | harness-openai#4 |
| O2 | No `reasoningEffort` option. `'none'` would unblock tools on gpt-5.6-*, gpt-6-sol, gpt-6-luna, gpt-6.1-terra until O1 lands | same | harness-openai#4 |
| O3 | The context-window table lacks `gpt-6.1-terra`, `gpt-6.2-astra`, `gpt-6.2-sol` | those | harness-openai-models#1 |
| O4 | `acceptsCacheBreakpoints('chat-latest')` returns `true`, but the model rejects the field | `chat-latest` | harness-openai-models#2 |
| O5 | Unknown provider stop reasons (refusal, safety, content filter, malformed call) are reported as `'end'` | all | harness-types#13 |
| O6 | No reasoning token count or reasoning text on `LLMResponse` | all | harness-types#14 |

## Sources

- https://developers.openai.com/api/docs/models
- https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra
