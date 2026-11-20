# Supported models

Which OpenAI models work with `@noetaris/harness-openai`, and what is missing.

- Last checked: 2026-11-20
- Versions: `@noetaris/harness-openai` 0.13.0, `@noetaris/harness-openai-models` 0.2.1
- Model list: `GET /v1/models` on the test account, plus OpenAI's models page

The adapter uses the Responses API. Context windows come from the static table in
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

Reasoning models spend `maxTokens` on reasoning first: with `maxTokens: 16`, `gpt-6.2-sol`
returns empty text and `stopReason: 'max_tokens'`. That is the API's behaviour, not a gap.

Many models reject `temperature` with a 400 (`Unsupported parameter`); the notes say which.
Leave it unset for them.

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
| `o3` | ✅ | Rejects `temperature` |
| `gpt-5`, `gpt-5-mini`, `gpt-5-nano` | ✅ | Rejects `temperature` |
| `gpt-5.1`, `gpt-5.2` | ✅ | |
| `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano` | ✅ | |
| `gpt-5.5` | ✅ | Rejects `temperature` |
| `chat-latest` | ✅ | Rejects `temperature`. A `cachePoint` is not sent, since the model rejects it. No context window |
| `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-5.6-luna` | ✅ | Rejects `temperature`. `cacheTtl: '12h'` checked on gpt-5.6-terra (2026-11-20): the write is reported under `'12h'`, and the repeat call reads it from cache |
| `gpt-6-sol`, `gpt-6-luna` | ✅ | Rejects `temperature` |
| `gpt-6.1-terra` | ✅ | Rejects `temperature` |
| `gpt-6-astra`, `gpt-6.1-sol` | ✅ | Rejects `temperature` and `reasoningEffort: 'none'` |
| `gpt-6.2-astra`, `gpt-6.2-sol` | ✅ | Same as gpt-6-astra. Tool loop with `reasoningEffort: 'high'` checked: reasoning items go back with the calls |
| `gpt-5-pro`, `gpt-5.2-pro`, `gpt-5.4-pro`, `gpt-5.5-pro` | ✅ | Rejects `temperature` |
| `gpt-5.3-codex` | ✅ | |
| `gpt-5-search-api` | ❌ | Not on the Responses API: 400 `not supported with the Responses API`. Not planned; on Responses, OpenAI offers web search as a tool |

Not on the test account, so not run: `gpt-3.5-turbo`, `gpt-4`, `gpt-4-turbo`, `gpt-4.1-nano`,
`o1`, `o1-mini`, `o1-pro`, `o3-mini`, `o4-mini`, `gpt-5-codex`, `gpt-5.1-codex*`, `gpt-5.2-codex`,
`gpt-6-cyber`, `gpt-5.6-cyber`.

## Known gaps

None.

## Sources

- https://developers.openai.com/api/docs/models
- https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra
