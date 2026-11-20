import { randomUUID } from 'node:crypto'
import type { LLM, Message, ContentBlock, TextBlock, Tool, ToolCall, LLMResponse, LLMUsageEvent, LLMRequestEvent, LLMErrorEvent, InvokeOptions } from '@noetaris/harness-types'
import type { ObserverAware, TelemetryContext } from '@noetaris/harness'
import OpenAISDK from 'openai'
import { getContextWindow, acceptsCacheBreakpoints } from '@noetaris/harness-openai-models'
import { eventTokens } from './usage.js'

const PROVIDER_NAME = 'openai'

// OpenAI documents four breakpoint writes per request, one of them implicit; past three explicit
// ones it would silently drop the earliest, usually the system prompt's.
const MAX_CACHE_POINTS = 3

// The TTL of every cache write: the adapter sends no prompt_cache_options, and 30m is its
// default and only ttl.
const CACHE_WRITE_TTL = '30m'

const CACHE_BREAKPOINT = { mode: 'explicit' } as const

/** Options for {@link OpenAI}. */
export interface OpenAIOptions {
  /** OpenAI API key. Defaults to the `OPENAI_API_KEY` environment variable. */
  apiKey?: string
  /**
   * Sampling temperature in [0, 2]. Higher values produce more random output.
   * When absent, the provider default applies.
   */
  temperature?: number
  /**
   * Maximum number of tokens to generate, reasoning tokens included. Sent as
   * `max_completion_tokens`, which every Chat Completions model accepts; gpt-5.6 and the
   * reasoning models reject the older `max_tokens`. When absent, the provider default applies.
   */
  maxTokens?: number
  /**
   * Top-p nucleus sampling probability.
   * When absent, the provider default applies.
   */
  topP?: number
  /**
   * Random seed for deterministic sampling.
   * When absent, the provider default applies (non-deterministic).
   */
  seed?: number
  /**
   * Put the prompt (the `messages` and `tools` passed to `invoke`, not the translated
   * provider payload) on the `"llm.request"` event and the normalised response (`output`)
   * on `"llm.response"`. They may contain sensitive data. An OTel observer also needs
   * `captureInputs` / `captureOutputs` to record them. The `system` option is put there too.
   * Default: `false`.
   */
  captureIO?: boolean
  /**
   * Maximum time OpenAI may keep this instance's cached prompt prefixes: `'in_memory'` (about
   * 5–10 minutes idle, at most 1 hour) or `'24h'`. Sent as `prompt_cache_retention`. When absent,
   * OpenAI's default applies: `24h`, or `in_memory` for organizations with zero data retention.
   * Models from gpt-5.5 on accept only `'24h'`. OpenAI's SDK marks the field deprecated in favour
   * of `prompt_cache_options.ttl` (a minimum lifetime, gpt-5.6 and later); the two are independent.
   */
  promptCacheRetention?: 'in_memory' | '24h'
  /**
   * Routing key for OpenAI's prompt cache, sent as `prompt_cache_key`. Requests with the same
   * prefix and key go to the same cache. Keep each key under about 15 requests per minute.
   * When absent, none is sent.
   */
  promptCacheKey?: string
}

type OpenAIToolCall = {
  id: string
  type: 'function'
  function: {
    name: string
    arguments: string
  }
}

type OpenAITool = {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: Record<string, unknown>
  }
}

const SUPPORTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/webp'] as const

type OpenAICacheBreakpoint = { prompt_cache_breakpoint?: typeof CACHE_BREAKPOINT }

type OpenAITextPart = { type: 'text'; text: string } & OpenAICacheBreakpoint

type OpenAIUserContentPart =
  | OpenAITextPart
  | ({ type: 'image_url'; image_url: { url: string } } & OpenAICacheBreakpoint)

type OpenAIUserMessage = {
  role: 'user'
  content: string | OpenAIUserContentPart[]
}

type OpenAIAssistantMessage = {
  role: 'assistant'
  content: string | null
  tool_calls?: OpenAIToolCall[]
}

type OpenAIToolMessage = {
  role: 'tool'
  tool_call_id: string
  content: string
}

// OpenAI's guidance: with o1 models and newer, developer messages replace system messages.
type OpenAIDeveloperMessage = {
  role: 'developer'
  content: string | OpenAITextPart[]
}

type OpenAIMessage = OpenAIDeveloperMessage | OpenAIUserMessage | OpenAIAssistantMessage | OpenAIToolMessage

function isSupportedImageType(mediaType: string): boolean {
  // as: includes() on a readonly tuple of literals only accepts those literals; mediaType is any string
  return (SUPPORTED_IMAGE_TYPES as readonly string[]).includes(mediaType)
}

// the breakpoint key only on a marked block, and only when the model accepts it
function breakpointFor(block: ContentBlock, breakpoints: boolean): OpenAICacheBreakpoint {
  return breakpoints && block.cachePoint === true ? { prompt_cache_breakpoint: CACHE_BREAKPOINT } : {}
}

function translateTextBlock(block: TextBlock, breakpoints: boolean): OpenAITextPart {
  return { type: 'text', text: block.text, ...breakpointFor(block, breakpoints) }
}

// string in, string out; a block array maps to a new array of OpenAI content parts
function translateUserContent(content: string | ContentBlock[], breakpoints: boolean): string | OpenAIUserContentPart[] {
  if (typeof content === 'string') return content

  return content.map((block): OpenAIUserContentPart => {
    if (block.type === 'text') return translateTextBlock(block, breakpoints)

    if (!isSupportedImageType(block.mediaType)) {
      throw new Error(
        `Unsupported image media type "${block.mediaType}" for OpenAI. Supported: ${SUPPORTED_IMAGE_TYPES.join(', ')}.`
      )
    }
    return {
      type: 'image_url',
      image_url: { url: `data:${block.mediaType};base64,${block.data}` },
      ...breakpointFor(block, breakpoints),
    }
  })
}

function translateSystem(system: string | TextBlock[], breakpoints: boolean): OpenAIDeveloperMessage {
  return {
    role: 'developer',
    content: typeof system === 'string' ? system : system.map((block) => translateTextBlock(block, breakpoints)),
  }
}

function countCachePoints(messages: Message[], system: string | TextBlock[] | undefined): number {
  const blocks: ContentBlock[] = Array.isArray(system) ? [...system] : []
  for (const msg of messages) {
    if (msg.role === 'user' && typeof msg.content !== 'string') blocks.push(...msg.content)
  }
  return blocks.filter((b) => b.cachePoint === true).length
}

function translateMessages(messages: Message[], breakpoints: boolean): OpenAIMessage[] {
  return messages.map((msg): OpenAIMessage => {
    if (msg.role === 'user') {
      return { role: 'user', content: translateUserContent(msg.content, breakpoints) }
    }
    if (msg.role === 'assistant') {
      if (msg.toolCalls && msg.toolCalls.length > 0) {
        const toolCalls: OpenAIToolCall[] = msg.toolCalls.map((tc) => ({
          id: tc.id,
          type: 'function',
          function: { name: tc.name, arguments: JSON.stringify(tc.input) },
        }))
        const result: OpenAIAssistantMessage = {
          role: 'assistant',
          content: msg.content ?? null,
          tool_calls: toolCalls,
        }
        return result
      }
      return { role: 'assistant', content: msg.content ?? '' }
    }
    // role === 'tool'
    return { role: 'tool', tool_call_id: msg.toolCallId, content: msg.content }
  })
}

function translateTools(tools: Tool[]): OpenAITool[] {
  return tools.map((t) => ({
    type: 'function',
    function: {
      name: t.name,
      description: t.description,
      parameters: t.inputSchema,
    },
  }))
}

function mapFinishReason(finishReason: string | null): LLMResponse['stopReason'] {
  if (finishReason === 'tool_calls') return 'tool_use'
  if (finishReason === 'length') return 'max_tokens'
  if (finishReason === 'content_filter') return 'refusal'
  return 'end'
}

function parseToolCallInput(args: string): unknown {
  try {
    return JSON.parse(args) as unknown
  } catch {
    return args
  }
}

function normalizeResponse(response: { choices: Array<{ message: { content: string | null; tool_calls?: OpenAIToolCall[] }; finish_reason: string | null }>; usage: { prompt_tokens: number; completion_tokens: number } }): Omit<LLMResponse, 'usage'> {
  const choice = response.choices[0]
  if (choice === undefined) {
    throw new Error('OpenAI response contained no choices')
  }

  const text = choice.message.content ?? ''
  const toolCalls: ToolCall[] = (choice.message.tool_calls ?? []).map((tc) => ({
    id: tc.id,
    name: tc.function.name,
    input: parseToolCallInput(tc.function.arguments),
  }))

  return {
    text,
    toolCalls,
    stopReason: mapFinishReason(choice.finish_reason),
    ...(choice.finish_reason !== null ? { providerStopReason: choice.finish_reason } : {}),
  }
}

/**
 * {@link LLM} adapter for the OpenAI Chat Completions API.
 *
 * Implements {@link ObserverAware} — emits an `'llm.response'` event with an
 * `LLMUsageEvent` payload after each successful invocation, or an `'llm.error'` event
 * with an `LLMErrorEvent` payload when the call throws after `'llm.request'`.
 *
 * @example
 * ```ts
 * const llm = new OpenAI('gpt-4o-mini')
 * const response = await llm.invoke(messages)
 * ```
 */
export class OpenAI implements LLM, ObserverAware {
  private readonly client: OpenAISDK
  private readonly model: string
  private readonly options: OpenAIOptions | undefined

  /**
   * @param model - OpenAI model ID, e.g. `'gpt-4o-mini'`.
   * @param options - Optional configuration including API key and generation params.
   */
  constructor(model: string, options?: OpenAIOptions) {
    this.model = model
    this.options = options
    this.client = new OpenAISDK({ apiKey: options?.apiKey })
  }

  withTelemetry(tc: TelemetryContext): LLM {
    return { invoke: (messages, options) => this.invoke(messages, { ...options, telemetry: tc }) }
  }

  async invoke(messages: Message[], options?: InvokeOptions & { telemetry?: TelemetryContext }): Promise<LLMResponse> {
    const signal = options?.signal
    // Nothing is awaited before "llm.request", so this one check covers every abort before it.
    signal?.throwIfAborted()

    const system = options?.system
    // Older models reject the breakpoint field, so their cache points are neither sent nor counted.
    const breakpoints = acceptsCacheBreakpoints(this.model)
    if (breakpoints) {
      const cachePoints = countCachePoints(messages, system)
      if (cachePoints > MAX_CACHE_POINTS) {
        throw new Error(
          `Too many cache points for OpenAI: ${cachePoints}. At most ${MAX_CACHE_POINTS} are allowed per request (system and messages together).`
        )
      }
    }
    const translatedMessages = [
      ...(system !== undefined ? [translateSystem(system, breakpoints)] : []),
      ...translateMessages(messages, breakpoints),
    ]
    const tools = options?.tools
    const tc = options?.telemetry
    const callId = randomUUID()

    const translatedTools = tools !== undefined ? translateTools(tools) : undefined
    const captureIO = this.options?.captureIO === true
    const requestEvent: LLMRequestEvent = {
      modelId: this.model,
      providerName: PROVIDER_NAME,
      callId,
      ...(captureIO ? { messages } : {}),
      ...(captureIO && tools !== undefined ? { tools } : {}),
      ...(captureIO && system !== undefined ? { system } : {}),
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.request', requestEvent)

    let result: LLMResponse
    let event: LLMUsageEvent
    try {
      const params = {
        model: this.model,
        messages: translatedMessages as OpenAISDK.Chat.Completions.ChatCompletionMessageParam[],
        ...(translatedTools !== undefined ? { tools: translatedTools as OpenAISDK.Chat.Completions.ChatCompletionTool[] } : {}),
        ...(this.options?.temperature !== undefined ? { temperature: this.options.temperature } : {}),
        ...(this.options?.maxTokens !== undefined ? { max_completion_tokens: this.options.maxTokens } : {}),
        ...(this.options?.topP !== undefined ? { top_p: this.options.topP } : {}),
        ...(this.options?.seed !== undefined ? { seed: this.options.seed } : {}),
        ...(this.options?.promptCacheRetention !== undefined ? { prompt_cache_retention: this.options.promptCacheRetention } : {}),
        ...(this.options?.promptCacheKey !== undefined ? { prompt_cache_key: this.options.promptCacheKey } : {}),
      }
      const request = () => signal !== undefined
        ? this.client.chat.completions.create(params, { signal })
        : this.client.chat.completions.create(params)
      // The provider call runs inside the chat span's scope, so HTTP instrumentation nests under it.
      const response = tc !== undefined ? await tc.within('llm.request', { callId }, request) : await request()

      if (response.choices.length === 0) {
        throw new Error('OpenAI response contained no choices')
      }

      // noUncheckedIndexedAccess: we guard above so this is safe
      const firstChoice = response.choices[0] as NonNullable<typeof response.choices[0]>

      const rawToolCalls = firstChoice.message.tool_calls
      const toolCallsForNormalize: OpenAIToolCall[] | undefined = rawToolCalls?.map((tc) => {
        // as: SDK union type includes ChatCompletionMessageCustomToolCall which omits .function;
        // all practical tool calls from chat.completions have .function populated
        const sdkTc = tc as { id: string; function: { name: string; arguments: string } }
        return {
          id: sdkTc.id,
          type: 'function' as const,
          function: { name: sdkTc.function.name, arguments: sdkTc.function.arguments },
        }
      })

      const normalized = normalizeResponse({
        choices: [{
          message: {
            content: firstChoice.message.content,
            ...(toolCallsForNormalize !== undefined ? { tool_calls: toolCallsForNormalize } : {}),
          },
          finish_reason: firstChoice.finish_reason ?? null,
        }],
        usage: {
          prompt_tokens: response.usage?.prompt_tokens ?? 0,
          completion_tokens: response.usage?.completion_tokens ?? 0,
        },
      })

      const contextWindowSize = getContextWindow(this.model)
      // prompt_tokens is already the total; the cache counts are parts of it.
      const details = response.usage?.prompt_tokens_details
      const cacheWriteTokens = details?.cache_write_tokens
      // A part of completion_tokens, not added to it.
      const reasoningTokens = response.usage?.completion_tokens_details?.reasoning_tokens

      result = {
        ...normalized,
        usage: {
          inputTokens: response.usage?.prompt_tokens ?? 0,
          outputTokens: response.usage?.completion_tokens ?? 0,
          ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
          cacheReadTokens: details?.cached_tokens ?? 0,
          // absent when OpenAI does not report writes: unknown, not 0
          ...(cacheWriteTokens !== undefined
            ? { cacheWriteTokens, cacheWriteTokensByTtl: { [CACHE_WRITE_TTL]: cacheWriteTokens } }
            : {}),
          ...(contextWindowSize !== undefined ? { contextWindowSize } : {}),
        },
      }

      event = {
        tokens:     eventTokens(result.usage),
        modelId:    this.model,
        stopReason: result.stopReason,
        providerName: PROVIDER_NAME,
        callId,
        ...(contextWindowSize !== undefined ? { contextWindowSize } : {}),
        ...(captureIO ? { output: result } : {}),
      }
    } catch (caught) {
      // The SDK reports an abort with its own error; report the signal's reason instead.
      const error = signal?.aborted === true ? signal.reason : caught
      const errorEvent: LLMErrorEvent = { callId, modelId: requestEvent.modelId, providerName: PROVIDER_NAME, error }
      tc?.observer.onEvent?.(tc.stepContext, 'llm.error', errorEvent)
      throw error
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', event)

    return result
  }
}
