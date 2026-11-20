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

// OpenAI's default cache-write TTL: the label of every write when the response gives no split.
const DEFAULT_CACHE_WRITE_TTL = '30m'

const CACHE_BREAKPOINT = { mode: 'explicit' } as const

/** Options for {@link OpenAI}. */
export interface OpenAIOptions {
  /** OpenAI API key. Defaults to the `OPENAI_API_KEY` environment variable. */
  apiKey?: string
  /**
   * How many times the OpenAI SDK retries a failed request (connection errors, 408, 409, 429
   * and 5xx), passed to the SDK client as `maxRetries`. `0` turns retries off, for a caller that
   * owns its own retry policy. When absent, the SDK default applies (2 retries).
   */
  maxRetries?: number
  /**
   * Sampling temperature in [0, 2]. Higher values produce more random output. Sent as given;
   * many reasoning models reject it. When absent, the provider default applies.
   */
  temperature?: number
  /**
   * Maximum number of tokens to generate, reasoning tokens included. Sent as
   * `max_output_tokens`. When absent, the provider default applies.
   */
  maxTokens?: number
  /**
   * Top-p nucleus sampling probability. Sent as `top_p`; many reasoning models reject it.
   * When absent, the provider default applies.
   */
  topP?: number
  /**
   * How much the model reasons before it answers. Sent as `reasoning.effort`. The model decides
   * which values it accepts. When absent, the model's default applies.
   */
  reasoningEffort?: NonNullable<OpenAISDK.ReasoningEffort>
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
   * of `prompt_cache_options.ttl` (a minimum lifetime, gpt-5.6 and later), set here by
   * {@link OpenAIOptions.cacheTtl}. The old field still works; the two are independent and can be
   * sent together.
   */
  promptCacheRetention?: 'in_memory' | '24h'
  /**
   * Minimum lifetime of every cache write in the request: `'30m'` (OpenAI's default) or `'12h'`.
   * Sent as `prompt_cache_options.ttl`. When absent, no `prompt_cache_options` is sent.
   * Only gpt-5.6 and later models take it. For models known to reject cache options (the same ones
   * whose `cachePoint` is not sent, see `acceptsCacheBreakpoints` in
   * `@noetaris/harness-openai-models`), it is not sent. Writes are reported per TTL in
   * `usage.cacheWriteTokensByTtl`.
   */
  cacheTtl?: NonNullable<OpenAISDK.Responses.ResponseCreateParams.PromptCacheOptions['ttl']>
  /**
   * Routing key for OpenAI's prompt cache, sent as `prompt_cache_key`. Requests with the same
   * prefix and key go to the same cache. Keep each key under about 15 requests per minute.
   * When absent, none is sent.
   */
  promptCacheKey?: string
}

const SUPPORTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/webp'] as const

// Reasoning items come back encrypted only when asked for; with store: false they are the only copy.
const INCLUDE = ['reasoning.encrypted_content'] as const

type CacheBreakpoint = { prompt_cache_breakpoint?: typeof CACHE_BREAKPOINT }

type InputText = { type: 'input_text'; text: string } & CacheBreakpoint

type InputImage = { type: 'input_image'; image_url: string; detail: 'auto' } & CacheBreakpoint

type ReasoningSummary = { type: 'summary_text'; text: string }

// A reasoning item as it is kept on a tool call and sent back: no id, which the API does not need.
type ReasoningInput = { type: 'reasoning'; summary: ReasoningSummary[]; encrypted_content: string }

type InputItem =
  | { role: 'developer'; content: string | InputText[] }
  | { role: 'user'; content: string | Array<InputText | InputImage> }
  | { role: 'assistant'; content: string }
  | { type: 'function_call'; call_id: string; name: string; arguments: string }
  | { type: 'function_call_output'; call_id: string; output: string }
  | ReasoningInput

type FunctionTool = {
  type: 'function'
  name: string
  description: string
  parameters: Record<string, unknown>
  strict: false
}

type CacheWriteDetails = OpenAISDK.Responses.ResponseUsage.InputTokensDetails.CacheWriteTokensDetails

// The writes per TTL label, zero entries left out. Without details every write has the default TTL.
// A split that does not add up to the total is dropped (undefined): a wrong split is worse than none.
function splitCacheWrites(total: number, details: CacheWriteDetails | undefined): Record<string, number> | undefined {
  if (details === undefined) return { [DEFAULT_CACHE_WRITE_TTL]: total }
  const split: Record<string, number> = {}
  if (details.ttl_30m_tokens > 0) split['30m'] = details.ttl_30m_tokens
  if (details.ttl_12h_tokens > 0) split['12h'] = details.ttl_12h_tokens
  const sum = Object.values(split).reduce((a, b) => a + b, 0)
  return sum === total ? split : undefined
}

function isSupportedImageType(mediaType: string): boolean {
  // as: includes() on a readonly tuple of literals only accepts those literals; mediaType is any string
  return (SUPPORTED_IMAGE_TYPES as readonly string[]).includes(mediaType)
}

// the breakpoint key only on a marked block, and only when the model accepts it
function breakpointFor(block: ContentBlock, breakpoints: boolean): CacheBreakpoint {
  return breakpoints && block.cachePoint === true ? { prompt_cache_breakpoint: CACHE_BREAKPOINT } : {}
}

function translateTextBlock(block: TextBlock, breakpoints: boolean): InputText {
  return { type: 'input_text', text: block.text, ...breakpointFor(block, breakpoints) }
}

// string in, string out; a block array maps to a new array of input parts
function translateUserContent(content: string | ContentBlock[], breakpoints: boolean): string | Array<InputText | InputImage> {
  if (typeof content === 'string') return content

  return content.map((block): InputText | InputImage => {
    if (block.type === 'text') return translateTextBlock(block, breakpoints)

    if (!isSupportedImageType(block.mediaType)) {
      throw new Error(
        `Unsupported image media type "${block.mediaType}" for OpenAI. Supported: ${SUPPORTED_IMAGE_TYPES.join(', ')}.`
      )
    }
    return {
      type: 'input_image',
      image_url: `data:${block.mediaType};base64,${block.data}`,
      detail: 'auto',
      ...breakpointFor(block, breakpoints),
    }
  })
}

// A developer item, not `instructions`: only an input item can hold a cache breakpoint.
function translateSystem(system: string | TextBlock[], breakpoints: boolean): InputItem {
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

// Fresh copies of the reasoning items stored on a tool call. Stored data may be old or edited, so
// anything that is not a reasoning item with encrypted content is skipped.
function readReasoningItems(call: ToolCall): ReasoningInput[] {
  const state = call.providerState?.openai
  if (!isRecord(state) || !Array.isArray(state['items'])) return []
  const items: ReasoningInput[] = []
  for (const item of state['items']) {
    const copy = isRecord(item) ? copyReasoningItem(item) : undefined
    if (copy !== undefined) items.push(copy)
  }
  return items
}

// Fresh copies of a reasoning item's summary parts; anything else in the list is skipped.
function summaryParts(item: Record<string, unknown>): ReasoningSummary[] {
  const summary = Array.isArray(item['summary']) ? item['summary'] : []
  return summary
    .filter((part): part is ReasoningSummary => isRecord(part) && part['type'] === 'summary_text' && typeof part['text'] === 'string')
    .map((part) => ({ type: 'summary_text', text: part.text }))
}

// A plain-JSON copy of a reasoning item (from the response or from stored state), or undefined
// when it has no encrypted content to send back.
function copyReasoningItem(item: Record<string, unknown>): ReasoningInput | undefined {
  if (item['type'] !== 'reasoning' || typeof item['encrypted_content'] !== 'string') return undefined
  return { type: 'reasoning', summary: summaryParts(item), encrypted_content: item['encrypted_content'] }
}

// An assistant turn with tool calls becomes: the first call's reasoning items, the text, then
// each call, with any later call's items right before it.
function translateAssistant(msg: { content?: string; toolCalls?: ToolCall[] }): InputItem[] {
  const calls = msg.toolCalls ?? []
  if (calls.length === 0) return [{ role: 'assistant', content: msg.content ?? '' }]

  const items: InputItem[] = []
  calls.forEach((call, i) => {
    items.push(...readReasoningItems(call))
    if (i === 0 && msg.content !== undefined && msg.content !== '') {
      items.push({ role: 'assistant', content: msg.content })
    }
    items.push({ type: 'function_call', call_id: call.id, name: call.name, arguments: JSON.stringify(call.input) })
  })
  return items
}

function translateMessages(messages: Message[], breakpoints: boolean): InputItem[] {
  return messages.flatMap((msg): InputItem[] => {
    if (msg.role === 'user') return [{ role: 'user', content: translateUserContent(msg.content, breakpoints) }]
    if (msg.role === 'assistant') return translateAssistant(msg)
    return [{ type: 'function_call_output', call_id: msg.toolCallId, output: msg.content }]
  })
}

// strict: false keeps the schema as given; without it OpenAI picks the mode from the schema.
function translateTools(tools: Tool[]): FunctionTool[] {
  return tools.map((t) => ({
    type: 'function',
    name: t.name,
    description: t.description,
    parameters: t.inputSchema,
    strict: false,
  }))
}

function parseToolCallInput(args: string): unknown {
  try {
    return JSON.parse(args) as unknown
  } catch {
    return args
  }
}

type ResponseShape = {
  status?: string | undefined
  incomplete_details?: { reason?: string | undefined } | null | undefined
  error?: { code?: string | null | undefined; message?: string | undefined } | null | undefined
  output: ReadonlyArray<unknown>
}

// The raw stop value: the incomplete reason when there is one, else the status.
function rawStopReason(response: ResponseShape): string | undefined {
  return response.incomplete_details?.reason ?? response.status
}

function mapStopReason(response: ResponseShape, hasCalls: boolean, refused: boolean): LLMResponse['stopReason'] {
  if (response.status === 'incomplete') {
    const reason = response.incomplete_details?.reason
    if (reason === 'max_output_tokens') return 'max_tokens'
    if (reason === 'content_filter') return 'refusal'
    return 'end'
  }
  if (refused) return 'refusal'
  return hasCalls ? 'tool_use' : 'end'
}

function normalizeResponse(response: ResponseShape): Omit<LLMResponse, 'usage'> {
  if (response.status === 'failed') {
    const code = response.error?.code ?? 'unknown_error'
    throw new Error(`OpenAI response failed: ${code}: ${response.error?.message ?? 'no message'}`)
  }

  let text = ''
  let refused = false
  const summaries: string[] = []
  const toolCalls: ToolCall[] = []
  // reasoning items seen since the last function_call; they go on the next one
  let pending: ReasoningInput[] = []

  for (const item of response.output) {
    if (!isRecord(item)) continue
    if (item['type'] === 'reasoning') {
      const copy = copyReasoningItem(item)
      if (copy !== undefined) pending.push(copy)
      summaries.push(...summaryParts(item).map((part) => part.text))
    } else if (item['type'] === 'message' && Array.isArray(item['content'])) {
      for (const part of item['content']) {
        if (!isRecord(part)) continue
        if (part['type'] === 'output_text' && typeof part['text'] === 'string') text += part['text']
        if (part['type'] === 'refusal' && typeof part['refusal'] === 'string') {
          text += part['refusal']
          refused = true
        }
      }
    } else if (item['type'] === 'function_call') {
      toolCalls.push({
        id: String(item['call_id']),
        name: String(item['name']),
        input: parseToolCallInput(String(item['arguments'])),
        ...(pending.length > 0 ? { providerState: { openai: { items: pending } } } : {}),
      })
      pending = []
    }
  }

  const stopReason = mapStopReason(response, toolCalls.length > 0, refused)
  const providerStopReason = rawStopReason(response)
  return {
    text,
    ...(summaries.length > 0 ? { reasoning: summaries.join('\n\n') } : {}),
    // a cut-off reply may hold a partial call; only a complete reply returns calls
    toolCalls: stopReason === 'tool_use' ? toolCalls : [],
    stopReason,
    ...(providerStopReason !== undefined ? { providerStopReason } : {}),
  }
}

/**
 * {@link LLM} adapter for the OpenAI Responses API.
 *
 * Sends `store: false`, so OpenAI keeps no copy of the response. Reasoning items come back
 * encrypted and go on the next tool call as `providerState.openai`; the adapter sends them
 * back with that call.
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
    this.client = new OpenAISDK({
      apiKey: options?.apiKey,
      ...(options?.maxRetries !== undefined ? { maxRetries: options.maxRetries } : {}),
    })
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
    const input: InputItem[] = [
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
        // as: our item types are a subset of the SDK's; reasoning items leave out the id it marks as required
        input: input as unknown as OpenAISDK.Responses.ResponseInputItem[],
        store: false,
        include: [...INCLUDE],
        ...(translatedTools !== undefined ? { tools: translatedTools } : {}),
        ...(this.options?.temperature !== undefined ? { temperature: this.options.temperature } : {}),
        ...(this.options?.maxTokens !== undefined ? { max_output_tokens: this.options.maxTokens } : {}),
        ...(this.options?.topP !== undefined ? { top_p: this.options.topP } : {}),
        ...(this.options?.reasoningEffort !== undefined ? { reasoning: { effort: this.options.reasoningEffort } } : {}),
        ...(this.options?.promptCacheRetention !== undefined ? { prompt_cache_retention: this.options.promptCacheRetention } : {}),
        ...(this.options?.promptCacheKey !== undefined ? { prompt_cache_key: this.options.promptCacheKey } : {}),
        ...(breakpoints && this.options?.cacheTtl !== undefined ? { prompt_cache_options: { ttl: this.options.cacheTtl } } : {}),
      }
      const request = () => signal !== undefined
        ? this.client.responses.create(params, { signal })
        : this.client.responses.create(params)
      // The provider call runs inside the chat span's scope, so HTTP instrumentation nests under it.
      const response = tc !== undefined ? await tc.within('llm.request', { callId }, request) : await request()

      const normalized = normalizeResponse(response)

      const contextWindowSize = getContextWindow(this.model)
      const usage = response.usage
      // input_tokens is already the total; the cache counts are parts of it.
      const details = usage?.input_tokens_details
      // Models before gpt-5.6 always send 0 writes, even when they write the cache: unknown, not 0.
      const cacheWriteTokens = breakpoints ? details?.cache_write_tokens : undefined
      const cacheWriteTokensByTtl = cacheWriteTokens !== undefined
        ? splitCacheWrites(cacheWriteTokens, details?.cache_write_tokens_details)
        : undefined
      // A part of output_tokens, not added to it.
      const reasoningTokens = usage?.output_tokens_details?.reasoning_tokens

      result = {
        ...normalized,
        usage: {
          inputTokens: usage?.input_tokens ?? 0,
          outputTokens: usage?.output_tokens ?? 0,
          ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
          cacheReadTokens: details?.cached_tokens ?? 0,
          // absent when OpenAI does not report writes: unknown, not 0
          ...(cacheWriteTokens !== undefined ? { cacheWriteTokens } : {}),
          ...(cacheWriteTokensByTtl !== undefined ? { cacheWriteTokensByTtl } : {}),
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
