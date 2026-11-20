import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { getEventListeners } from 'node:events'
import type { LLMResponse, Message, TextBlock } from '@noetaris/harness-types'
import type { Observer, TelemetryContext } from '@noetaris/harness'

const mockCreate = vi.fn()

vi.mock('openai', () => {
  function MockOpenAISDK() {
    return { responses: { create: mockCreate } }
  }
  return { default: MockOpenAISDK }
})

import { OpenAI } from './openai.js'
import type { OpenAIOptions } from './openai.js'
import { MockOpenAI, MockOpenAIEmptyQueueError } from './mock-openai.js'

// Stands in for the SDK's APIUserAbortError, which is not the signal's reason.
class FakeSdkAbortError extends Error {
  constructor() {
    super('Request was aborted.')
    this.name = 'FakeSdkAbortError'
  }
}

// 'test-model' has no context-window entry, so usage carries no contextWindowSize.
const MODEL = 'test-model'

const stopResponse = (usage?: Record<string, unknown>) => ({
  status: 'completed',
  incomplete_details: null,
  error: null,
  output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'ok', annotations: [] }] }],
  ...(usage !== undefined ? { usage } : {}),
})

const stepCtx = { agentId: 'a1', sessionId: 's1', runId: 'r1', stepName: 'callModel' }
const passthrough: TelemetryContext['within'] = (_type, _payload, fn) => fn()

function telemetryFor(observer: Observer, within: TelemetryContext['within'] = passthrough): TelemetryContext {
  return { observer, stepContext: stepCtx, within }
}

// An observer that keeps each event's name and payload.
function recordingObserver() {
  const events: Array<{ type: string; payload: Record<string, unknown> }> = []
  const observer: Observer = {
    onEvent: (_ctx, type, payload) => { events.push({ type, payload: payload as Record<string, unknown> }) },
  }
  return {
    observer,
    events,
    types: () => events.map(e => e.type),
    request: () => events.find(e => e.type === 'llm.request')!.payload,
    response: () => events.find(e => e.type === 'llm.response')!.payload,
    error: () => events.find(e => e.type === 'llm.error')!.payload,
  }
}

// A create() that behaves like the SDK on abort: it waits until its signal aborts, then rejects
// with its own error. Called without a signal it rejects at once, so a missing pass-through fails fast.
function createWaitingOnSignal() {
  return (_params: unknown, options?: { signal?: AbortSignal }) => new Promise((_resolve, reject) => {
    const signal = options?.signal
    if (signal === undefined) {
      reject(new Error('no signal'))
      return
    }
    signal.addEventListener('abort', () => reject(new FakeSdkAbortError()), { once: true })
  })
}

const params = () => mockCreate.mock.calls[0]![0] as Record<string, unknown>

const BP = { mode: 'explicit' }

// A text block marked as a cache point.
const marked = (text: string): TextBlock => ({ type: 'text', text, cachePoint: true })

// A model OpenAI ships before gpt-5.6: it rejects prompt_cache_breakpoint.
const OLD_MODEL = 'gpt-4o'

// Counts the content parts of translated input items that carry a cache breakpoint.
function breakpointCount(input: unknown): number {
  return (input as Array<{ content: unknown }>)
    .flatMap((m) => (Array.isArray(m.content) ? m.content as Array<Record<string, unknown>> : []))
    .filter((part) => 'prompt_cache_breakpoint' in part)
    .length
}

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(stopResponse({ input_tokens: 10, output_tokens: 5 }))
})

describe('OpenAI — cancellation', () => {

  it('rejects with the reason and emits nothing when the signal is already aborted', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled before start')
    controller.abort(reason)
    const rec = recordingObserver()

    const error = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBe(reason)
    expect(rec.events).toEqual([])
    expect(mockCreate).not.toHaveBeenCalled()
  })

  it('passes the signal to the SDK and rejects with the reason when it aborts during the call', async () => {
    mockCreate.mockImplementation(createWaitingOnSignal())
    const controller = new AbortController()
    const rec = recordingObserver()

    const pending = new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.waitFor(() => expect(mockCreate).toHaveBeenCalled())
    controller.abort()
    const error = await pending

    expect(error).toBe(controller.signal.reason)
    expect((error as Error).name).toBe('AbortError')
    expect(mockCreate.mock.calls[0]![1].signal).toBe(controller.signal)
    expect(rec.types()).toEqual(['llm.request', 'llm.error'])
    expect(rec.error().error).toBe(controller.signal.reason)
    expect(rec.error().callId).toBe(rec.request().callId)
  })

  it('keeps a non-Error abort reason unchanged', async () => {
    mockCreate.mockImplementation(createWaitingOnSignal())
    const controller = new AbortController()
    const rec = recordingObserver()

    const pending = new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.waitFor(() => expect(mockCreate).toHaveBeenCalled())
    controller.abort('stop now')
    const error = await pending

    expect(error).toBe('stop now')
    expect(rec.error().error).toBe('stop now')
  })

  it('calls the SDK with one argument when no signal is given', async () => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(mockCreate.mock.calls[0]).toHaveLength(1)
  })

  it('rejects with the provider error unchanged when the signal did not abort', async () => {
    const failure = new Error('rate limited')
    mockCreate.mockRejectedValue(failure)
    const rec = recordingObserver()

    const error = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { signal: new AbortController().signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBe(failure)
    expect(rec.error().error).toBe(failure)
  })

  it('returns the result when the signal aborts after the response arrived', async () => {
    const controller = new AbortController()
    mockCreate.mockImplementation(async () => {
      controller.abort()
      return stopResponse({ input_tokens: 10, output_tokens: 5 })
    })
    const rec = recordingObserver()

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) })

    expect(result.text).toBe('ok')
    expect(rec.types()).toEqual(['llm.request', 'llm.response'])
  })

  it('an already aborted signal wins over an unsupported image type', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled')
    controller.abort(reason)

    const error = await new OpenAI(MODEL).invoke(
      [{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/bmp' }] }],
      { signal: controller.signal },
    ).catch((e: unknown) => e)

    expect(error).toBe(reason)
  })

})

describe('OpenAI — usage and cache counts', () => {

  it('maps cached and cache-write tokens as parts of input_tokens, the writes under the 30m TTL when no details are sent', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 100,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 60, cache_write_tokens: 30 },
    }))
    const rec = recordingObserver()

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).toEqual({ inputTokens: 100, outputTokens: 5, cacheReadTokens: 60, cacheWriteTokens: 30, cacheWriteTokensByTtl: { '30m': 30 } })
    expect(rec.response().tokens).toEqual({ input: 100, output: 5, cacheRead: 60, cacheWrite: 30, cacheWriteByTtl: { '30m': 30 } })
  })

  it.each([
    ['no input_tokens_details', { input_tokens: 10, output_tokens: 5 }],
    ['empty input_tokens_details', { input_tokens: 10, output_tokens: 5, input_tokens_details: {} }],
    ['input_tokens_details without cache fields', { input_tokens: 10, output_tokens: 5, input_tokens_details: { audio_tokens: 0 } }],
  ])('reports cacheReadTokens 0 and no cacheWriteTokens with %s', async (_label, usage) => {
    mockCreate.mockResolvedValue(stopResponse(usage))
    const rec = recordingObserver()

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).toEqual({ inputTokens: 10, outputTokens: 5, cacheReadTokens: 0 })
    expect(rec.response().tokens).toEqual({ input: 10, output: 5, cacheRead: 0 })
  })

  it('reports a cache-write count of 0, split under the 30m TTL, when OpenAI sends 0', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 10,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
    }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage).toEqual({ inputTokens: 10, outputTokens: 5, cacheReadTokens: 0, cacheWriteTokens: 0, cacheWriteTokensByTtl: { '30m': 0 } })
  })

  it('splits the cache writes by TTL from cache_write_tokens_details', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 100,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 50, cache_write_tokens_details: { ttl_30m_tokens: 20, ttl_12h_tokens: 30 } },
    }))
    const rec = recordingObserver()

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).toEqual({ inputTokens: 100, outputTokens: 5, cacheReadTokens: 0, cacheWriteTokens: 50, cacheWriteTokensByTtl: { '30m': 20, '12h': 30 } })
    expect(rec.response().tokens).toHaveProperty('cacheWriteByTtl', { '30m': 20, '12h': 30 })
  })

  it('leaves zero entries out of the TTL split', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 100,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 40, cache_write_tokens_details: { ttl_30m_tokens: 0, ttl_12h_tokens: 40 } },
    }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage.cacheWriteTokensByTtl).toEqual({ '12h': 40 })
  })

  it('reports an empty TTL split when the details show no writes', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 10,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0, cache_write_tokens_details: { ttl_30m_tokens: 0, ttl_12h_tokens: 0 } },
    }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage.cacheWriteTokens).toBe(0)
    expect(result.usage.cacheWriteTokensByTtl).toEqual({})
  })

  it('reports no TTL split when the details do not add up to cache_write_tokens', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 100,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 50, cache_write_tokens_details: { ttl_30m_tokens: 10, ttl_12h_tokens: 30 } },
    }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage.cacheWriteTokens).toBe(50)
    expect(result.usage).not.toHaveProperty('cacheWriteTokensByTtl')
  })

  it('reports no TTL split for a model known to predate gpt-5.6, even with details', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 100,
      output_tokens: 5,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0, cache_write_tokens_details: { ttl_30m_tokens: 0, ttl_12h_tokens: 0 } },
    }))

    const result = await new OpenAI(OLD_MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage).not.toHaveProperty('cacheWriteTokensByTtl')
  })

  it('reports no cache-write count for a model known to predate gpt-5.6, which always sends 0', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 4414,
      output_tokens: 3,
      input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
    }))

    const result = await new OpenAI(OLD_MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage).not.toHaveProperty('cacheWriteTokens')
    expect(result.usage).not.toHaveProperty('cacheWriteTokensByTtl')
    expect(result.usage.cacheReadTokens).toBe(0)
  })

  it('maps reasoning_tokens to reasoningTokens, a part of outputTokens', async () => {
    mockCreate.mockResolvedValue(stopResponse({
      input_tokens: 10,
      output_tokens: 277,
      output_tokens_details: { reasoning_tokens: 267 },
    }))
    const rec = recordingObserver()

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).toEqual({ inputTokens: 10, outputTokens: 277, reasoningTokens: 267, cacheReadTokens: 0 })
    expect(rec.response().tokens).toEqual({ input: 10, output: 277, reasoning: 267, cacheRead: 0 })
  })

  it('reports a reasoning count of 0 when OpenAI sends 0', async () => {
    mockCreate.mockResolvedValue(stopResponse({ input_tokens: 10, output_tokens: 5, output_tokens_details: { reasoning_tokens: 0 } }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage.reasoningTokens).toBe(0)
  })

  it('omits reasoningTokens when output_tokens_details has no reasoning count', async () => {
    mockCreate.mockResolvedValue(stopResponse({ input_tokens: 10, output_tokens: 5, output_tokens_details: { audio_tokens: 0 } }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage).not.toHaveProperty('reasoningTokens')
  })

  it('sets no reasoning text when the output has no reasoning summary', async () => {
    mockCreate.mockResolvedValue(stopResponse({ input_tokens: 10, output_tokens: 277, output_tokens_details: { reasoning_tokens: 267 } }))

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result).not.toHaveProperty('reasoning')
  })

  it('reports zero counts when usage is absent', async () => {
    mockCreate.mockResolvedValue(stopResponse())

    const result = await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage).toEqual({ inputTokens: 0, outputTokens: 0, cacheReadTokens: 0 })
  })

})

describe('OpenAI — prompt cache options', () => {

  it('sends promptCacheRetention as prompt_cache_retention, and no key when the key is unset', async () => {
    await new OpenAI(MODEL, { promptCacheRetention: '24h' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params().prompt_cache_retention).toBe('24h')
    expect(params()).not.toHaveProperty('prompt_cache_key')
  })

  it('sends promptCacheKey as prompt_cache_key, and no retention when retention is unset', async () => {
    await new OpenAI(MODEL, { promptCacheKey: 'tenant-a' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params().prompt_cache_key).toBe('tenant-a')
    expect(params()).not.toHaveProperty('prompt_cache_retention')
  })

  it('passes both values through without checking the model', async () => {
    await new OpenAI('gpt-5.5', { promptCacheRetention: 'in_memory', promptCacheKey: '' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params().prompt_cache_retention).toBe('in_memory')
    expect(params().prompt_cache_key).toBe('')
  })

  it('passes a retention value outside the type through as given', async () => {
    // as: a JavaScript caller can pass any string; OpenAI validates it
    const options = { promptCacheRetention: '1h' } as unknown as OpenAIOptions
    await new OpenAI(MODEL, options).invoke([{ role: 'user', content: 'hi' }])

    expect(params().prompt_cache_retention).toBe('1h')
  })

  it('sends cacheTtl as prompt_cache_options.ttl', async () => {
    await new OpenAI(MODEL, { cacheTtl: '12h' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params().prompt_cache_options).toEqual({ ttl: '12h' })
  })

  it('sends no prompt_cache_options when cacheTtl is unset', async () => {
    await new OpenAI(MODEL, { promptCacheRetention: '24h' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params()).not.toHaveProperty('prompt_cache_options')
  })

  it('sends cacheTtl and promptCacheRetention side by side', async () => {
    await new OpenAI(MODEL, { cacheTtl: '30m', promptCacheRetention: '24h' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params().prompt_cache_options).toEqual({ ttl: '30m' })
    expect(params().prompt_cache_retention).toBe('24h')
  })

  it('does not send cacheTtl to a model known to reject cache options', async () => {
    await new OpenAI(OLD_MODEL, { cacheTtl: '12h' }).invoke([{ role: 'user', content: 'hi' }])

    expect(params()).not.toHaveProperty('prompt_cache_options')
  })

  it('sends neither key when neither option is set', async () => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(params()).not.toHaveProperty('prompt_cache_retention')
    expect(params()).not.toHaveProperty('prompt_cache_key')
  })

})

describe('OpenAI — system prompt and cachePoint', () => {

  it('sends a string system prompt as a leading developer item', async () => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { system: 'Be brief.' })

    expect(params().input).toEqual([
      { role: 'developer', content: 'Be brief.' },
      { role: 'user', content: 'hi' },
    ])
  })

  it('sends a marked system block as a text part with a cache breakpoint, and an unmarked one without', async () => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], {
      system: [{ type: 'text', text: 'rules', cachePoint: true }, { type: 'text', text: 'task' }],
    })

    expect(params().input).toEqual([
      { role: 'developer', content: [{ type: 'input_text', text: 'rules', prompt_cache_breakpoint: BP }, { type: 'input_text', text: 'task' }] },
      { role: 'user', content: 'hi' },
    ])
  })

  it('adds no developer item when no system is given', async () => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }])

    expect(params().input).toEqual([{ role: 'user', content: 'hi' }])
  })

  it.each([
    ['an empty string', ''],
    ['an empty array', []],
  ])('passes %s system prompt through unchanged', async (_label, system) => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { system: system as string | TextBlock[] })

    expect((params().input as unknown[])[0]).toEqual({ role: 'developer', content: system })
  })

  it('puts system on llm.request only with captureIO', async () => {
    const system: TextBlock[] = [{ type: 'text', text: 'rules' }]
    const on = recordingObserver()
    const off = recordingObserver()

    await new OpenAI(MODEL, { captureIO: true }).invoke([{ role: 'user', content: 'hi' }], { system, telemetry: telemetryFor(on.observer) })
    await new OpenAI(MODEL).invoke([{ role: 'user', content: 'hi' }], { system, telemetry: telemetryFor(off.observer) })

    expect(on.request().system).toBe(system)
    expect('system' in off.request()).toBe(false)
  })

  it('sends marked user text and image parts with a cache breakpoint, and unmarked ones without', async () => {
    await new OpenAI(MODEL).invoke([{
      role: 'user',
      content: [
        { type: 'text', text: 'doc', cachePoint: true },
        { type: 'image', data: 'AAAA', mediaType: 'image/png', cachePoint: true },
        { type: 'image', data: 'BBBB', mediaType: 'image/png' },
      ],
    }])

    expect(params().input).toEqual([{
      role: 'user',
      content: [
        { type: 'input_text', text: 'doc', prompt_cache_breakpoint: BP },
        { type: 'input_image', image_url: 'data:image/png;base64,AAAA', detail: 'auto', prompt_cache_breakpoint: BP },
        { type: 'input_image', image_url: 'data:image/png;base64,BBBB', detail: 'auto' },
      ],
    }])
  })

  it('leaves the cache breakpoint out for a model known to predate gpt-5.6, and still makes the call', async () => {
    await new OpenAI(OLD_MODEL).invoke([{
      role: 'user',
      content: [
        { type: 'text', text: 'doc', cachePoint: true },
        { type: 'image', data: 'AAAA', mediaType: 'image/png', cachePoint: true },
      ],
    }], { system: [{ type: 'text', text: 'rules', cachePoint: true }] })

    expect(mockCreate).toHaveBeenCalledTimes(1)
    expect(breakpointCount(params().input)).toBe(0)
  })

  it('rejects a fourth cache point across system and messages before llm.request', async () => {
    const rec = recordingObserver()

    const error = await new OpenAI(MODEL).invoke([
      { role: 'user', content: [marked('turn 1')] },
      { role: 'assistant', content: 'ok' },
      { role: 'user', content: [marked('turn 3')] },
    ], { system: [marked('rules'), marked('style')], telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect((error as Error).message).toBe('Too many cache points for OpenAI: 4. At most 3 are allowed per request (system and messages together).')
    expect(mockCreate).not.toHaveBeenCalled()
    expect(rec.events).toEqual([])
  })

  it('sends three cache points', async () => {
    await new OpenAI(MODEL).invoke([{ role: 'user', content: [marked('doc')] }], { system: [marked('rules'), marked('style')] })

    expect(breakpointCount(params().input)).toBe(3)
  })

  it('does not count cache points for a model known to predate gpt-5.6', async () => {
    await new OpenAI(OLD_MODEL).invoke(
      [{ role: 'user', content: [marked('a'), marked('b'), marked('c')] }],
      { system: [marked('rules'), marked('style')] },
    )

    expect(mockCreate).toHaveBeenCalledTimes(1)
    expect(breakpointCount(params().input)).toBe(0)
  })

  it('an already aborted signal wins over too many cache points', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled')
    controller.abort(reason)

    const error = await new OpenAI(MODEL).invoke(
      [{ role: 'user', content: [marked('a'), marked('b')] }],
      { system: [marked('rules'), marked('style')], signal: controller.signal },
    ).catch((e: unknown) => e)

    expect(error).toBe(reason)
  })

})

describe('MockOpenAI — call controls', () => {

  const response = (usage: LLMResponse['usage']): LLMResponse => ({ text: 'ok', toolCalls: [], stopReason: 'end', usage })
  const plain = response({ inputTokens: 7, outputTokens: 3 })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('llm.response tokens mirror the returned usage, cache fields included', async () => {
    const rec = recordingObserver()
    const mock = new MockOpenAI(response({ inputTokens: 60, outputTokens: 5, cacheReadTokens: 30, cacheWriteTokens: 20 }))

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toEqual({ input: 60, output: 5, cacheRead: 30, cacheWrite: 20 })
  })

  it('llm.response tokens have no cache fields when the usage has none', async () => {
    const rec = recordingObserver()

    await new MockOpenAI(plain).invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toEqual({ input: 7, output: 3 })
    expect(rec.response().tokens).not.toHaveProperty('cacheWriteByTtl')
  })

  it('llm.response tokens mirror the reasoning count of the returned usage', async () => {
    const rec = recordingObserver()
    const mock = new MockOpenAI(response({ inputTokens: 60, outputTokens: 40, reasoningTokens: 32 }))

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toEqual({ input: 60, output: 40, reasoning: 32 })
  })

  it('llm.response tokens mirror the TTL split of the returned usage', async () => {
    const rec = recordingObserver()
    const mock = new MockOpenAI(response({ inputTokens: 60, outputTokens: 5, cacheWriteTokens: 3, cacheWriteTokensByTtl: { '30m': 3 } }))

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toHaveProperty('cacheWriteByTtl', { '30m': 3 })
  })

  it('waits latencyMs before answering', async () => {
    vi.useFakeTimers()
    const mock = new MockOpenAI(plain, { latencyMs: 100 })
    let settled = false

    const pending = mock.invoke([]).then((r) => { settled = true; return r })
    await vi.advanceTimersByTimeAsync(99)
    expect(settled).toBe(false)
    await vi.advanceTimersByTimeAsync(1)

    expect(settled).toBe(true)
    expect(await pending).toBe(plain)
  })

  it('rejects with the reason and emits llm.error when the signal aborts during latencyMs', async () => {
    vi.useFakeTimers()
    const controller = new AbortController()
    const rec = recordingObserver()
    const mock = new MockOpenAI(plain, { latencyMs: 100 })

    const pending = mock.invoke([], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.advanceTimersByTimeAsync(50)
    controller.abort()
    const error = await pending

    expect(error).toBe(controller.signal.reason)
    expect(rec.types()).toEqual(['llm.request', 'llm.error'])
    expect(rec.error().error).toBe(controller.signal.reason)
  })

  it('rejects with the reason and emits nothing when the signal is already aborted', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled')
    controller.abort(reason)
    const rec = recordingObserver()

    const error = await new MockOpenAI(plain).invoke([], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBe(reason)
    expect(rec.events).toEqual([])
  })

  it('rejects with the reason when the signal aborts after llm.request but before the wait starts', async () => {
    const controller = new AbortController()
    const rec = recordingObserver()
    const abortingWithin: TelemetryContext['within'] = async (_type, _payload, fn) => {
      controller.abort()
      return fn()
    }
    const mock = new MockOpenAI(plain, { latencyMs: 100 })

    const error = await mock.invoke([], { signal: controller.signal, telemetry: telemetryFor(rec.observer, abortingWithin) }).catch((e: unknown) => e)

    expect(error).toBe(controller.signal.reason)
    expect(rec.types()).toEqual(['llm.request', 'llm.error'])
  })

  it('removes its abort listener when the wait finishes', async () => {
    vi.useFakeTimers()
    const finished = new AbortController()
    const aborted = new AbortController()
    const mock = new MockOpenAI(plain, { latencyMs: 100 })

    const ok = mock.invoke([], { signal: finished.signal })
    await vi.advanceTimersByTimeAsync(100)
    await ok
    const cut = mock.invoke([], { signal: aborted.signal }).catch(() => undefined)
    await vi.advanceTimersByTimeAsync(10)
    aborted.abort()
    await cut

    expect(getEventListeners(finished.signal, 'abort')).toHaveLength(0)
    expect(getEventListeners(aborted.signal, 'abort')).toHaveLength(0)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('lastOptions holds tools, signal and system without telemetry', async () => {
    const tools = [{ name: 'search', description: 'web search', inputSchema: {} }]
    const signal = new AbortController().signal
    const system = 'Be brief.'
    const mock = new MockOpenAI(plain)
    expect(mock.lastOptions).toEqual({})

    await mock.invoke([], { tools, signal, system, telemetry: telemetryFor(recordingObserver().observer) })
    expect(mock.lastOptions).toEqual({ tools, signal, system })
    expect(mock.lastOptions.signal).toBe(signal)
    expect('telemetry' in mock.lastOptions).toBe(false)

    await mock.invoke([])
    expect(mock.lastOptions).toEqual({})
  })

  it('records lastMessages and lastOptions even when the call fails', async () => {
    const messages: Message[] = [{ role: 'user', content: 'hi' }]
    const signal = new AbortController().signal
    const mock = new MockOpenAI()

    const error = await mock.invoke(messages, { signal }).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(MockOpenAIEmptyQueueError)
    expect(mock.lastMessages).toBe(messages)
    expect(mock.lastOptions.signal).toBe(signal)
  })

  it('puts system on llm.request only with captureIO', async () => {
    const system: TextBlock[] = [{ type: 'text', text: 'rules' }]
    const on = recordingObserver()
    const off = recordingObserver()

    await new MockOpenAI(plain, { captureIO: true }).invoke([], { system, telemetry: telemetryFor(on.observer) })
    await new MockOpenAI(plain).invoke([], { system, telemetry: telemetryFor(off.observer) })

    expect(on.request().system).toBe(system)
    expect('system' in off.request()).toBe(false)
  })

})
