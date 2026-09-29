import { describe, it, expect, vi, beforeEach } from 'vitest'
import { OpenAI } from './openai.js'
import { MockOpenAI } from './mock-openai.js'

const stopResponse = {
  choices: [{ message: { role: 'assistant', content: 'ok', tool_calls: undefined }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 5, completion_tokens: 2 },
}

const mockCreate = vi.fn()
vi.mock('openai', () => {
  function MockOpenAISDK() { return { chat: { completions: { create: mockCreate } } } }
  return { default: MockOpenAISDK }
})

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(stopResponse)
})

const stepCtx = { agentId: 'a1', sessionId: 's1', stepName: 'callModel' }
type Call = [unknown, string, Record<string, unknown>]

describe('OpenAI — per-call telemetry (RA)', () => {
  it('emits llm.request then llm.response on telemetry.stepContext, sharing one callId', async () => {
    const onEvent = vi.fn()
    const llm = new OpenAI('gpt-4o', { apiKey: 'k' })

    await llm.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: { onEvent }, stepContext: stepCtx } })

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[0]![0]).toEqual(stepCtx)
    expect(calls[1]![0]).toEqual(stepCtx)
    const reqId = calls[0]![2].callId
    expect(typeof reqId).toBe('string')
    expect((reqId as string).length).toBeGreaterThan(0)
    expect(calls[1]![2].callId).toBe(reqId)
    expect(calls[1]![2]).toMatchObject({ tokens: { input: 5, output: 2 }, modelId: 'gpt-4o', providerName: 'openai', stopReason: 'end' })
  })

  it('mints a distinct callId per invoke', async () => {
    const onEvent = vi.fn()
    const llm = new OpenAI('gpt-4o', { apiKey: 'k' })
    const telemetry = { observer: { onEvent }, stepContext: stepCtx }

    await llm.invoke([{ role: 'user', content: 'a' }], { telemetry })
    await llm.invoke([{ role: 'user', content: 'b' }], { telemetry })

    const resIds = (onEvent.mock.calls as Call[]).filter(c => c[1] === 'llm.response').map(c => c[2].callId)
    expect(resIds).toHaveLength(2)
    expect(resIds[0]).not.toBe(resIds[1])
  })

  it('withTelemetry(tc).invoke(m) emits the same as invoke(m, { telemetry: tc })', async () => {
    const onEvent = vi.fn()
    const llm = new OpenAI('gpt-4o', { apiKey: 'k' })

    await llm.withTelemetry({ observer: { onEvent }, stepContext: stepCtx }).invoke([{ role: 'user', content: 'hi' }])

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[1]![0]).toEqual(stepCtx)
  })

  it('telemetry-less invoke returns a normal response without throwing', async () => {
    const llm = new OpenAI('gpt-4o', { apiKey: 'k' })
    await expect(llm.invoke([{ role: 'user', content: 'hi' }])).resolves.toBeDefined()
  })

  it('provider error propagates and no llm.response is emitted', async () => {
    mockCreate.mockRejectedValue(new Error('AuthErr'))
    const onEvent = vi.fn()
    const llm = new OpenAI('gpt-4o', { apiKey: 'k' })

    await expect(
      llm.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: { onEvent }, stepContext: stepCtx } }),
    ).rejects.toThrow('AuthErr')

    expect((onEvent.mock.calls as Call[]).map(c => c[1])).not.toContain('llm.response')
  })

  it('does not throw when telemetry.observer has no onEvent', async () => {
    const llm = new OpenAI('gpt-4o', { apiKey: 'k' })
    await expect(
      llm.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: {}, stepContext: stepCtx } }),
    ).resolves.toBeDefined()
  })
})

describe('MockOpenAI — per-call telemetry (MK, emits both events)', () => {
  it('emits llm.request then llm.response on telemetry.stepContext, sharing one callId', async () => {
    const onEvent = vi.fn()
    const mock = new MockOpenAI({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })

    await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: { onEvent }, stepContext: stepCtx } })

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[0]![0]).toEqual(stepCtx)
    expect(calls[1]![0]).toEqual(stepCtx)
    expect(typeof calls[0]![2].callId).toBe('string')
    expect(calls[1]![2].callId).toBe(calls[0]![2].callId)
  })

  it('telemetry-less invoke returns the queued response without throwing', async () => {
    const mock = new MockOpenAI({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
    await expect(mock.invoke([{ role: 'user', content: 'hi' }])).resolves.toMatchObject({ text: 'x' })
  })

  it('withTelemetry(tc).invoke(m) forwards telemetry', async () => {
    const onEvent = vi.fn()
    const mock = new MockOpenAI({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })

    await mock.withTelemetry({ observer: { onEvent }, stepContext: stepCtx }).invoke([{ role: 'user', content: 'hi' }])

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[1]![0]).toEqual(stepCtx)
  })

  it('does not throw when telemetry.observer has no onEvent', async () => {
    const mock = new MockOpenAI({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
    await expect(
      mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: { observer: {}, stepContext: stepCtx } }),
    ).resolves.toBeDefined()
  })
})
