import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { Message } from '@noetaris/harness-types'
import { OpenAI } from './openai.js'

// A TelemetryContext `within` with no observer scope: runs fn directly.
const passthroughWithin = <T>(_type: string, _payload: unknown, fn: () => Promise<T>): Promise<T> => fn()

// minimal stop response used across multiple test cases
const minimalStopResponse = {
  choices: [{ message: { role: 'assistant', content: 'ok', tool_calls: undefined }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 5, completion_tokens: 2 },
}

const mockCreate = vi.fn()

vi.mock('openai', () => {
  function MockOpenAISDK() {
    return { chat: { completions: { create: mockCreate } } }
  }
  return { default: MockOpenAISDK }
})

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(minimalStopResponse)
})

describe('OpenAI', () => {

  describe('Group 1: Basic invocation and request shape', () => {

    it('sends correct model and user message and returns normalized LLMResponse', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'Hello back', tool_calls: undefined }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 10, completion_tokens: 5 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({ model: 'gpt-4o', messages: [{ role: 'user', content: 'hello' }] }))
      expect(result.text).toBe('Hello back')
      expect(result.toolCalls).toEqual([])
      expect(result.stopReason).toBe('end')
    })

    it('omits tools field from SDK call when options not provided', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'ping' }])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.not.objectContaining({ tools: expect.anything() }))
      expect(result.text).toBe('ok')
    })

  })

  describe('Group 2: Message translation (harness → OpenAI format)', () => {

    it('translates Tool array to OpenAI tools format', async () => {
      // arrange
      const tool = { name: 'get_weather', description: 'Get current weather', inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } }
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: null, tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] }, finish_reason: 'tool_calls' }],
        usage: { prompt_tokens: 20, completion_tokens: 8 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([{ role: 'user', content: 'What is the weather?' }], { tools: [tool] })

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        tools: [{ type: 'function', function: { name: 'get_weather', description: 'Get current weather', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } }],
      }))
    })

    it('translates assistant message with toolCalls only — content is null', async () => {
      // arrange
      // omit content entirely (exactOptionalPropertyTypes: no explicit undefined)
      const assistantMsg: { role: 'assistant'; toolCalls: { id: string; name: string; input: { city: string } }[] } = { role: 'assistant', toolCalls: [{ id: 'tc1', name: 'get_weather', input: { city: 'Paris' } }] }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([assistantMsg])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [{ role: 'assistant', content: null, tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] }],
      }))
    })

    it('translates assistant message with both content and toolCalls', async () => {
      // arrange
      const assistantMsg = { role: 'assistant' as const, content: 'Calling tool', toolCalls: [{ id: 'tc2', name: 'lookup', input: { q: 'test' } }] }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([assistantMsg])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [{ role: 'assistant', content: 'Calling tool', tool_calls: [{ id: 'tc2', type: 'function', function: { name: 'lookup', arguments: '{"q":"test"}' } }] }],
      }))
    })

    it('translates a single tool message with correct role and fields', async () => {
      // arrange
      const toolMsg = { role: 'tool' as const, toolCallId: 'tc1', content: '{"temp":22}' }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([toolMsg])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [{ role: 'tool', tool_call_id: 'tc1', content: '{"temp":22}' }],
      }))
    })

    it('translates multiple consecutive tool messages as separate messages — no grouping', async () => {
      // arrange
      const msgs = [
        { role: 'tool' as const, toolCallId: 'tc1', content: 'result1' },
        { role: 'tool' as const, toolCallId: 'tc2', content: 'result2' },
      ]
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'got both', tool_calls: undefined }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 20, completion_tokens: 5 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke(msgs)

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [
          { role: 'tool', tool_call_id: 'tc1', content: 'result1' },
          { role: 'tool', tool_call_id: 'tc2', content: 'result2' },
        ],
      }))
    })

    it('translates assistant message with no content and no toolCalls — content is empty string', async () => {
      // arrange
      // omit both optional properties entirely (exactOptionalPropertyTypes: no explicit undefined)
      const assistantMsg: { role: 'assistant' } = { role: 'assistant' }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([assistantMsg])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [{ role: 'assistant', content: '' }],
      }))
    })

  })

  describe('Group 3: Response normalization (OpenAI → LLMResponse)', () => {

    it.each([
      ['stop', 'end'],
      ['length', 'max_tokens'],
      ['tool_calls', 'tool_use'],
      ['content_filter', 'refusal'],
      ['function_call', 'end'],
      ['some_future_reason', 'end'],
    ])('maps finish_reason "%s" to stopReason "%s" and keeps the raw value', async (raw, expected) => {
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: '', tool_calls: undefined }, finish_reason: raw }],
        usage: { prompt_tokens: 5, completion_tokens: 0 },
      })

      const result = await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe(expected)
      expect(result.providerStopReason).toBe(raw)
    })

    it('omits providerStopReason when finish_reason is null', async () => {
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'ok', tool_calls: undefined }, finish_reason: null }],
        usage: { prompt_tokens: 5, completion_tokens: 1 },
      })

      const result = await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe('end')
      expect(result).not.toHaveProperty('providerStopReason')
    })

    it('normalizes tool_calls response with stopReason tool_use and parsed input', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: null, tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] }, finish_reason: 'tool_calls' }],
        usage: { prompt_tokens: 20, completion_tokens: 8 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'weather?' }], { tools: [{ name: 'get_weather', description: 'Get weather', inputSchema: {} }] })

      // assert
      expect(result.toolCalls).toEqual([{ id: 'tc1', name: 'get_weather', input: { city: 'Paris' } }])
      expect(result.text).toBe('')
      expect(result.stopReason).toBe('tool_use')
    })

    it('maps finish_reason "length" to stopReason "max_tokens"', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'truncated...', tool_calls: undefined }, finish_reason: 'length' }],
        usage: { prompt_tokens: 100, completion_tokens: 200 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'write a lot' }])

      // assert
      expect(result.stopReason).toBe('max_tokens')
    })

    it('parses valid JSON arguments string to object in ToolCall.input', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: null, tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'lookup', arguments: '{"q":"hello","limit":5}' } }] }, finish_reason: 'tool_calls' }],
        usage: { prompt_tokens: 10, completion_tokens: 4 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'search' }], { tools: [{ name: 'lookup', description: 'search', inputSchema: {} }] })

      // assert
      expect(result.toolCalls[0]?.input).toEqual({ q: 'hello', limit: 5 })
    })

    it('uses raw string as input when arguments JSON is malformed — no throw', async () => {
      // arrange
      const malformedArgs = '{"city": "Pa'
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: null, tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'get_weather', arguments: malformedArgs } }] }, finish_reason: 'tool_calls' }],
        usage: { prompt_tokens: 10, completion_tokens: 4 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'weather?' }], { tools: [{ name: 'get_weather', description: 'Get weather', inputSchema: {} }] })

      // assert
      expect(result.toolCalls[0]?.input).toBe(malformedArgs)
      expect(result.toolCalls[0]?.input).not.toBeUndefined()
    })

    it('maps null content to empty string', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: null, tool_calls: undefined }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 5, completion_tokens: 0 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      expect(result.text).toBe('')
    })

    it('normalizes response with both content and tool_calls', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'Sure, fetching...', tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'fetch', arguments: '{}' } }] }, finish_reason: 'tool_calls' }],
        usage: { prompt_tokens: 15, completion_tokens: 10 },
      })
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'go' }], { tools: [{ name: 'fetch', description: 'fetch data', inputSchema: {} }] })

      // assert
      expect(result.text).toBe('Sure, fetching...')
      expect(result.toolCalls).toHaveLength(1)
      expect(result.toolCalls[0]).toMatchObject({ id: 'tc1', name: 'fetch', input: {} })
      expect(result.stopReason).toBe('tool_use')
    })

  })

  // Group 4 (Observer wiring and StepContext) moved to telemetry.test.ts: per-call
  // emission with token/metadata payload, stepContext attribution, and the no-onEvent case.

  describe('Group 5: Error propagation', () => {

    // "API error — llm.response not emitted" → telemetry.test.ts.

    it('propagates network error from SDK', async () => {
      // arrange
      const networkError = new Error('ECONNREFUSED')
      mockCreate.mockRejectedValue(networkError)
      const adapter = new OpenAI('gpt-4o')

      // act / assert
      await expect(adapter.invoke([{ role: 'user', content: 'hi' }])).rejects.toThrow('ECONNREFUSED')
    })

    it('throws specific error when choices array is empty — llm.response not emitted', async () => {
      // arrange
      mockCreate.mockResolvedValue({ choices: [], usage: { prompt_tokens: 5, completion_tokens: 0 } })
      const adapter = new OpenAI('gpt-4o')
      const observer = { onEvent: vi.fn() }

      // act / assert
      await expect(adapter.invoke([{ role: 'user', content: 'hi' }], {
        telemetry: { observer, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })).rejects.toThrow('OpenAI response contained no choices')
      const eventTypes = observer.onEvent.mock.calls.map((c: unknown[]) => c[1])
      expect(eventTypes).not.toContain('llm.response')
    })

  })

  describe('Group 1b: Generation params — absent params are not forwarded', () => {

    it('omits all generation param keys when constructed with no options', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini')

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).not.toHaveProperty('temperature')
      expect(callArg).not.toHaveProperty('max_completion_tokens')
      expect(callArg).not.toHaveProperty('top_p')
      expect(callArg).not.toHaveProperty('seed')
    })

  })

  describe('Group 2b: Generation params — individual and combined params forwarded with correct field names', () => {

    it('forwards temperature when set', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini', { temperature: 0.3 })

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).toMatchObject({ temperature: 0.3 })
    })

    it('forwards maxTokens as max_completion_tokens when set', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini', { maxTokens: 512 })

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).toMatchObject({ max_completion_tokens: 512 })
      expect(callArg).not.toHaveProperty('max_tokens')
      expect(callArg).not.toHaveProperty('maxTokens')
    })

    it('forwards topP as top_p when set', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini', { topP: 0.8 })

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).toMatchObject({ top_p: 0.8 })
      expect(callArg).not.toHaveProperty('topP')
    })

    it('forwards seed when set', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini', { seed: 42 })

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).toMatchObject({ seed: 42 })
    })

    it('forwards all four params when all are set', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini', { temperature: 0.7, maxTokens: 200, topP: 0.95, seed: 99 })

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).toMatchObject({ temperature: 0.7, max_completion_tokens: 200, top_p: 0.95, seed: 99 })
    })

  })

  describe('Group 3b: Generation params — omitted optional params are excluded from request', () => {

    it('excludes all generation param keys when none are provided', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini', {})

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = mockCreate.mock.calls[0]?.[0] as Record<string, unknown>
      expect(callArg).not.toHaveProperty('temperature')
      expect(callArg).not.toHaveProperty('max_completion_tokens')
      expect(callArg).not.toHaveProperty('top_p')
      expect(callArg).not.toHaveProperty('seed')
    })

  })

  describe('Group 4b: Generation params — observer event integrity with generation params', () => {

    it('emits llm.response event with correct fields when generation params are set', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        choices: [{ message: { role: 'assistant', content: 'reply', tool_calls: undefined }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
        model: 'gpt-4o-mini',
      })
      const adapter = new OpenAI('gpt-4o-mini', { temperature: 0.5, maxTokens: 100 })
      const onEvent = vi.fn()

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }], {
        telemetry: { observer: { onEvent }, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })

      // assert
      expect(onEvent).toHaveBeenCalledWith(
        expect.any(Object),
        'llm.response',
        expect.objectContaining({ tokens: { input: 10, output: 5, cacheRead: 0 }, modelId: 'gpt-4o-mini', stopReason: 'end', providerName: 'openai' }),
      )
    })

  })

  describe('Group 5: "llm.request" emission', () => {

    it('emits "llm.request" with modelId and providerName before chat.completions.create', async () => {
      // arrange
      const mockObserver = { onEvent: vi.fn() }
      const adapter = new OpenAI('gpt-4o-mini')

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }], {
        tools: [{ name: 'search', description: 'search', inputSchema: {} }],
        telemetry: { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })

      // assert
      expect(mockObserver.onEvent.mock.calls[0]?.[1]).toBe('llm.request')
      expect(mockObserver.onEvent.mock.calls[0]?.[2]).toMatchObject({ modelId: 'gpt-4o-mini', providerName: 'openai' })
      expect(mockCreate).toHaveBeenCalledOnce()
      expect(mockObserver.onEvent.mock.invocationCallOrder[0] ?? 0).toBeLessThan(mockCreate.mock.invocationCallOrder[0] ?? 0)
    })

    it('"llm.request" payload excludes messages and tools; "llm.response" excludes output', async () => {
      // arrange
      const mockObserver = { onEvent: vi.fn() }
      const adapter = new OpenAI('gpt-4o-mini')

      // act
      await adapter.invoke([{ role: 'user', content: 'hi' }], {
        telemetry: { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })

      // assert
      expect(mockObserver.onEvent.mock.calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
      expect(mockObserver.onEvent.mock.calls[0]?.[2]).not.toHaveProperty('messages')
      expect(mockObserver.onEvent.mock.calls[0]?.[2]).not.toHaveProperty('tools')
      expect(mockObserver.onEvent.mock.calls[1]?.[2]).not.toHaveProperty('output')
    })

    // "before SDK throw, no llm.response" → telemetry.test.ts.

  })

  describe('Group 6: Edge cases and repeated calls', () => {

    it('passes empty messages array to the SDK without modification', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({ messages: [] }))
    })

    // Per-instance observer/StepContext rebinding no longer exists (telemetry is per call);
    // the old "second bindObserver replaces first" / "last setStepContext wins" tests are removed.

  })

  describe('Group 7: Image input', () => {

    const SUPPORTED = 'image/jpeg, image/png, image/gif, image/webp'
    const unsupportedMessage = (mediaType: string) =>
      `Unsupported image media type "${mediaType}" for OpenAI. Supported: ${SUPPORTED}.`

    it('maps [text, image] to a text part and an image_url part with a base64 data URL', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([
        { role: 'user', content: [{ type: 'text', text: 'Check my work' }, { type: 'image', data: 'iVBORw0KGgo=', mediaType: 'image/png' }] },
      ])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Check my work' },
              { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } },
            ],
          },
        ],
      }))
    })

    it('keeps block order and maps every image with its own media type', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([
        {
          role: 'user',
          content: [
            { type: 'image', data: 'IMG1', mediaType: 'image/jpeg' },
            { type: 'text', text: 'compare' },
            { type: 'image', data: 'IMG2', mediaType: 'image/webp' },
          ],
        },
      ])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages[0].content).toEqual([
        { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,IMG1' } },
        { type: 'text', text: 'compare' },
        { type: 'image_url', image_url: { url: 'data:image/webp;base64,IMG2' } },
      ])
    })

    it.each(['image/jpeg', 'image/gif', 'image/webp'])('accepts %s and puts it in the data URL prefix', async (mediaType) => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType }] }])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages[0].content).toEqual([
        { type: 'image_url', image_url: { url: `data:${mediaType};base64,AAAA` } },
      ])
    })

    it.each(['image/bmp', 'image/PNG', ''])('rejects unsupported media type "%s" with a clear error and does not call the SDK', async (mediaType) => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = adapter.invoke([{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType }] }])

      // assert
      await expect(result).rejects.toThrow(unsupportedMessage(mediaType))
      expect(mockCreate).not.toHaveBeenCalled()
    })

    it('emits no observer event when an image media type is rejected', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')
      const observer = { onEvent: vi.fn() }

      // act
      const result = adapter.invoke(
        [{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/bmp' }] }],
        { telemetry: { observer, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin } },
      )

      // assert
      await expect(result).rejects.toThrow(unsupportedMessage('image/bmp'))
      expect(observer.onEvent).not.toHaveBeenCalled()
    })

    it('rejects an unsupported image in an earlier message even when the last message is valid', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')
      const messages: Message[] = [
        { role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/bmp' }] },
        { role: 'assistant', content: 'I see it' },
        { role: 'user', content: [{ type: 'text', text: 'and now?' }, { type: 'image', data: 'BBBB', mediaType: 'image/png' }] },
      ]

      // act
      const result = adapter.invoke(messages)

      // assert
      await expect(result).rejects.toThrow(unsupportedMessage('image/bmp'))
      expect(mockCreate).not.toHaveBeenCalled()
    })

    it('uses data verbatim in the URL without validating or rewriting it', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([{ role: 'user', content: [{ type: 'image', data: 'data:image/png;base64,AAA', mediaType: 'image/png' }] }])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages[0].content).toEqual([
        { type: 'image_url', image_url: { url: 'data:image/png;base64,data:image/png;base64,AAA' } },
      ])
    })

    it('passes an empty array, a text-only array and an empty text part through as arrays', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([
        { role: 'user', content: [] },
        { role: 'user', content: [{ type: 'text', text: 'hi' }] },
        { role: 'user', content: [{ type: 'text', text: '' }] },
      ])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({
        messages: [
          { role: 'user', content: [] },
          { role: 'user', content: [{ type: 'text', text: 'hi' }] },
          { role: 'user', content: [{ type: 'text', text: '' }] },
        ],
      }))
    })

  })

})
