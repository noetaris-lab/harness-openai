import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { Message, ToolCall } from '@noetaris/harness-types'
import { OpenAI } from './openai.js'

// A TelemetryContext `within` with no observer scope: runs fn directly.
const passthroughWithin = <T>(_type: string, _payload: unknown, fn: () => Promise<T>): Promise<T> => fn()

const messageItem = (text: string) => ({ type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text, annotations: [] }] })
const callItem = (callId: string, name: string, args: string) => ({ type: 'function_call', id: `fc_${callId}`, call_id: callId, name, arguments: args, status: 'completed' })
const reasoningItem = (enc: string, summary: string[] = []) => ({
  type: 'reasoning',
  id: `rs_${enc}`,
  summary: summary.map((text) => ({ type: 'summary_text', text })),
  content: [],
  encrypted_content: enc,
})

// A Responses API reply with the given output items.
const reply = (output: unknown[], extra: Record<string, unknown> = {}) => ({
  status: 'completed',
  incomplete_details: null,
  error: null,
  output,
  usage: { input_tokens: 5, output_tokens: 2, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } },
  ...extra,
})

// minimal stop response used across multiple test cases
const minimalStopResponse = reply([messageItem('ok')])

const mockCreate = vi.fn()

vi.mock('openai', () => {
  function MockOpenAISDK() {
    return { responses: { create: mockCreate } }
  }
  return { default: MockOpenAISDK }
})

const params = () => mockCreate.mock.calls[0]?.[0] as Record<string, unknown>

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(minimalStopResponse)
})

describe('OpenAI', () => {

  describe('Basic invocation and request shape', () => {

    it('sends correct model and user message and returns normalized LLMResponse', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([messageItem('Hello back')]))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({ model: 'gpt-4o', input: [{ role: 'user', content: 'hello' }] }))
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

    it('always sends store false and asks for encrypted reasoning content', async () => {
      await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(params().store).toBe(false)
      expect(params().include).toEqual(['reasoning.encrypted_content'])
    })

  })

  describe('Message translation (harness → Responses input)', () => {

    it('translates Tool array to Responses function tools with strict false', async () => {
      // arrange
      const tool = { name: 'get_weather', description: 'Get current weather', inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([{ role: 'user', content: 'What is the weather?' }], { tools: [tool] })

      // assert
      expect(params().tools).toEqual([
        { type: 'function', name: 'get_weather', description: 'Get current weather', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] }, strict: false },
      ])
    })

    it('translates an assistant message with toolCalls only to function_call items', async () => {
      // arrange
      const assistantMsg: Message = { role: 'assistant', toolCalls: [{ id: 'tc1', name: 'get_weather', input: { city: 'Paris' } }] }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([assistantMsg])

      // assert
      expect(params().input).toEqual([{ type: 'function_call', call_id: 'tc1', name: 'get_weather', arguments: '{"city":"Paris"}' }])
    })

    it('translates an assistant message with content and toolCalls to a message, then one function_call per call', async () => {
      // arrange
      const assistantMsg: Message = {
        role: 'assistant',
        content: 'Calling tools',
        toolCalls: [{ id: 'tc2', name: 'lookup', input: { q: 'test' } }, { id: 'tc3', name: 'lookup', input: { q: 'more' } }],
      }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([assistantMsg])

      // assert
      expect(params().input).toEqual([
        { role: 'assistant', content: 'Calling tools' },
        { type: 'function_call', call_id: 'tc2', name: 'lookup', arguments: '{"q":"test"}' },
        { type: 'function_call', call_id: 'tc3', name: 'lookup', arguments: '{"q":"more"}' },
      ])
    })

    it('translates a tool message to a function_call_output item', async () => {
      // arrange
      const toolMsg = { role: 'tool' as const, toolCallId: 'tc1', content: '{"temp":22}' }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([toolMsg])

      // assert
      expect(params().input).toEqual([{ type: 'function_call_output', call_id: 'tc1', output: '{"temp":22}' }])
    })

    it('translates multiple consecutive tool messages as separate items — no grouping', async () => {
      // arrange
      const msgs = [
        { role: 'tool' as const, toolCallId: 'tc1', content: 'result1' },
        { role: 'tool' as const, toolCallId: 'tc2', content: 'result2' },
      ]
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke(msgs)

      // assert
      expect(params().input).toEqual([
        { type: 'function_call_output', call_id: 'tc1', output: 'result1' },
        { type: 'function_call_output', call_id: 'tc2', output: 'result2' },
      ])
    })

    it('translates assistant message with no content and no toolCalls — content is empty string', async () => {
      // arrange
      const assistantMsg: Message = { role: 'assistant' }
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([assistantMsg])

      // assert
      expect(params().input).toEqual([{ role: 'assistant', content: '' }])
    })

  })

  describe('Response normalization (Responses output → LLMResponse)', () => {

    it.each([
      ['completed', null, 'end', 'completed'],
      ['incomplete', { reason: 'max_output_tokens' }, 'max_tokens', 'max_output_tokens'],
      ['incomplete', { reason: 'content_filter' }, 'refusal', 'content_filter'],
      ['incomplete', { reason: 'max_messages' }, 'end', 'max_messages'],
      ['incomplete', { reason: 'some_future_reason' }, 'end', 'some_future_reason'],
      ['incomplete', null, 'end', 'incomplete'],
      ['cancelled', null, 'end', 'cancelled'],
    ])('maps status "%s" with incomplete_details %j to stopReason "%s" and providerStopReason "%s"', async (status, details, expected, raw) => {
      mockCreate.mockResolvedValue(reply([messageItem('')], { status, incomplete_details: details }))

      const result = await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe(expected)
      expect(result.providerStopReason).toBe(raw)
    })

    it('omits providerStopReason when the response has no status', async () => {
      mockCreate.mockResolvedValue(reply([messageItem('ok')], { status: undefined }))

      const result = await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe('end')
      expect(result).not.toHaveProperty('providerStopReason')
    })

    it('normalizes a function_call reply to stopReason tool_use with parsed input', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([callItem('tc1', 'get_weather', '{"city":"Paris"}')]))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'weather?' }], { tools: [{ name: 'get_weather', description: 'Get weather', inputSchema: {} }] })

      // assert
      expect(result.toolCalls).toEqual([{ id: 'tc1', name: 'get_weather', input: { city: 'Paris' } }])
      expect(result.text).toBe('')
      expect(result.stopReason).toBe('tool_use')
      expect(result.providerStopReason).toBe('completed')
    })

    it('maps max_output_tokens to max_tokens and returns no partial tool calls', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply(
        [messageItem('truncated...'), { ...callItem('tc1', 'get_weather', '{"ci'), status: 'incomplete' }],
        { status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' } },
      ))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'write a lot' }])

      // assert
      expect(result.stopReason).toBe('max_tokens')
      expect(result.text).toBe('truncated...')
      expect(result.toolCalls).toEqual([])
    })

    it('parses valid JSON arguments string to object in ToolCall.input', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([callItem('tc1', 'lookup', '{"q":"hello","limit":5}')]))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'search' }], { tools: [{ name: 'lookup', description: 'search', inputSchema: {} }] })

      // assert
      expect(result.toolCalls[0]?.input).toEqual({ q: 'hello', limit: 5 })
    })

    it('uses raw string as input when arguments JSON is malformed — no throw', async () => {
      // arrange
      const malformedArgs = '{"city": "Pa'
      mockCreate.mockResolvedValue(reply([callItem('tc1', 'get_weather', malformedArgs)]))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'weather?' }], { tools: [{ name: 'get_weather', description: 'Get weather', inputSchema: {} }] })

      // assert
      expect(result.toolCalls[0]?.input).toBe(malformedArgs)
    })

    it('returns empty text when the output has no message', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([]))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      expect(result.text).toBe('')
    })

    it('returns both the text and the tool calls of one reply', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([messageItem('Sure, fetching...'), callItem('tc1', 'fetch', '{}'), callItem('tc2', 'fetch', '{"page":2}')]))
      const adapter = new OpenAI('gpt-4o')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'go' }], { tools: [{ name: 'fetch', description: 'fetch data', inputSchema: {} }] })

      // assert
      expect(result.text).toBe('Sure, fetching...')
      expect(result.toolCalls).toEqual([
        { id: 'tc1', name: 'fetch', input: {} },
        { id: 'tc2', name: 'fetch', input: { page: 2 } },
      ])
      expect(result.stopReason).toBe('tool_use')
    })

    it('joins the text of several output_text parts and messages', async () => {
      mockCreate.mockResolvedValue(reply([
        { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Hello ', annotations: [] }, { type: 'output_text', text: 'there', annotations: [] }] },
        messageItem('!'),
      ]))

      const result = await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(result.text).toBe('Hello there!')
    })

    it('maps a refusal part to stopReason refusal with its text', async () => {
      mockCreate.mockResolvedValue(reply([{ type: 'message', role: 'assistant', content: [{ type: 'refusal', refusal: 'I cannot help with that.' }] }]))

      const result = await new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe('refusal')
      expect(result.providerStopReason).toBe('completed')
      expect(result.text).toBe('I cannot help with that.')
      expect(result.toolCalls).toEqual([])
    })

    it('throws the response error when the status is failed', async () => {
      mockCreate.mockResolvedValue(reply([], { status: 'failed', error: { code: 'server_error', message: 'boom' } }))

      await expect(new OpenAI('gpt-4o').invoke([{ role: 'user', content: 'hi' }])).rejects.toThrow('OpenAI response failed: server_error: boom')
    })

  })

  describe('Reasoning items and providerState', () => {

    it('puts the reasoning items before a function_call on that call, as plain JSON without the item id', async () => {
      mockCreate.mockResolvedValue(reply([
        reasoningItem('ENC1', ['thinking']),
        messageItem('Let me check.'),
        callItem('tc1', 'get_weather', '{"city":"Paris"}'),
        reasoningItem('ENC2'),
        callItem('tc2', 'get_weather', '{"city":"Rome"}'),
        callItem('tc3', 'get_weather', '{"city":"Oslo"}'),
      ]))

      const result = await new OpenAI('gpt-6.2-sol').invoke([{ role: 'user', content: 'weather?' }])

      expect(result.toolCalls).toEqual([
        { id: 'tc1', name: 'get_weather', input: { city: 'Paris' }, providerState: { openai: { items: [{ type: 'reasoning', summary: [{ type: 'summary_text', text: 'thinking' }], encrypted_content: 'ENC1' }] } } },
        { id: 'tc2', name: 'get_weather', input: { city: 'Rome' }, providerState: { openai: { items: [{ type: 'reasoning', summary: [], encrypted_content: 'ENC2' }] } } },
        { id: 'tc3', name: 'get_weather', input: { city: 'Oslo' } },
      ])
      expect(JSON.parse(JSON.stringify(result.toolCalls))).toEqual(result.toolCalls)
    })

    it('keeps no reasoning items that come after the last call or in a reply without calls', async () => {
      mockCreate.mockResolvedValueOnce(reply([callItem('tc1', 'f', '{}'), reasoningItem('LATE')]))
      mockCreate.mockResolvedValueOnce(reply([reasoningItem('ENC'), messageItem('done')]))
      const llm = new OpenAI('gpt-6.2-sol')

      const withCall = await llm.invoke([{ role: 'user', content: 'a' }])
      const textOnly = await llm.invoke([{ role: 'user', content: 'b' }])

      expect(withCall.toolCalls).toEqual([{ id: 'tc1', name: 'f', input: {} }])
      expect(textOnly.toolCalls).toEqual([])
      expect(JSON.stringify(textOnly)).not.toContain('ENC')
    })

    it('skips a reasoning item without encrypted content', async () => {
      mockCreate.mockResolvedValue(reply([{ type: 'reasoning', id: 'rs_1', summary: [] }, callItem('tc1', 'f', '{}')]))

      const result = await new OpenAI('gpt-6.2-sol').invoke([{ role: 'user', content: 'a' }])

      expect(result.toolCalls).toEqual([{ id: 'tc1', name: 'f', input: {} }])
    })

    it('sets reasoning from the summary text of the reasoning items, and leaves it out when there is none', async () => {
      mockCreate.mockResolvedValueOnce(reply([reasoningItem('E1', ['First.', 'Second.']), reasoningItem('E2', ['Third.']), messageItem('ok')]))
      mockCreate.mockResolvedValueOnce(reply([reasoningItem('E3'), messageItem('ok')]))
      const llm = new OpenAI('gpt-6.2-sol')

      const summarized = await llm.invoke([{ role: 'user', content: 'a' }])
      const bare = await llm.invoke([{ role: 'user', content: 'b' }])

      expect(summarized.reasoning).toBe('First.\n\nSecond.\n\nThird.')
      expect(bare).not.toHaveProperty('reasoning')
    })

    const stateOf = (enc: string) => ({ openai: { items: [{ type: 'reasoning', summary: [], encrypted_content: enc }] } })

    it('sends the first call\'s items before the text, and each later call\'s items right before its function_call', async () => {
      const assistant: Message = {
        role: 'assistant',
        content: 'Checking.',
        toolCalls: [
          { id: 'tc1', name: 'f', input: { a: 1 }, providerState: stateOf('ENC1') },
          { id: 'tc2', name: 'f', input: { a: 2 } },
          { id: 'tc3', name: 'f', input: { a: 3 }, providerState: stateOf('ENC3') },
        ],
      }

      await new OpenAI('gpt-6.2-sol').invoke([{ role: 'user', content: 'go' }, assistant])

      expect(params().input).toEqual([
        { role: 'user', content: 'go' },
        { type: 'reasoning', summary: [], encrypted_content: 'ENC1' },
        { role: 'assistant', content: 'Checking.' },
        { type: 'function_call', call_id: 'tc1', name: 'f', arguments: '{"a":1}' },
        { type: 'function_call', call_id: 'tc2', name: 'f', arguments: '{"a":2}' },
        { type: 'reasoning', summary: [], encrypted_content: 'ENC3' },
        { type: 'function_call', call_id: 'tc3', name: 'f', arguments: '{"a":3}' },
      ])
    })

    it('ignores other providers\' keys and badly shaped openai state', async () => {
      const calls: ToolCall[] = [
        { id: 'tc1', name: 'f', input: {}, providerState: { gemini: { thoughtSignature: 'c2ln' }, anthropic: { blocks: [] } } },
        { id: 'tc2', name: 'f', input: {}, providerState: { openai: 'nonsense' } },
        { id: 'tc3', name: 'f', input: {}, providerState: { openai: { items: [{ type: 'reasoning', encrypted_content: 42, summary: [] }, { type: 'message' }, null, { type: 'reasoning', encrypted_content: 'OK', summary: [{ type: 'summary_text', text: 'kept' }, { type: 'other' }], extra: 'dropped' }] } } },
      ]

      await new OpenAI('gpt-6.2-sol').invoke([{ role: 'assistant', toolCalls: calls }])

      expect(params().input).toEqual([
        { type: 'function_call', call_id: 'tc1', name: 'f', arguments: '{}' },
        { type: 'function_call', call_id: 'tc2', name: 'f', arguments: '{}' },
        { type: 'reasoning', summary: [{ type: 'summary_text', text: 'kept' }], encrypted_content: 'OK' },
        { type: 'function_call', call_id: 'tc3', name: 'f', arguments: '{}' },
      ])
    })

    it('builds the same request after the messages go through JSON', async () => {
      mockCreate.mockResolvedValueOnce(reply([reasoningItem('ENC1', ['why']), messageItem('Checking.'), callItem('tc1', 'f', '{"a":1}')]))
      const llm = new OpenAI('gpt-6.2-sol')
      const first = await llm.invoke([{ role: 'user', content: 'go' }])
      const history: Message[] = [
        { role: 'user', content: 'go' },
        { role: 'assistant', content: first.text, toolCalls: first.toolCalls },
        { role: 'tool', toolCallId: 'tc1', content: 'done' },
      ]

      await llm.invoke(history)
      await llm.invoke(JSON.parse(JSON.stringify(history)) as Message[])

      const direct = mockCreate.mock.calls[1]?.[0] as Record<string, unknown>
      const roundTrip = mockCreate.mock.calls[2]?.[0] as Record<string, unknown>
      expect(roundTrip.input).toEqual(direct.input)
      expect(direct.input).toEqual([
        { role: 'user', content: 'go' },
        { type: 'reasoning', summary: [{ type: 'summary_text', text: 'why' }], encrypted_content: 'ENC1' },
        { role: 'assistant', content: 'Checking.' },
        { type: 'function_call', call_id: 'tc1', name: 'f', arguments: '{"a":1}' },
        { type: 'function_call_output', call_id: 'tc1', output: 'done' },
      ])
    })

  })

  describe('Error propagation', () => {

    it('propagates network error from SDK', async () => {
      // arrange
      const networkError = new Error('ECONNREFUSED')
      mockCreate.mockRejectedValue(networkError)
      const adapter = new OpenAI('gpt-4o')

      // act / assert
      await expect(adapter.invoke([{ role: 'user', content: 'hi' }])).rejects.toThrow('ECONNREFUSED')
    })

    it('throws when the status is failed — llm.response not emitted', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([], { status: 'failed', error: { code: 'server_error', message: 'boom' } }))
      const adapter = new OpenAI('gpt-4o')
      const observer = { onEvent: vi.fn() }

      // act / assert
      await expect(adapter.invoke([{ role: 'user', content: 'hi' }], {
        telemetry: { observer, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })).rejects.toThrow('OpenAI response failed')
      const eventTypes = observer.onEvent.mock.calls.map((c: unknown[]) => c[1])
      expect(eventTypes).not.toContain('llm.response')
    })

  })

  describe('Generation params', () => {

    it('omits all generation param keys when constructed with no options', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o-mini')

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }])

      // assert
      const callArg = params()
      expect(callArg).not.toHaveProperty('temperature')
      expect(callArg).not.toHaveProperty('max_output_tokens')
      expect(callArg).not.toHaveProperty('top_p')
      expect(callArg).not.toHaveProperty('reasoning')
      expect(callArg).not.toHaveProperty('seed')
    })

    it('forwards temperature when set', async () => {
      await new OpenAI('gpt-4o-mini', { temperature: 0.3 }).invoke([{ role: 'user', content: 'hello' }])

      expect(params()).toMatchObject({ temperature: 0.3 })
    })

    it('forwards maxTokens as max_output_tokens when set', async () => {
      await new OpenAI('gpt-4o-mini', { maxTokens: 512 }).invoke([{ role: 'user', content: 'hello' }])

      expect(params()).toMatchObject({ max_output_tokens: 512 })
      expect(params()).not.toHaveProperty('max_completion_tokens')
      expect(params()).not.toHaveProperty('max_tokens')
      expect(params()).not.toHaveProperty('maxTokens')
    })

    it('forwards topP as top_p when set', async () => {
      await new OpenAI('gpt-4o-mini', { topP: 0.8 }).invoke([{ role: 'user', content: 'hello' }])

      expect(params()).toMatchObject({ top_p: 0.8 })
      expect(params()).not.toHaveProperty('topP')
    })

    it('forwards reasoningEffort as reasoning.effort when set', async () => {
      await new OpenAI('gpt-6.2-sol', { reasoningEffort: 'high' }).invoke([{ role: 'user', content: 'hello' }])

      expect(params().reasoning).toEqual({ effort: 'high' })
      expect(params()).not.toHaveProperty('reasoningEffort')
    })

    it('forwards all params when all are set', async () => {
      await new OpenAI('gpt-4o-mini', { temperature: 0.7, maxTokens: 200, topP: 0.95, reasoningEffort: 'none' }).invoke([{ role: 'user', content: 'hello' }])

      expect(params()).toMatchObject({ temperature: 0.7, max_output_tokens: 200, top_p: 0.95, reasoning: { effort: 'none' } })
    })

    it('emits llm.response event with correct fields when generation params are set', async () => {
      // arrange
      mockCreate.mockResolvedValue(reply([messageItem('reply')], { usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 } }))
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

  describe('"llm.request" emission', () => {

    it('emits "llm.request" with modelId and providerName before responses.create', async () => {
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

  })

  describe('Edge cases', () => {

    it('passes empty messages array to the SDK without modification', async () => {
      await new OpenAI('gpt-4o').invoke([])

      expect(params().input).toEqual([])
    })

  })

  describe('Image input', () => {

    const SUPPORTED = 'image/jpeg, image/png, image/gif, image/webp'
    const unsupportedMessage = (mediaType: string) =>
      `Unsupported image media type "${mediaType}" for OpenAI. Supported: ${SUPPORTED}.`
    const image = (url: string) => ({ type: 'input_image', image_url: url, detail: 'auto' })

    it('maps [text, image] to an input_text part and an input_image part with a base64 data URL', async () => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([
        { role: 'user', content: [{ type: 'text', text: 'Check my work' }, { type: 'image', data: 'iVBORw0KGgo=', mediaType: 'image/png' }] },
      ])

      // assert
      expect(params().input).toEqual([
        {
          role: 'user',
          content: [
            { type: 'input_text', text: 'Check my work' },
            image('data:image/png;base64,iVBORw0KGgo='),
          ],
        },
      ])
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
      expect(mockCreate.mock.calls[0]?.[0].input[0].content).toEqual([
        image('data:image/jpeg;base64,IMG1'),
        { type: 'input_text', text: 'compare' },
        image('data:image/webp;base64,IMG2'),
      ])
    })

    it.each(['image/jpeg', 'image/gif', 'image/webp'])('accepts %s and puts it in the data URL prefix', async (mediaType) => {
      // arrange
      const adapter = new OpenAI('gpt-4o')

      // act
      await adapter.invoke([{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType }] }])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].input[0].content).toEqual([image(`data:${mediaType};base64,AAAA`)])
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
      expect(mockCreate.mock.calls[0]?.[0].input[0].content).toEqual([image('data:image/png;base64,data:image/png;base64,AAA')])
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
      expect(params().input).toEqual([
        { role: 'user', content: [] },
        { role: 'user', content: [{ type: 'input_text', text: 'hi' }] },
        { role: 'user', content: [{ type: 'input_text', text: '' }] },
      ])
    })

  })

})
