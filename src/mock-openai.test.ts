import { describe, it, expect, vi } from 'vitest'
import { MockOpenAI, MockOpenAIEmptyQueueError } from './mock-openai.js'
import type { LLMResponse, Message } from '@noetaris/harness-types'
import type { StepContext } from '@noetaris/harness'

// A TelemetryContext `within` with no observer scope: runs fn directly.
const passthroughWithin = <T>(_type: string, _payload: unknown, fn: () => Promise<T>): Promise<T> => fn()

describe('MockOpenAI', () => {

  describe('Group 1: Queue — single response (sticky last)', () => {

    it('returns the same response on every call when constructed with a single response', async () => {
      // arrange
      const response: LLMResponse = { text: 'hello', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI(response)

      // act
      const r1 = await mock.invoke([])
      const r2 = await mock.invoke([])
      const r3 = await mock.invoke([])

      // assert
      expect(r1).toEqual(response)
      expect(r2).toEqual(response)
      expect(r3).toEqual(response)
    })

  })

  describe('Group 2: Queue — multi-response FIFO with sticky last', () => {

    it('returns responses in FIFO order when constructed with three responses', async () => {
      // arrange
      const r1: LLMResponse = { text: 'one', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r2: LLMResponse = { text: 'two', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r3: LLMResponse = { text: 'three', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI([r1, r2, r3])

      // act
      const a = await mock.invoke([])
      const b = await mock.invoke([])
      const c = await mock.invoke([])

      // assert
      expect(a).toEqual(r1)
      expect(b).toEqual(r2)
      expect(c).toEqual(r3)
    })

    it('last response is sticky after all preceding responses are consumed', async () => {
      // arrange
      const r1: LLMResponse = { text: 'one', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r2: LLMResponse = { text: 'two', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r3: LLMResponse = { text: 'three', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI([r1, r2, r3])
      await mock.invoke([])
      await mock.invoke([])
      await mock.invoke([])

      // act
      const d = await mock.invoke([])

      // assert
      expect(d).toEqual(r3)
    })

    it('calls beyond queue size all return the last response', async () => {
      // arrange
      const r1: LLMResponse = { text: 'one', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r2: LLMResponse = { text: 'two', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI([r1, r2])

      // act
      const a = await mock.invoke([])
      const b = await mock.invoke([])
      const c = await mock.invoke([])
      const d = await mock.invoke([])

      // assert
      expect(a).toEqual(r1)
      expect(b).toEqual(r2)
      expect(c).toEqual(r2)
      expect(d).toEqual(r2)
    })

  })

  describe('Group 3: enqueue — appending responses after construction', () => {

    it('returns enqueued response after starting with an empty queue', async () => {
      // arrange
      const response: LLMResponse = { text: 'added', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI()
      mock.enqueue(response)

      // act
      const result = await mock.invoke([])

      // assert
      expect(result).toEqual(response)
    })

    it('returns all responses in order when enqueue is called after construction', async () => {
      // arrange
      const r1: LLMResponse = { text: 'one', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r2: LLMResponse = { text: 'two', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const r3: LLMResponse = { text: 'three', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI([r1])
      mock.enqueue([r2, r3])

      // act
      const a = await mock.invoke([])
      const b = await mock.invoke([])
      const c = await mock.invoke([])

      // assert
      expect(a).toEqual(r1)
      expect(b).toEqual(r2)
      expect(c).toEqual(r3)
    })

  })

  // Group 4 (Observer integration) moved to telemetry.test.ts.

  describe('Group 5: lastMessages tracking', () => {

    it('lastMessages reflects the messages array from the most recent invoke', async () => {
      // arrange
      const mock = new MockOpenAI({ text: 'hi', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
      const msgs: Message[] = [{ role: 'user', content: 'hello' }]

      // act
      await mock.invoke(msgs)

      // assert
      expect(mock.lastMessages).toEqual(msgs)
    })

  })

  describe('Group 6: Error — empty queue', () => {

    it('throws MockOpenAIEmptyQueueError when queue is empty at invoke time', async () => {
      // arrange
      const mock = new MockOpenAI()

      // act
      const p = mock.invoke([])

      // assert
      await expect(p).rejects.toThrow(MockOpenAIEmptyQueueError)
    })

  })

  describe('Group 8: "llm.request" emission', () => {

    const stepCtx: StepContext = { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }

    it('"llm.request" payload has modelId/providerName; "llm.response" excludes output', async () => {
      // arrange
      const response: LLMResponse = { text: 'hi', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const adapter = new MockOpenAI(response)
      const mockObserver = { onEvent: vi.fn() }

      // act
      await adapter.invoke([], { telemetry: { observer: mockObserver, stepContext: stepCtx, within: passthroughWithin } })

      // assert
      expect(mockObserver.onEvent.mock.calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
      expect(mockObserver.onEvent.mock.calls[0]?.[2]).toMatchObject({ modelId: 'mock', providerName: 'mock' })
      expect(mockObserver.onEvent.mock.calls[1]?.[2]).not.toHaveProperty('output')
    })

    it('emits "llm.request" before MockOpenAIEmptyQueueError throw and does not emit "llm.response"', async () => {
      // arrange
      const adapter = new MockOpenAI()
      const mockObserver = { onEvent: vi.fn() }

      // act
      await expect(adapter.invoke([], { telemetry: { observer: mockObserver, stepContext: stepCtx, within: passthroughWithin } })).rejects.toThrow(MockOpenAIEmptyQueueError)

      // assert
      expect(mockObserver.onEvent).toHaveBeenCalledTimes(1)
      expect(mockObserver.onEvent.mock.calls[0]?.[1]).toBe('llm.request')
    })

  })

  describe('Group 7: Edge cases', () => {

    it('enqueue with a single non-array LLMResponse treats it as a one-element queue', async () => {
      // arrange
      const mock = new MockOpenAI()
      const response: LLMResponse = { text: 'single', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      mock.enqueue(response)

      // act
      const result = await mock.invoke([])

      // assert
      expect(result).toEqual(response)
    })

    it('returns configured response and sets lastMessages to empty array when invoked with empty messages', async () => {
      // arrange
      const response: LLMResponse = { text: 'hi', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } }
      const mock = new MockOpenAI(response)

      // act
      const result = await mock.invoke([])

      // assert
      expect(result).toEqual(response)
      expect(mock.lastMessages).toEqual([])
    })

  })

})
