import type { LLM, Message, Tool, LLMResponse, LLMUsageEvent, LLMRequestEvent } from '@noetaris/harness-types'
import { randomUUID } from 'node:crypto'
import type { ObserverAware, TelemetryContext } from '@noetaris/harness'

/** Thrown by {@link MockOpenAI} when `invoke` is called with no responses queued. */
export class MockOpenAIEmptyQueueError extends Error {
  constructor() {
    super('MockOpenAI has no responses configured — call new MockOpenAI(response) or enqueue(response) before invoke')
    this.name = 'MockOpenAIEmptyQueueError'
  }
}

/**
 * In-memory test double for {@link OpenAI}.
 *
 * Same queue-and-sticky-last behaviour as {@link MockClaude}.
 * `lastMessages` is populated after each `invoke()` call.
 *
 * @example
 * ```ts
 * const llm = new MockOpenAI({ text: 'hi', toolCalls: [], stopReason: 'end' })
 * ```
 */
export class MockOpenAI implements LLM, ObserverAware {
  /** The message list from the most recent `invoke()` call. */
  lastMessages: Message[] = []

  private queue: LLMResponse[] = []

  /**
   * @param responses - One or more responses to queue up front.
   */
  constructor(responses?: LLMResponse | LLMResponse[]) {
    if (responses !== undefined) {
      this.enqueue(responses)
    }
  }

  /** Add one or more responses to the end of the queue. */
  enqueue(response: LLMResponse | LLMResponse[]): void {
    const items = Array.isArray(response) ? response : [response]
    this.queue.push(...items)
  }

  withTelemetry(tc: TelemetryContext): LLM {
    return { invoke: (messages, options) => this.invoke(messages, { ...options, telemetry: tc }) }
  }

  async invoke(messages: Message[], options?: { tools?: Tool[]; telemetry?: TelemetryContext }): Promise<LLMResponse> {
    const tc = options?.telemetry
    const callId = randomUUID()
    const requestEvent: LLMRequestEvent = { modelId: 'mock', providerName: 'mock', callId }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.request', requestEvent)

    if (this.queue.length === 0) {
      throw new MockOpenAIEmptyQueueError()
    }

    // sticky-last: dequeue only when more than one element remains
    const response: LLMResponse = this.queue.length > 1
      ? (this.queue.shift() as LLMResponse) // as: shift() on non-empty array is always defined; length > 1 is checked above
      : (this.queue[0] as LLMResponse) // as: queue.length === 1 guaranteed by the empty check; index 0 is always defined

    this.lastMessages = messages

    const event: LLMUsageEvent = {
      tokens:     { input: 0, output: 0 },
      modelId:    'mock',
      stopReason: response.stopReason,
      providerName: 'mock',
      callId,
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', event)

    return response
  }
}
