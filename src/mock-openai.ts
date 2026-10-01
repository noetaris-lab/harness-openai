import type { LLM, Message, Tool, LLMResponse, LLMUsageEvent, LLMRequestEvent, LLMErrorEvent } from '@noetaris/harness-types'
import { randomUUID } from 'node:crypto'
import type { ObserverAware, TelemetryContext } from '@noetaris/harness'

const PROVIDER_NAME = 'mock'

/** Thrown by {@link MockOpenAI} when `invoke` is called with no responses queued. */
export class MockOpenAIEmptyQueueError extends Error {
  constructor() {
    super('MockOpenAI has no responses configured — call new MockOpenAI(response) or enqueue(response) before invoke')
    this.name = 'MockOpenAIEmptyQueueError'
  }
}

/** Options for {@link MockOpenAI}. */
export interface MockOpenAIOptions {
  /**
   * Put the `messages` and `tools` passed to `invoke` on `"llm.request"` and the returned
   * response (`output`) on `"llm.response"`, as the real adapter's `captureIO` does. Default: `false`.
   */
  captureIO?: boolean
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
  private readonly captureIO: boolean

  /**
   * @param responses - One or more responses to queue up front.
   * @param options - See {@link MockOpenAIOptions}.
   */
  constructor(responses?: LLMResponse | LLMResponse[], options?: MockOpenAIOptions) {
    this.captureIO = options?.captureIO === true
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
    const tools = options?.tools
    const callId = randomUUID()
    const requestEvent: LLMRequestEvent = {
      modelId: 'mock',
      providerName: PROVIDER_NAME,
      callId,
      ...(this.captureIO ? { messages } : {}),
      ...(this.captureIO && tools !== undefined ? { tools } : {}),
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.request', requestEvent)

    let response: LLMResponse
    let event: LLMUsageEvent
    try {
      // Answer inside the same scope a real adapter gives its provider call.
      const respond = async (): Promise<LLMResponse> => {
        if (this.queue.length === 0) {
          throw new MockOpenAIEmptyQueueError()
        }
        // sticky-last: dequeue only when more than one element remains
        return this.queue.length > 1
          ? (this.queue.shift() as LLMResponse) // as: shift() on non-empty array is always defined; length > 1 is checked above
          : (this.queue[0] as LLMResponse) // as: queue.length === 1 guaranteed by the empty check; index 0 is always defined
      }
      response = tc !== undefined ? await tc.within('llm.request', { callId }, respond) : await respond()

      this.lastMessages = messages

      event = {
        tokens:     { input: 0, output: 0 },
        modelId:    'mock',
        stopReason: response.stopReason,
        providerName: PROVIDER_NAME,
        callId,
        ...(this.captureIO ? { output: response } : {}),
      }
    } catch (error) {
      const errorEvent: LLMErrorEvent = { callId, modelId: requestEvent.modelId, providerName: PROVIDER_NAME, error }
      tc?.observer.onEvent?.(tc.stepContext, 'llm.error', errorEvent)
      throw error
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', event)

    return response
  }
}
