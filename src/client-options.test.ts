import { describe, it, expect, vi, beforeEach } from 'vitest'

const clientOptions = vi.fn()

vi.mock('openai', () => {
  function MockOpenAISDK(opts: unknown) {
    clientOptions(opts)
    return { responses: { create: vi.fn() } }
  }
  return { default: MockOpenAISDK }
})

import { OpenAI } from './openai.js'

beforeEach(() => {
  clientOptions.mockClear()
})

describe('OpenAI — SDK client options', () => {

  it.each([0, 5])('passes maxRetries %i to the SDK client', (maxRetries) => {
    new OpenAI('gpt-4o', { apiKey: 'k', maxRetries })

    expect(clientOptions).toHaveBeenCalledWith({ apiKey: 'k', maxRetries })
  })

  it('passes no maxRetries when the option is absent, so the SDK default applies', () => {
    new OpenAI('gpt-4o', { apiKey: 'k' })

    expect(clientOptions).toHaveBeenCalledWith({ apiKey: 'k' })
    expect(clientOptions.mock.calls[0]![0]).not.toHaveProperty('maxRetries')
  })

})
