import { expect, it, vi } from 'vitest'

it('scopes history to a stable workspace and propagates validation failures', async () => {
  vi.stubGlobal('localStorage', {})
  const fetcher = vi.fn()
    .mockResolvedValueOnce(Response.json({ predictions: [] }))
    .mockResolvedValueOnce(Response.json({ detail: [{loc: ['applicant', 'Age'], msg: 'required'}] }, { status: 422 }))
  vi.stubGlobal('fetch', fetcher)
  try {
    const { api } = await import('../src/api')
    await api('predictions')
    await expect(api('predict', {})).rejects.toThrow('Age required')
    const [read, write] = fetcher.mock.calls
    expect(read[0]).toBe('/v2/predictions')
    expect(write[1].method).toBe('POST')
    expect(read[1].headers['X-Workspace']).toHaveLength(36)
    expect(write[1].headers['X-Workspace']).toBe(read[1].headers['X-Workspace'])
  } finally {
    vi.unstubAllGlobals()
  }
})
