import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const post = vi.fn()
vi.mock('../api', async (orig) => ({ ...(await orig<typeof import('../api')>()), post: (...a: unknown[]) => post(...a) }))
const toast = vi.fn()
let role = 'analyst'
vi.mock('../state', () => ({ useAuth: () => ({ user: { role } }), useToast: () => toast }))

import { FeedbackControl } from '../Feedback'

const rec = (over = {}) => ({ id: 1, target_type: 'metric', target_id: 7, thumbs: 1, rating: null, tags: [], comment: null, correction: null, ...over })

describe('FeedbackControl', () => {
  beforeEach(() => { post.mockReset(); toast.mockReset(); role = 'analyst' })

  it('sends a thumbs-up immediately', async () => {
    post.mockResolvedValue(rec())
    const onSaved = vi.fn()
    render(<FeedbackControl targetType="summary" targetId={7} onSaved={onSaved} />)
    fireEvent.click(screen.getByRole('button', { name: 'Helpful' }))
    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(post).toHaveBeenCalledWith('/feedback', expect.objectContaining({ target_type: 'summary', target_id: 7, thumbs: 1 }))
  })

  it('opens the detail panel after a thumbs-down and submits tags', async () => {
    post.mockResolvedValue(rec({ thumbs: -1 }))
    render(<FeedbackControl targetType="summary" targetId={7} />)
    fireEvent.click(screen.getByRole('button', { name: 'Not helpful' }))
    await screen.findByText('What was wrong?')
    fireEvent.click(screen.getByRole('button', { name: 'Wrong number' }))
    fireEvent.click(screen.getByRole('button', { name: /save/i }))
    await waitFor(() => expect(post).toHaveBeenCalledTimes(2))
    expect(post.mock.calls[1][1]).toMatchObject({ thumbs: -1, tags: ['wrong_number'] })
  })

  it('submits a metric correction for analysts', async () => {
    post.mockResolvedValue(rec({ correction: { value: 99, period: null } }))
    render(<FeedbackControl targetType="metric" targetId={7} correction={{ kind: 'metric', value: 50, period: 'Q1 2026' }} />)
    fireEvent.click(screen.getByRole('button', { name: 'Rate / correct' }))
    const input = await screen.findByDisplayValue('50')
    fireEvent.change(input, { target: { value: '99' } })
    fireEvent.click(screen.getByRole('button', { name: /save/i }))
    await waitFor(() => expect(post).toHaveBeenCalled())
    expect(post.mock.calls[0][1].correction).toMatchObject({ value: 99 })
  })

  it('hides the correction editor from the PM role', () => {
    role = 'pm'
    render(<FeedbackControl targetType="metric" targetId={7} correction={{ kind: 'metric', value: 50 }} />)
    fireEvent.click(screen.getByRole('button', { name: 'Details' }))
    expect(screen.queryByDisplayValue('50')).toBeNull()
  })
})
