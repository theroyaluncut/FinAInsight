import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { renderAnswer } from '../pages/Chat'

describe('renderAnswer', () => {
  it('renders bold text, bullet lists and clickable citations', () => {
    const onCite = vi.fn()
    render(<div>{renderAnswer('**Revenue** rose 12% [1].\n- Margin up [2]\n- Guidance raised', onCite)}</div>)
    expect(screen.getByText('Revenue').tagName).toBe('STRONG')
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: 'Source 2' }))
    expect(onCite).toHaveBeenCalledWith(2)
  })
  it('does not interpret HTML in model output', () => {
    const { container } = render(<div>{renderAnswer('<img src=x onerror=alert(1)> hi', () => {})}</div>)
    expect(container.querySelector('img')).toBeNull()
    expect(container.textContent).toContain('<img')
  })
})
