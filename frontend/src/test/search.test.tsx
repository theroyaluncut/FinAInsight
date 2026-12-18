import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { Hit, pageLabel, type SearchHit } from '../pages/Search'

const hit: SearchHit = {
  chunk_id: 1, doc_id: 7, title: 'HDFC Bank Q1 FY27 call', company: 'HDFC Bank', ticker: null, sector: 'Financials', date: '2026-07-18',
  section: 'Q&A', speaker: 'Srinivasan Vaidyanathan', analyst: 'Kunal Shah', firm: 'Citigroup', page_start: 6, page_end: 7,
  text: 'Growth on cards is 2.3%.', score: 0.9, similarity: 0.61, keyword_rank: 2, semantic_rank: 1, coverage: 1, relevant: true,
}

describe('search results', () => {
  it('formats page ranges', () => {
    expect(pageLabel(6, 6)).toBe('p. 6')
    expect(pageLabel(6, 7)).toBe('pp. 6–7')
    expect(pageLabel(null, null)).toBeNull()
  })
  it('shows the speaker, pages and both rank badges', () => {
    render(<MemoryRouter><ul><Hit h={hit} /></ul></MemoryRouter>)
    expect(screen.getByText(/Srinivasan Vaidyanathan/)).toBeInTheDocument()
    expect(screen.getByText(/pp\. 6–7/)).toBeInTheDocument()
    expect(screen.getByText('keyword #2')).toBeInTheDocument()
    expect(screen.getByText('semantic #1')).toBeInTheDocument()
    expect(screen.queryByText('weak match')).toBeNull()
  })
  it('flags weak matches', () => {
    render(<MemoryRouter><ul><Hit h={{ ...hit, relevant: false, keyword_rank: null }} /></ul></MemoryRouter>)
    expect(screen.getByText('weak match')).toBeInTheDocument()
    expect(screen.queryByText(/keyword #/)).toBeNull()
  })
})
