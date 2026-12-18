import { describe, expect, it } from 'vitest'
import { fmtDate, formatMetric, parseSseChunk, sentimentLabel } from '../api'

describe('parseSseChunk', () => {
  it('parses complete events and keeps the incomplete tail', () => {
    const buf = 'event: progress\ndata: {"stage":"parse"}\n\nevent: done\ndata: {"ok":true}\n\nevent: part\ndata: {"x"'
    const { events, rest } = parseSseChunk(buf)
    expect(events).toEqual([
      { event: 'progress', data: { stage: 'parse' } },
      { event: 'done', data: { ok: true } },
    ])
    expect(rest).toBe('event: part\ndata: {"x"')
  })
  it('defaults the event name and skips malformed JSON', () => {
    const { events } = parseSseChunk('data: {"a":1}\n\ndata: not-json\n\n')
    expect(events).toEqual([{ event: 'message', data: { a: 1 } }])
  })
  it('joins multi-line data', () => {
    const { events } = parseSseChunk('event: t\ndata: {"a":\ndata: 2}\n\n')
    expect(events[0].data).toEqual({ a: 2 })
  })
})

describe('formatMetric', () => {
  it('formats percentages, per-share and money in millions/billions', () => {
    expect(formatMetric(12.34, 'pct')).toBe('12.3%')
    expect(formatMetric(1.234, 'USD')).toBe('$1.23')
    expect(formatMetric(2500, 'USD_M')).toBe('$2.50B')
    expect(formatMetric(-450, 'USD_M')).toMatch(/^-\$450/)
    expect(formatMetric(812.4, 'USD_M')).toMatch(/^\$812\.4M$/)
  })
})

describe('sentimentLabel', () => {
  it('prefers a stored label, otherwise thresholds the score at ±0.45', () => {
    expect(sentimentLabel(0.9, 'negative')).toBe('negative')
    expect(sentimentLabel(0.5)).toBe('positive')
    expect(sentimentLabel(-0.5)).toBe('negative')
    expect(sentimentLabel(0.2)).toBe('neutral')
    expect(sentimentLabel(null)).toBe('neutral')
  })
})

describe('fmtDate', () => {
  it('handles empty values and date-only strings without timezone drift', () => {
    expect(fmtDate(null)).toBe('—')
    expect(fmtDate('2026-03-05')).toContain('5')
  })
})
