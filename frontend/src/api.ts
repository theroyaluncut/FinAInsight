// Typed API client. Tokens live in sessionStorage (cleared when the tab closes).

export type Role = 'analyst' | 'pm' | 'admin'
export interface User { id: number; email: string; name: string; role: Role; sectors: string[]; is_active: boolean }

export interface Doc {
  id: number; title: string; doc_type: string; sector: string | null; company: string | null; ticker: string | null
  published_date: string | null; classification: string; sentiment_label: string | null; sentiment_score: number | null
  summary_status: 'none' | 'pending' | 'running' | 'done' | 'failed'; source_filename: string | null; created_at: string
  entities: Record<string, any>; text?: string; chunk_count?: number
}
export interface Metric {
  id: number; name: string; value: number; model_value: number; unit: string; period: string | null
  source_span: string | null; corrected: boolean
}
export interface Summary {
  id: number; document_id: number; headline: string; key_points: string[]; risks: string[]; guidance: string[]
  sentiment_label: string; sentiment_score: number; provider: string; model: string; prompt_version: string
  created_at: string; metrics: Metric[]
}
export interface Citation { ref: number; doc_id: number; title: string; company: string | null; date: string | null; section: string | null; snippet: string; speaker?: string | null; page?: string | number | null }
export interface ChatMsg {
  id: number; role: 'user' | 'assistant'; content: string; citations: Citation[]; provider: string | null; model: string | null; created_at: string
}
export interface Filters { sectors: string[]; dateFrom: string; dateTo: string }
export interface FeedbackRecord {
  id: number; target_type: string; target_id: number; thumbs: number | null; rating: number | null; tags: string[]
  comment: string | null; correction: Record<string, any> | null; updated_at: string
}
export type TargetType = 'summary' | 'metric' | 'sentiment' | 'chat_message'

const KEY = 'finainsight.tokens'
interface Tokens { access_token: string; refresh_token: string }

export const tokenStore = {
  get(): Tokens | null {
    try { return JSON.parse(sessionStorage.getItem(KEY) || 'null') } catch { return null }
  },
  set(t: Tokens | null) {
    if (t) sessionStorage.setItem(KEY, JSON.stringify(t)); else sessionStorage.removeItem(KEY)
  },
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) { super(message); this.status = status }
}

let onAuthLost: () => void = () => {}
export function setAuthLostHandler(fn: () => void) { onAuthLost = fn }

let refreshing: Promise<boolean> | null = null
async function refreshTokens(): Promise<boolean> {
  const t = tokenStore.get()
  if (!t) return false
  refreshing ??= (async () => {
    try {
      const r = await fetch('/api/auth/refresh', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ refresh_token: t.refresh_token }),
      })
      if (!r.ok) return false
      const j = await r.json()
      tokenStore.set({ access_token: j.access_token, refresh_token: j.refresh_token })
      return true
    } catch { return false } finally { setTimeout(() => { refreshing = null }, 0) }
  })()
  return refreshing
}

async function errorFrom(r: Response): Promise<ApiError> {
  let msg = r.statusText
  try {
    const j = await r.json()
    msg = typeof j.detail === 'string' ? j.detail : Array.isArray(j.detail) ? j.detail.map((d: any) => d.msg).join('; ') : msg
  } catch { /* non-JSON body */ }
  return new ApiError(r.status, msg || `HTTP ${r.status}`)
}

export async function rawFetch(path: string, init: RequestInit = {}, retry = true): Promise<Response> {
  const headers = new Headers(init.headers)
  const t = tokenStore.get()
  if (t) headers.set('Authorization', `Bearer ${t.access_token}`)
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  const r = await fetch(`/api${path}`, { ...init, headers })
  if (r.status === 401 && retry && t && !path.startsWith('/auth/')) {
    if (await refreshTokens()) return rawFetch(path, init, false)
    tokenStore.set(null)
    onAuthLost()
  }
  return r
}

export async function api<T = any>(path: string, init: RequestInit = {}): Promise<T> {
  const r = await rawFetch(path, init)
  if (!r.ok) throw await errorFrom(r)
  return r.status === 204 ? (undefined as T) : r.json()
}

export const post = <T = any>(path: string, body?: unknown) => api<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) })
export const patch = <T = any>(path: string, body: unknown) => api<T>(path, { method: 'PATCH', body: JSON.stringify(body) })

export function qs(params: Record<string, string | number | boolean | string[] | undefined | null>): string {
  const u = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === '') continue
    if (Array.isArray(v)) v.forEach((x) => u.append(k, x)); else u.set(k, String(v))
  }
  const s = u.toString()
  return s ? `?${s}` : ''
}

export function filterParams(f: Filters) {
  return { sector: f.sectors, date_from: f.dateFrom, date_to: f.dateTo }
}

// ---- server-sent events over fetch (EventSource cannot send an Authorization header) ----
export interface SseEvent { event: string; data: any }

export function parseSseChunk(buffer: string): { events: SseEvent[]; rest: string } {
  const events: SseEvent[] = []
  const parts = buffer.split('\n\n')
  const rest = parts.pop() ?? ''
  for (const block of parts) {
    let event = 'message'
    const data: string[] = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) data.push(line.slice(5).trim())
    }
    if (data.length) {
      try { events.push({ event, data: JSON.parse(data.join('\n')) }) } catch { /* ignore malformed */ }
    }
  }
  return { events, rest }
}

export async function streamSse(path: string, init: RequestInit, onEvent: (e: SseEvent) => void, signal?: AbortSignal): Promise<void> {
  const r = await rawFetch(path, { ...init, signal })
  if (!r.ok || !r.body) throw await errorFrom(r)
  const reader = r.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    const { events, rest } = parseSseChunk(buf)
    buf = rest
    events.forEach(onEvent)
  }
  if (buf.trim()) parseSseChunk(buf + '\n\n').events.forEach(onEvent)
}

// ---- formatting helpers ----
export const METRIC_LABELS: Record<string, string> = {
  revenue: 'Revenue', net_income: 'Net income', eps: 'Diluted EPS', gross_margin: 'Gross margin',
  operating_margin: 'Operating margin', revenue_growth_yoy: 'Revenue growth (YoY)', free_cash_flow: 'Free cash flow',
  guidance_revenue_low: 'Guided revenue (low)', guidance_revenue_high: 'Guided revenue (high)',
}

export function formatMetric(value: number, unit: string): string {
  if (unit === 'pct') return `${value.toFixed(1)}%`
  if (unit === 'USD') return `$${value.toFixed(2)}`
  const abs = Math.abs(value)
  if (abs >= 1000) return `${value < 0 ? '-' : ''}$${(abs / 1000).toFixed(2)}B`
  return `${value < 0 ? '-' : ''}$${abs.toLocaleString(undefined, { maximumFractionDigits: 1, minimumFractionDigits: 1 })}M`
}

export function sentimentLabel(score: number | null | undefined, label?: string | null): 'positive' | 'neutral' | 'negative' {
  if (label === 'positive' || label === 'negative' || label === 'neutral') return label
  if (score == null) return 'neutral'
  return score > 0.45 ? 'positive' : score < -0.45 ? 'negative' : 'neutral'
}

export function fmtDate(d: string | null | undefined): string {
  if (!d) return '—'
  const dt = new Date(d.length === 10 ? `${d}T00:00:00` : d)
  return dt.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
}
