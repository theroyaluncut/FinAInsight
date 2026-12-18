import { useEffect, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, filterParams, fmtDate, qs } from '../api'
import { useFilters } from '../state'
import { Badge, Empty, FilterBar, PageHeader, Spinner } from '../ui'

type Mode = 'hybrid' | 'keyword' | 'semantic'

export interface SearchHit {
  chunk_id: number; doc_id: number; title: string; company: string | null; ticker: string | null; sector: string | null
  date: string | null; section: string | null; speaker: string | null; analyst: string | null; firm: string | null
  page_start: number | null; page_end: number | null; text: string; score: number; similarity: number | null
  keyword_rank: number | null; semantic_rank: number | null; coverage: number; relevant: boolean
}
interface SearchResult { query: string; mode: Mode; used: string[]; semantic_error: string | null; hits: SearchHit[] }

const MODES: [Mode, string, string][] = [
  ['hybrid', 'Hybrid', 'Keyword and semantic rankings combined'],
  ['keyword', 'Keyword', 'Exact words and names (BM25)'],
  ['semantic', 'Semantic', 'Meaning, even when the wording differs (vector search)'],
]

export function pageLabel(a: number | null, b: number | null): string | null {
  if (a == null) return null
  return b != null && b !== a ? `pp. ${a}–${b}` : `p. ${a}`
}

export function Hit({ h }: { h: SearchHit }) {
  const pages = pageLabel(h.page_start, h.page_end)
  const who = h.speaker ?? (h.analyst ? `${h.analyst}${h.firm ? ` (${h.firm})` : ''}` : null)
  return (
    <li className="card hit">
      <div className="row between">
        <Link to={`/documents/${h.doc_id}`}><strong>{h.title}</strong></Link>
        <span className="row gap-s">
          {h.keyword_rank != null && <Badge title="Rank in the keyword results">keyword #{h.keyword_rank}</Badge>}
          {h.semantic_rank != null && <Badge tone="info" title={h.similarity != null ? `Cosine similarity ${h.similarity}` : undefined}>semantic #{h.semantic_rank}</Badge>}
          {!h.relevant && <Badge tone="warn" title="Weak match: the assistant would not answer from this passage alone">weak match</Badge>}
        </span>
      </div>
      <div className="muted small">{[h.company, fmtDate(h.date), h.section, who, pages].filter(Boolean).join(' · ')}</div>
      <p className="hit-text">{h.text}</p>
    </li>
  )
}

export default function Search() {
  const { filters } = useFilters()
  const [params, setParams] = useSearchParams()
  const q = params.get('q') ?? ''
  const mode = (params.get('mode') as Mode) || 'hybrid'
  const [draft, setDraft] = useState(q)
  const [res, setRes] = useState<SearchResult | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const sectorKey = filters.sectors.join(',')

  useEffect(() => { setDraft(q) }, [q])
  useEffect(() => {
    if (q.trim().length < 2) { setRes(null); return }
    let live = true
    setBusy(true); setErr('')
    api<SearchResult>(`/search${qs({ q, mode, limit: 10, ...filterParams(filters) })}`)
      .then((r) => { if (live) setRes(r) })
      .catch((e) => { if (live) { setErr(e.message); setRes(null) } })
      .finally(() => { if (live) setBusy(false) })
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, mode, sectorKey, filters.dateFrom, filters.dateTo])

  const submit = (e: FormEvent) => { e.preventDefault(); setParams({ q: draft.trim(), mode }) }

  return (
    <>
      <PageHeader title="Search" subtitle="Find the exact passage across transcripts, statements, news and notes." />
      <FilterBar />
      <form className="card row" onSubmit={submit} role="search">
        <input type="search" aria-label="Search query" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="e.g. how fast is the card book growing?" className="grow" />
        <div className="seg" role="radiogroup" aria-label="Search mode">
          {MODES.map(([m, label, hint]) => (
            <button key={m} type="button" role="radio" aria-checked={mode === m} title={hint} className={mode === m ? 'on' : ''} onClick={() => setParams({ q: draft.trim(), mode: m })}>{label}</button>
          ))}
        </div>
        <button className="btn" type="submit" disabled={draft.trim().length < 2}>Search</button>
      </form>
      {busy && <Spinner label="Searching…" />}
      {err && <p className="error" role="alert">{err}</p>}
      {res?.semantic_error && <p className="muted small" role="status">Semantic search was unavailable, so these are keyword results.</p>}
      {res && !busy && (res.hits.length === 0
        ? <Empty title="No passages found" hint="Try different words, or widen the sector and date filters." />
        : <ol className="hits">{res.hits.map((h) => <Hit key={h.chunk_id} h={h} />)}</ol>)}
      {!res && !busy && !err && <Empty title="Search your documents" hint="Hybrid mode finds both exact terms and passages that say the same thing in different words." />}
    </>
  )
}
