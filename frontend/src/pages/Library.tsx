import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { api, fmtDate, filterParams, qs, type Doc } from '../api'
import { useAuth, useFilters, useMeta, useToast } from '../state'
import { Badge, Empty, FilterBar, PageHeader, SentimentChip, Spinner } from '../ui'

const PAGE = 25
const ACCEPT = '.txt,.md,.html,.htm,.pdf,.csv'

function UploadPanel({ onUploaded }: { onUploaded: () => void }) {
  const meta = useMeta()
  const toast = useToast()
  const nav = useNavigate()
  const input = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [opts, setOpts] = useState({ doc_type: '', sector: '', company: '', ticker: '', published_date: '', classification: 'confidential' })
  const [advanced, setAdvanced] = useState(false)

  const upload = useCallback(async (files: FileList | File[]) => {
    setBusy(true)
    try {
      for (const file of Array.from(files)) {
        const fd = new FormData()
        fd.append('file', file)
        Object.entries(opts).forEach(([k, v]) => v && fd.append(k, v))
        try {
          const r = await api<{ document: Doc; duplicate: boolean }>('/documents', { method: 'POST', body: fd })
          if (r.duplicate) toast('info', `"${file.name}" was already uploaded`)
          else { toast('ok', `Uploaded "${file.name}" — summarising…`); if (files.length === 1) nav(`/documents/${r.document.id}`) }
        } catch (e: any) { toast('error', `${file.name}: ${e.message}`) }
      }
      onUploaded()
    } finally { setBusy(false); if (input.current) input.current.value = '' }
  }, [opts, toast, nav, onUploaded])

  const onDrop = (e: DragEvent) => { e.preventDefault(); setDrag(false); if (e.dataTransfer.files.length) void upload(e.dataTransfer.files) }
  const set = (k: keyof typeof opts) => (e: { target: { value: string } }) => setOpts((o) => ({ ...o, [k]: e.target.value }))

  return (
    <section className="card upload">
      <div
        className={`dropzone ${drag ? 'drag' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={onDrop}
        onClick={() => input.current?.click()} role="button" tabIndex={0} aria-label="Upload documents"
        onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.current?.click() } }}
      >
        {busy ? <Spinner label="Uploading and analysing…" /> : (
          <>
            <strong>Drop earnings transcripts, statements, news or notes here</strong>
            <span className="muted">or click to choose files · TXT, HTML, PDF, CSV, MD · up to 15 MB</span>
          </>
        )}
        <input ref={input} type="file" accept={ACCEPT} multiple hidden onChange={(e) => e.target.files && void upload(e.target.files)} />
      </div>
      <button type="button" className="link-btn" aria-expanded={advanced} onClick={() => setAdvanced((a) => !a)}>
        {advanced ? 'Hide' : 'Set'} document details (optional — detected automatically)
      </button>
      {advanced && (
        <div className="grid-form">
          <label>Type<select value={opts.doc_type} onChange={set('doc_type')}><option value="">Auto-detect</option>{meta?.doc_types.map((t) => <option key={t}>{t}</option>)}</select></label>
          <label>Sector<select value={opts.sector} onChange={set('sector')}><option value="">Auto-detect</option>{meta?.sectors.map((t) => <option key={t}>{t}</option>)}</select></label>
          <label>Company<input value={opts.company} onChange={set('company')} placeholder="Auto-detect" /></label>
          <label>Ticker<input value={opts.ticker} onChange={set('ticker')} placeholder="e.g. AAPL" maxLength={10} /></label>
          <label>Published<input type="date" value={opts.published_date} onChange={set('published_date')} /></label>
          <label>Classification
            <select value={opts.classification} onChange={set('classification')}>{meta?.classifications.map((t) => <option key={t}>{t}</option>)}</select>
          </label>
          <p className="muted small span-all">
            <strong>Confidential</strong> documents are processed by the in-house offline engine only and are never sent to an external AI model.
            Choose <em>synthetic</em> or <em>public</em> to allow Claude to process a document.
          </p>
        </div>
      )}
    </section>
  )
}

export default function Library() {
  const { user } = useAuth()
  const { filters } = useFilters()
  const [items, setItems] = useState<Doc[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(0)
  const [sp] = useSearchParams()
  const [q, setQ] = useState(sp.get('q') ?? '')
  const [type, setType] = useState('')
  const [loading, setLoading] = useState(true)
  const [tick, setTick] = useState(0)
  const meta = useMeta()
  const canUpload = user?.role === 'analyst' || user?.role === 'admin'

  const filterKey = JSON.stringify(filters)
  useEffect(() => { setPage(0) }, [filterKey, q, type])
  useEffect(() => {
    let live = true
    setLoading(true)
    const t = setTimeout(() => {
      api<{ items: Doc[]; total: number }>(`/documents${qs({ ...filterParams(filters), q, doc_type: type ? [type] : undefined, limit: PAGE, offset: page * PAGE })}`)
        .then((r) => { if (live) { setItems(r.items); setTotal(r.total) } })
        .finally(() => live && setLoading(false))
    }, q ? 250 : 0)
    return () => { live = false; clearTimeout(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterKey, q, type, page, tick])

  // Poll while any visible document is still being summarised.
  const pending = items.some((d) => d.summary_status === 'pending' || d.summary_status === 'running')
  useEffect(() => { if (!pending) return; const t = setInterval(() => setTick((x) => x + 1), 2500); return () => clearInterval(t) }, [pending])

  const pages = Math.max(1, Math.ceil(total / PAGE))
  return (
    <>
      <PageHeader title="Document library" subtitle="Everything you can access, filtered by sector and date. Open a document for its AI summary and key metrics." />
      {canUpload && <UploadPanel onUploaded={() => setTick((x) => x + 1)} />}
      <FilterBar />
      <div className="toolbar">
        <input type="search" aria-label="Search documents" placeholder="Search title, company or ticker…" value={q} onChange={(e) => setQ(e.target.value)} />
        <select aria-label="Document type" value={type} onChange={(e) => setType(e.target.value)}>
          <option value="">All types</option>{meta?.doc_types.map((t) => <option key={t}>{t}</option>)}
        </select>
        <span className="muted">{loading ? <Spinner /> : `${total.toLocaleString()} document${total === 1 ? '' : 's'}`}</span>
      </div>
      {!loading && items.length === 0 ? (
        <Empty title="No documents match" hint="Try clearing filters or uploading a document." />
      ) : (
        <div className="card table-wrap">
          <table>
            <thead><tr><th>Title</th><th>Company</th><th>Sector</th><th>Type</th><th>Date</th><th>Sentiment</th><th>Summary</th></tr></thead>
            <tbody>
              {items.map((d) => (
                <tr key={d.id}>
                  <td className="title-cell"><Link to={`/documents/${d.id}`}>{d.title}</Link>{d.classification === 'confidential' && <Badge tone="warn">confidential</Badge>}</td>
                  <td>{d.company ?? '—'}{d.ticker && <span className="muted"> · {d.ticker}</span>}</td>
                  <td>{d.sector ?? '—'}</td>
                  <td>{d.doc_type}</td>
                  <td className="nowrap">{fmtDate(d.published_date)}</td>
                  <td><SentimentChip score={d.sentiment_score} label={d.sentiment_label} /></td>
                  <td>{d.summary_status === 'done' ? <Badge tone="good">ready</Badge> : d.summary_status === 'failed' ? <Badge tone="bad">failed</Badge> : d.summary_status === 'none' ? <Badge>not generated</Badge> : <Spinner label={d.summary_status} />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {pages > 1 && (
        <nav className="pager" aria-label="Pagination">
          <button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>← Previous</button>
          <span className="muted">Page {page + 1} of {pages}</span>
          <button className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next →</button>
        </nav>
      )}
    </>
  )
}
