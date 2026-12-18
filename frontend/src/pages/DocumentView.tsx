import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, fmtDate, formatMetric, METRIC_LABELS, post, streamSse, type Doc, type Metric, type Summary } from '../api'
import { FeedbackControl, useMyFeedback } from '../Feedback'
import { useAuth, useToast } from '../state'
import { Badge, Empty, ProviderChip, SentimentChip, Spinner } from '../ui'

const STAGES = [
  ['started', 'Queued'], ['provider', 'Engine selected'], ['summary', 'Summary drafted'], ['metrics', 'Metrics extracted'], ['sentiment', 'Sentiment tagged'], ['done', 'Complete'],
] as const

interface Progress { reached: Set<string>; provider?: { provider: string; model?: string; downgraded?: boolean; reason?: string | null }; detail?: string; partial?: Partial<Summary> }

function sourceRegex(span: string): RegExp | null {
  const words = span.replace(/…$/, '').trim().split(/\s+/).filter(Boolean).slice(0, 40)
  if (words.length < 2) return null
  try { return new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\s+'), 'i') } catch { return null }
}

function SourceText({ text, highlight }: { text: string; highlight: string | null }) {
  const ref = useRef<HTMLElement>(null)
  const parts = useMemo(() => {
    const re = highlight ? sourceRegex(highlight) : null
    const m = re ? re.exec(text) : null
    return m ? [text.slice(0, m.index), m[0], text.slice(m.index + m[0].length)] : null
  }, [text, highlight])
  useEffect(() => { ref.current?.scrollIntoView({ block: 'center', behavior: 'smooth' }) }, [parts])
  if (!parts) return <pre className="source">{text}{highlight && '\n\n(The original wording for this value could not be located in the text.)'}</pre>
  return <pre className="source">{parts[0]}<mark ref={ref}>{parts[1]}</mark>{parts[2]}</pre>
}

function MetricCard({ m, rec, onSaved, onShowSource, canCorrect }: { m: Metric; rec: any; onSaved: (r: any) => void; onShowSource: () => void; canCorrect: boolean }) {
  return (
    <div className={`metric card ${m.corrected ? 'metric-corrected' : ''}`}>
      <div className="metric-top">
        <span className="metric-name">{METRIC_LABELS[m.name] ?? m.name}</span>
        {m.corrected && <Badge tone="info" title={`Model value: ${formatMetric(m.model_value, m.unit)}`}>analyst-corrected</Badge>}
      </div>
      <div className="metric-value">{formatMetric(m.value, m.unit)}</div>
      <div className="muted small">{m.period ?? 'period not stated'}</div>
      {m.source_span ? <button type="button" className="link-btn small" onClick={onShowSource}>Show in source</button> : <span className="muted small">no exact source</span>}
      <FeedbackControl compact targetType="metric" targetId={m.id} record={rec} onSaved={onSaved} correction={canCorrect ? { kind: 'metric', value: m.value, period: m.period, corrected: m.corrected } : undefined} />
    </div>
  )
}

function MarketPanel({ docId, tick }: { docId: number; tick: number }) {
  const [data, setData] = useState<any>(null)
  const [hist, setHist] = useState<{ date: string; close: number }[]>([])
  const [err, setErr] = useState('')
  useEffect(() => {
    let live = true
    api(`/documents/${docId}/enrichment`).then(async (d) => {
      if (!live) return
      setData(d)
      if (d.available) { const h = await api(`/market/${d.ticker}/history?days=60`); if (live) setHist(h.bars) }
    }).catch((e) => live && setErr(e.message))
    return () => { live = false }
  }, [docId, tick])
  if (err) return <p className="muted small">{err}</p>
  if (!data) return <Spinner label="Loading market data" />
  if (!data.available) return <p className="muted small">{data.reason}</p>
  const q = data.quote
  const up = q.change >= 0
  return (
    <div className="market">
      <div className="row between">
        <strong>{data.ticker}</strong>
        <Badge tone={data.simulated ? 'warn' : 'good'} title={data.simulated ? 'No real market for this ticker (synthetic company) or the provider was unreachable' : `Source: ${q.source}`}>{data.simulated ? 'simulated feed' : `live · ${q.source}`}</Badge>
      </div>
      <div className="quote"><span className="price">{q.price.toFixed(2)}</span> <span className={up ? 'up' : 'down'}>{up ? '▲' : '▼'} {Math.abs(q.change_pct).toFixed(2)}%</span></div>
      <div className="muted small">as of {new Date(q.as_of).toLocaleString()}</div>
      {hist.length > 0 && (
        <div className="spark" aria-hidden>
          <ResponsiveContainer width="100%" height={70}>
            <LineChart data={hist}><XAxis dataKey="date" hide /><YAxis hide domain={['auto', 'auto']} /><Tooltip formatter={(v) => Number(v).toFixed(2)} labelFormatter={(l) => String(l)} />
              <Line type="monotone" dataKey="close" stroke="var(--accent)" dot={false} strokeWidth={2} isAnimationActive={false} /></LineChart>
          </ResponsiveContainer>
        </div>
      )}
      <table className="mini">
        <tbody>
          {data.comparisons.map((c: any) => (
            <tr key={c.label} title={c.note}>
              <td>{c.label}</td>
              <td className="num">{c.reported ?? '—'}</td><td className="num">{c.live ?? '—'}</td>
            </tr>
          ))}
        </tbody>
        <thead><tr><th>Reported vs live</th><th className="num">Document</th><th className="num">Live</th></tr></thead>
      </table>
    </div>
  )
}

export default function DocumentView() {
  const { id } = useParams()
  const docId = Number(id)
  const nav = useNavigate()
  const { user } = useAuth()
  const toast = useToast()
  const [doc, setDoc] = useState<Doc | null>(null)
  const [summary, setSummary] = useState<Summary | null>(null)
  const [status, setStatus] = useState<Doc['summary_status']>('none')
  const [progress, setProgress] = useState<Progress>({ reached: new Set() })
  const [tab, setTab] = useState<'summary' | 'source'>('summary')
  const [highlight, setHighlight] = useState<string | null>(null)
  const [error, setError] = useState('')
  const [mtick, setMtick] = useState(0)
  const abort = useRef<AbortController | null>(null)

  const metricIds = useMemo(() => summary?.metrics.map((m) => m.id) ?? [], [summary])
  const metricFb = useMyFeedback('metric', metricIds)
  const sumFb = useMyFeedback('summary', summary ? [summary.id] : [])
  const sentFb = useMyFeedback('sentiment', [docId])

  const canWrite = user?.role === 'analyst' || user?.role === 'admin'

  const loadSummary = useCallback(async () => {
    const r = await api<{ status: Doc['summary_status']; summary: Summary | null; error: string | null }>(`/documents/${docId}/summary`)
    setStatus(r.status); setSummary(r.summary)
    return r.status
  }, [docId])

  const follow = useCallback(() => {
    abort.current?.abort()
    const ac = new AbortController()
    abort.current = ac
    setProgress({ reached: new Set(['started']) })
    streamSse(`/documents/${docId}/events`, { method: 'GET' }, ({ event, data }) => {
      setProgress((p) => {
        const reached = new Set(p.reached).add(event)
        if (event === 'provider') return { ...p, reached, provider: data }
        if (event === 'summary') return { ...p, reached, partial: data.summary }
        if (event === 'stage') return { ...p, reached: new Set([...reached, data.stage]), detail: data.detail ?? p.detail }
        return { ...p, reached }
      })
      if (event === 'done') {
        setSummary(data.summary); setStatus('done'); setMtick((t) => t + 1)
        api<Doc>(`/documents/${docId}`).then(setDoc).catch(() => {})
      }
      if (event === 'error') { setStatus('failed'); toast('error', data.message) }
    }, ac.signal).catch((e) => { if (e.name !== 'AbortError') void loadSummary() })
  }, [docId, loadSummary, toast])

  useEffect(() => {
    let live = true
    setDoc(null); setSummary(null); setError(''); setTab('summary'); setHighlight(null)
    api<Doc>(`/documents/${docId}`).then(async (d) => {
      if (!live) return
      setDoc(d)
      const st = await loadSummary()
      if (live && (st === 'pending' || st === 'running')) follow()
    }).catch((e) => live && setError(e.message))
    return () => { live = false; abort.current?.abort() }
  }, [docId, loadSummary, follow])

  async function regenerate() {
    try {
      await post(`/documents/${docId}/summarize?force=true`)
      setStatus('pending'); setSummary(null); follow()
    } catch (e: any) { toast('error', e.message) }
  }
  async function remove() {
    if (!window.confirm('Delete this document and everything derived from it?')) return
    try { await api(`/documents/${docId}`, { method: 'DELETE' }); toast('ok', 'Document deleted'); nav('/') } catch (e: any) { toast('error', e.message) }
  }

  if (error) return <Empty title="Document not available" hint={error} action={<Link to="/" className="btn">Back to library</Link>} />
  if (!doc) return <Spinner label="Loading document" />

  const running = status === 'pending' || status === 'running'
  const shown = summary ?? (progress.partial as Summary | undefined)

  return (
    <>
      <div className="crumbs"><Link to="/">← Library</Link></div>
      <header className="doc-head">
        <div>
          <h1>{doc.title}</h1>
          <div className="row gap-s wrap">
            <Badge>{doc.doc_type}</Badge>
            {doc.company && <Badge tone="info">{doc.company}{doc.ticker ? ` · ${doc.ticker}` : ''}</Badge>}
            {doc.sector && <Badge>{doc.sector}</Badge>}
            <Badge tone={doc.classification === 'confidential' ? 'warn' : 'neutral'}>{doc.classification}</Badge>
            <span className="muted">{fmtDate(doc.published_date)}</span>
          </div>
        </div>
        <div className="row gap-s">
          {canWrite && <button className="btn" onClick={regenerate} disabled={running}>{running ? 'Working…' : summary ? 'Regenerate' : 'Generate summary'}</button>}
          {canWrite && <button className="btn btn-ghost" onClick={remove}>Delete</button>}
        </div>
      </header>

      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={tab === 'summary'} className={tab === 'summary' ? 'on' : ''} onClick={() => setTab('summary')}>Summary &amp; metrics</button>
        <button role="tab" aria-selected={tab === 'source'} className={tab === 'source' ? 'on' : ''} onClick={() => setTab('source')}>Source text</button>
      </div>

      {tab === 'source' ? (
        <div className="card"><SourceText text={doc.text ?? ''} highlight={highlight} /></div>
      ) : (
        <div className="doc-grid">
          <div className="doc-main">
            {running && (
              <ol className="stepper card" aria-label="Summary progress">
                {STAGES.map(([k, label]) => {
                  const done = progress.reached.has(k) || (k === 'started')
                  return <li key={k} className={done ? 'done' : ''}><span aria-hidden>{done ? '✓' : '○'}</span> {label}</li>
                })}
                {progress.detail && <li className="muted">{progress.detail}</li>}
              </ol>
            )}
            {status === 'failed' && <div className="form-error" role="alert">Summary generation failed. {canWrite && 'Try “Generate summary” again.'}</div>}
            {!shown && !running && status !== 'failed' && (
              <Empty title="No summary yet" hint={canWrite ? 'Generate an AI summary with key metrics.' : 'An analyst has not generated a summary for this document yet.'} />
            )}

            {shown && (
              <>
                <section className="card headline">
                  <div className="row between wrap">
                    <h2>{shown.headline}</h2>
                    {summary && <ProviderChip provider={summary.provider} model={summary.model} downgraded={doc.classification === 'confidential' && summary.provider !== 'claude'} reason="Confidential documents are processed in-house and never sent to an external AI model" />}
                  </div>
                  {!summary && progress.provider && <ProviderChip provider={progress.provider.provider} model={progress.provider.model} downgraded={progress.provider.downgraded} reason={progress.provider.reason} />}
                  {summary && <FeedbackControl targetType="summary" targetId={summary.id} record={sumFb.map[String(summary.id)]} onSaved={sumFb.put} label="Rate this summary" />}
                </section>

                {summary && summary.metrics.length > 0 && (
                  <section aria-labelledby="km">
                    <h3 id="km">Key metrics</h3>
                    <div className="metric-grid">
                      {summary.metrics.map((m) => (
                        <MetricCard key={m.id} m={m} rec={metricFb.map[String(m.id)]} onSaved={(r) => { metricFb.put(r); void loadSummary() }} canCorrect={canWrite}
                          onShowSource={() => { setHighlight(m.source_span); setTab('source') }} />
                      ))}
                    </div>
                  </section>
                )}
                {summary && summary.metrics.length === 0 && <p className="muted">No headline financial metrics were found in this document.</p>}

                <section className="card" aria-labelledby="kp">
                  <h3 id="kp">Key points</h3>
                  <ul className="points">{shown.key_points?.map((p, i) => <li key={i}>{p}</li>)}</ul>
                </section>
                {(shown.risks?.length ?? 0) > 0 && (
                  <section className="card" aria-labelledby="rk"><h3 id="rk">Risks &amp; headwinds</h3><ul className="points">{shown.risks.map((p, i) => <li key={i}>{p}</li>)}</ul></section>
                )}
                {(shown.guidance?.length ?? 0) > 0 && (
                  <section className="card" aria-labelledby="gd"><h3 id="gd">Guidance &amp; outlook</h3><ul className="points">{shown.guidance.map((p, i) => <li key={i}>{p}</li>)}</ul></section>
                )}
              </>
            )}
          </div>

          <aside className="doc-side">
            <section className="card">
              <h3>Sentiment</h3>
              <div className="row between"><SentimentChip score={summary?.sentiment_score ?? doc.sentiment_score} label={summary?.sentiment_label ?? doc.sentiment_label} />
                <span className="muted small">{(summary?.sentiment_score ?? doc.sentiment_score ?? 0).toFixed(2)}</span></div>
              <FeedbackControl compact={false} targetType="sentiment" targetId={doc.id} record={sentFb.map[String(doc.id)]} onSaved={sentFb.put} label="Is this right?"
                correction={{ kind: 'sentiment', label: summary?.sentiment_label ?? doc.sentiment_label ?? 'neutral' }} />
            </section>
            {doc.ticker && <section className="card"><h3>Live market</h3><MarketPanel docId={doc.id} tick={mtick} /></section>}
            {summary && (
              <section className="card small muted">
                <h3>How this was produced</h3>
                <p>Engine: {summary.provider} ({summary.model}), prompt {summary.prompt_version}. Generated {new Date(summary.created_at).toLocaleString()}.</p>
                {summary.provider === 'extractive' && <p>Offline mode copies the most informative sentences and extracts figures with rules. Connect Claude for abstractive summaries.</p>}
              </section>
            )}
          </aside>
        </div>
      )}
    </>
  )
}
