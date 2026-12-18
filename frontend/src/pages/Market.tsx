import { useState, type FormEvent } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { useMeta } from '../state'
import { Badge, PageHeader, Spinner } from '../ui'

interface Q { symbol: string; price: number; change: number; change_pct: number; open: number | null; high: number | null; low: number | null; prev_close: number | null; currency: string; as_of: string; source: string; simulated: boolean }
interface F { name: string | null; market_cap_m: number | null; pe_ttm: number | null; eps_ttm: number | null; beta: number | null; week52_high: number | null; week52_low: number | null }

const n = (v: number | null | undefined, d = 2) => (v == null ? '—' : v.toLocaleString(undefined, { maximumFractionDigits: d }))

export default function Market() {
  const meta = useMeta()
  const [sym, setSym] = useState('')
  const [data, setData] = useState<{ q: Q; f: F; h: { date: string; close: number }[] } | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)

  async function lookup(symbol: string) {
    const s = symbol.trim().toUpperCase()
    if (!s) return
    setBusy(true); setErr('')
    try {
      const [q, f, h] = await Promise.all([api<Q>(`/market/${s}/quote`), api<F>(`/market/${s}/fundamentals`), api<{ bars: { date: string; close: number }[] }>(`/market/${s}/history?days=90`)])
      setData({ q, f, h: h.bars }); setSym(s)
    } catch (e: any) { setErr(e.message); setData(null) } finally { setBusy(false) }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); void lookup(sym) }
  const watch = meta?.companies.filter((c) => c.ticker).slice(0, 12) ?? []

  return (
    <>
      <PageHeader title="Market data" subtitle="Live enrichment for any ticker. Fictional companies in the demo corpus use a clearly-labelled simulated feed." />
      <form className="toolbar" onSubmit={submit}>
        <input aria-label="Ticker symbol" placeholder="Ticker, e.g. AAPL or NMBZ" value={sym} onChange={(e) => setSym(e.target.value.toUpperCase())} maxLength={10} />
        <button className="btn btn-primary" disabled={busy || !sym.trim()}>Look up</button>
        {busy && <Spinner />}
      </form>
      {watch.length > 0 && (
        <div className="chips" aria-label="Tickers in your documents">{watch.map((c) => <button key={c.ticker} className="chip" onClick={() => void lookup(c.ticker!)} title={c.company}>{c.ticker}</button>)}</div>
      )}
      {err && <div className="form-error" role="alert">{err}</div>}
      {data && (
        <div className="grid-2 mt">
          <section className="card">
            <div className="row between"><h2>{data.f.name ?? data.q.symbol}</h2><Badge tone={data.q.simulated ? 'warn' : 'good'}>{data.q.simulated ? 'simulated feed' : `live · ${data.q.source}`}</Badge></div>
            <div className="quote big"><span className="price">{data.q.price.toFixed(2)}</span> <span className="muted">{data.q.currency}</span> <span className={data.q.change >= 0 ? 'up' : 'down'}>{data.q.change >= 0 ? '▲' : '▼'} {Math.abs(data.q.change).toFixed(2)} ({Math.abs(data.q.change_pct).toFixed(2)}%)</span></div>
            <p className="muted small">as of {new Date(data.q.as_of).toLocaleString()}</p>
            <dl className="kv">
              <dt>Open</dt><dd>{n(data.q.open)}</dd><dt>Day high / low</dt><dd>{n(data.q.high)} / {n(data.q.low)}</dd><dt>Previous close</dt><dd>{n(data.q.prev_close)}</dd>
              <dt>Market cap ($M)</dt><dd>{n(data.f.market_cap_m, 0)}</dd><dt>P/E (TTM)</dt><dd>{n(data.f.pe_ttm, 1)}</dd><dt>EPS (TTM)</dt><dd>{n(data.f.eps_ttm)}</dd>
              <dt>Beta</dt><dd>{n(data.f.beta)}</dd><dt>52-week range</dt><dd>{n(data.f.week52_low)} – {n(data.f.week52_high)}</dd>
            </dl>
          </section>
          <section className="card">
            <h3>90-day close</h3>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={data.h}><CartesianGrid stroke="var(--border)" /><XAxis dataKey="date" minTickGap={40} stroke="var(--muted)" /><YAxis domain={['auto', 'auto']} stroke="var(--muted)" width={48} />
                <Tooltip formatter={(v) => Number(v).toFixed(2)} /><Line type="monotone" dataKey="close" stroke="var(--accent)" strokeWidth={2} dot={false} isAnimationActive={false} /></LineChart>
            </ResponsiveContainer>
          </section>
        </div>
      )}
    </>
  )
}
