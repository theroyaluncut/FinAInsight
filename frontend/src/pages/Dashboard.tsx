import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, filterParams, fmtDate, qs } from '../api'
import { useFilters } from '../state'
import { Empty, FilterBar, PageHeader, SentimentChip, Spinner, Stat } from '../ui'

// Okabe-Ito colour-blind-safe palette, assigned to sectors in a stable order.
const SECTOR_COLORS: Record<string, string> = {
  Technology: '#0072B2', Healthcare: '#009E73', Financials: '#CC79A7', Energy: '#E69F00', Consumer: '#56B4E9', Industrials: '#D55E00', Unclassified: '#7a7f87',
}

interface Overview {
  kpis: { documents: number; average: number; label: string; positive: number; neutral: number; negative: number }
  by_sector: { sector: string; average: number; documents: number; positive: number; neutral: number; negative: number }[]
  trend: Record<string, number | string>[]
  companies: { company: string; ticker: string | null; sector: string; average: number; documents: number; latest_date: string | null; latest_label: string; latest_score: number; series: number[] }[]
  most_positive: Mover[]
  most_negative: Mover[]
}
interface Mover { id: number; title: string; company: string | null; sector: string | null; score: number; date: string | null; doc_type: string }

const pct = (x: number) => `${Math.round(x * 100)}%`
const signed = (x: number) => `${x > 0 ? '+' : ''}${x.toFixed(2)}`

function heatColor(v: number | undefined): string {
  if (v === undefined) return 'transparent'
  const a = Math.min(1, Math.abs(v) / 0.9)
  return v >= 0 ? `color-mix(in srgb, var(--pos) ${Math.round(a * 85)}%, var(--surface))` : `color-mix(in srgb, var(--neg) ${Math.round(a * 85)}%, var(--surface))`
}

function Heatmap({ trend, sectors }: { trend: Overview['trend']; sectors: string[] }) {
  const weeks = trend.slice(-10)
  return (
    <div className="heat-wrap">
      <table className="heat" aria-label="Average sentiment by sector and week">
        <thead><tr><th /> {weeks.map((w) => <th key={String(w.week)} className="small muted">{fmtDate(String(w.week)).replace(/, \d{4}/, '')}</th>)}</tr></thead>
        <tbody>
          {sectors.map((s) => (
            <tr key={s}>
              <th scope="row" className="sector-name"><span className="dot" style={{ background: SECTOR_COLORS[s] }} aria-hidden />{s}</th>
              {weeks.map((w) => {
                const v = w[s] as number | undefined
                return <td key={String(w.week)} style={{ background: heatColor(v) }} title={v === undefined ? 'no documents' : `${s}, week of ${w.week}: ${signed(v)}`}>{v === undefined ? '' : signed(v)}</td>
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="heat-legend small muted"><span>◀ negative</span><span className="heat-scale" aria-hidden /><span>positive ▶</span></div>
    </div>
  )
}

function Spark({ values }: { values: number[] }) {
  const w = 64, h = 22
  if (values.length < 2) return <span className="muted">—</span>
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${h / 2 - (Math.max(-1, Math.min(1, v)) * (h / 2 - 2))}`).join(' ')
  return <svg width={w} height={h} role="img" aria-label="Sentiment trend"><line x1="0" x2={w} y1={h / 2} y2={h / 2} stroke="var(--border)" /><polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth="1.8" /></svg>
}

function MoverList({ title, items }: { title: string; items: Mover[] }) {
  return (
    <section className="card">
      <h3>{title}</h3>
      {items.length === 0 ? <p className="muted small">None in this selection.</p> : (
        <ul className="movers">{items.map((m) => (
          <li key={m.id}>
            <Link to={`/documents/${m.id}`}>{m.title}</Link>
            <span className="muted small">{m.company ?? m.sector ?? ''} · {fmtDate(m.date)}</span>
            <SentimentChip score={m.score} />
          </li>
        ))}</ul>
      )}
    </section>
  )
}

export default function Dashboard() {
  const { filters } = useFilters()
  const [data, setData] = useState<Overview | null>(null)
  const [err, setErr] = useState('')
  const [lines, setLines] = useState<'all' | 'sector'>('sector')

  const key = JSON.stringify(filters)
  useEffect(() => {
    let live = true
    setData(null); setErr('')
    api<Overview>(`/sentiment/overview${qs(filterParams(filters))}`).then((d) => live && setData(d)).catch((e) => live && setErr(e.message))
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  const sectors = useMemo(() => data?.by_sector.map((s) => s.sector) ?? [], [data])
  const stack = useMemo(() => data?.by_sector.map((s) => ({ sector: s.sector, Negative: Math.round(s.negative * 100), Neutral: Math.round(s.neutral * 100), Positive: Math.round(s.positive * 100), avg: s.average, n: s.documents })) ?? [], [data])

  // Per-sector weeks hold only a few documents, so show a 4-week trailing average to make the trend readable.
  const smooth = useMemo(() => {
    const trend = data?.trend ?? []
    const keys = ['All', ...sectors]
    const hist: Record<string, number[]> = {}
    return trend.map((row) => {
      const out: Record<string, any> = { week: row.week }
      for (const k of keys) {
        const v = (row as any)[k]
        if (typeof v === 'number') { (hist[k] ??= []).push(v); if (hist[k].length > 4) hist[k].shift() }
        out[k] = hist[k]?.length && typeof v === 'number' ? hist[k].reduce((a, b) => a + b, 0) / hist[k].length : null
      }
      return out
    })
  }, [data, sectors])

  return (
    <>
      <PageHeader title="Sentiment dashboard" subtitle="How the tone of research, news and earnings calls is moving across sectors and companies." />
      <FilterBar />
      {err && <div className="form-error" role="alert">{err}</div>}
      {!data && !err && <Spinner label="Crunching sentiment…" />}
      {data && data.kpis.documents === 0 && <Empty title="No documents in this selection" hint="Widen the sector or date filters." />}
      {data && data.kpis.documents > 0 && (
        <>
          <div className="stats">
            <Stat label="Documents" value={data.kpis.documents.toLocaleString()} />
            <Stat label="Average sentiment" value={<SentimentChip score={data.kpis.average} label={data.kpis.label} />} sub={`score ${signed(data.kpis.average)}`} />
            <Stat label="Positive" value={pct(data.kpis.positive)} tone="pos" sub={`${(data.kpis as any).counts.positive} documents`} />
            <Stat label="Negative" value={pct(data.kpis.negative)} tone="neg" sub={`${(data.kpis as any).counts.negative} documents`} />
          </div>

          <div className="grid-2">
            <section className="card">
              <h3>Sector mix</h3>
              <p className="muted small">Share of documents by tone, per sector.</p>
              <ResponsiveContainer width="100%" height={Math.max(180, stack.length * 44)}>
                <BarChart data={stack} layout="vertical" margin={{ left: 12, right: 12 }} stackOffset="expand">
                  <CartesianGrid horizontal={false} stroke="var(--border)" />
                  <XAxis type="number" tickFormatter={(v) => `${Math.round(v * 100)}%`} stroke="var(--muted)" />
                  <YAxis type="category" dataKey="sector" width={90} stroke="var(--muted)" />
                  <Tooltip formatter={(v, n) => [`${v}%`, n]} />
                  <Legend />
                  <Bar dataKey="Negative" stackId="a" fill="var(--neg)" isAnimationActive={false} />
                  <Bar dataKey="Neutral" stackId="a" fill="var(--neu)" isAnimationActive={false} />
                  <Bar dataKey="Positive" stackId="a" fill="var(--pos)" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </section>
            <section className="card">
              <h3>Sector heatmap</h3>
              <p className="muted small">Average sentiment by week (last 10 weeks).</p>
              <Heatmap trend={data.trend} sectors={sectors} />
            </section>
          </div>

          <section className="card">
            <div className="row between"><h3>Weekly trend <span className="muted small">(4-week average)</span></h3>
              <div className="seg" role="group" aria-label="Trend series">
                <button className={lines === 'sector' ? 'on' : ''} onClick={() => setLines('sector')}>By sector</button>
                <button className={lines === 'all' ? 'on' : ''} onClick={() => setLines('all')}>All</button>
              </div></div>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={smooth} margin={{ left: 0, right: 12, top: 8 }}>
                <CartesianGrid stroke="var(--border)" />
                <XAxis dataKey="week" tickFormatter={(d) => fmtDate(d).replace(/, \d{4}/, '')} stroke="var(--muted)" minTickGap={24} />
                <YAxis domain={[-1, 1]} stroke="var(--muted)" tickFormatter={(v) => String(v)} />
                <ReferenceLine y={0} stroke="var(--muted)" strokeDasharray="4 4" />
                <Tooltip formatter={(v) => Number(v).toFixed(2)} labelFormatter={(l) => `Week of ${fmtDate(String(l))}`} />
                <Legend />
                {lines === 'all'
                  ? <Line type="linear" dataKey="All" stroke="var(--accent)" strokeWidth={2.5} dot={false} isAnimationActive={false} />
                  : sectors.map((s) => <Line key={s} type="linear" dataKey={s} stroke={SECTOR_COLORS[s] ?? '#888'} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </section>

          <section className="card">
            <h3>Companies</h3>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Company</th><th>Sector</th><th className="num">Docs</th><th className="num">Avg</th><th>Recent trend</th><th>Latest</th></tr></thead>
                <tbody>
                  {data.companies.map((c) => (
                    <tr key={c.company}>
                      <td><Link to={`/?q=${encodeURIComponent(c.ticker ?? c.company)}`}>{c.company}</Link>{c.ticker && <span className="muted"> · {c.ticker}</span>}</td>
                      <td>{c.sector}</td><td className="num">{c.documents}</td><td className="num">{signed(c.average)}</td>
                      <td><Spark values={c.series} /></td>
                      <td><SentimentChip score={c.latest_score} label={c.latest_label} /> <span className="muted small">{fmtDate(c.latest_date)}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid-2">
            <MoverList title="Most positive documents" items={data.most_positive} />
            <MoverList title="Most negative documents" items={data.most_negative} />
          </div>
        </>
      )}
    </>
  )
}
