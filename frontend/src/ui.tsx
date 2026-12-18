import { useRef, type ReactNode } from 'react'
import { sentimentLabel } from './api'
import { useFilters, useMeta } from './state'

export function Spinner({ label }: { label?: string }) {
  return <span className="spinner" role="status"><span className="spin" aria-hidden />{label && <span>{label}</span>}</span>
}

export function Badge({ tone = 'neutral', children, title }: { tone?: 'neutral' | 'info' | 'warn' | 'good' | 'bad'; children: ReactNode; title?: string }) {
  return <span className={`badge badge-${tone}`} title={title}>{children}</span>
}

// Sentiment is encoded by symbol and text as well as colour, so it reads without colour vision.
export function SentimentChip({ score, label }: { score?: number | null; label?: string | null }) {
  const l = sentimentLabel(score, label)
  const icon = l === 'positive' ? '▲' : l === 'negative' ? '▼' : '●'
  return (
    <span className={`sent sent-${l}`} title={score != null ? `score ${score.toFixed(2)}` : undefined}>
      <span aria-hidden>{icon}</span> {l[0].toUpperCase() + l.slice(1)}
    </span>
  )
}

export function Empty({ title, hint, action }: { title: string; hint?: string; action?: ReactNode }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {hint && <p>{hint}</p>}
      {action}
    </div>
  )
}

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: ReactNode }) {
  return (
    <header className="page-header">
      <div>
        <h1>{title}</h1>
        {subtitle && <p className="muted">{subtitle}</p>}
      </div>
      {actions && <div className="row">{actions}</div>}
    </header>
  )
}

export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: string }) {
  return (
    <div className="stat card">
      <div className="stat-label">{label}</div>
      <div className={`stat-value ${tone ?? ''}`}>{value}</div>
      {sub && <div className="stat-sub muted">{sub}</div>}
    </div>
  )
}

export function ProviderChip({ provider, model, downgraded, reason }: { provider: string; model?: string; downgraded?: boolean; reason?: string | null }) {
  const external = provider === 'claude'
  return (
    <span className="row gap-s">
      <Badge tone={external ? 'info' : 'neutral'} title={model}>{external ? 'Claude' : provider === 'none' ? 'No model' : 'Offline mode'}{model && external ? ` · ${model}` : ''}</Badge>
      {downgraded && <Badge tone="warn" title={reason ?? undefined}>Kept in-house: confidential</Badge>}
    </span>
  )
}

/** Sector multi-select + date range. State is shared (Library, Dashboard, Assistant). */
export function FilterBar() {
  const meta = useMeta()
  const { filters, setSectors, setDates, reset, active } = useFilters()
  const toggle = (s: string) => setSectors(filters.sectors.includes(s) ? filters.sectors.filter((x) => x !== s) : [...filters.sectors, s])
  const from = useRef<HTMLInputElement>(null)
  return (
    <section className="filterbar card" aria-label="Filters">
      <div className="filter-group">
        <span className="filter-title">Sector</span>
        <div className="chips">
          {(meta?.sectors ?? []).map((s) => (
            <button key={s} type="button" className={`chip ${filters.sectors.includes(s) ? 'chip-on' : ''}`} aria-pressed={filters.sectors.includes(s)} onClick={() => toggle(s)}>
              {s}
            </button>
          ))}
        </div>
      </div>
      <div className="filter-group">
        <label className="filter-title" htmlFor="df">Date</label>
        <input id="df" ref={from} type="date" value={filters.dateFrom} min={meta?.date_min ?? undefined} max={filters.dateTo || meta?.date_max || undefined}
          onChange={(e) => setDates(e.target.value, filters.dateTo)} aria-label="From date" />
        <span className="muted">to</span>
        <input type="date" value={filters.dateTo} min={filters.dateFrom || meta?.date_min || undefined} max={meta?.date_max ?? undefined}
          onChange={(e) => setDates(filters.dateFrom, e.target.value)} aria-label="To date" />
      </div>
      {active && <button type="button" className="btn btn-ghost" onClick={reset}>Clear filters</button>}
    </section>
  )
}
