import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, patch, post, qs, type Role, type User } from '../api'
import { TAG_LABELS } from '../Feedback'
import { useMeta, useToast } from '../state'
import { Badge, Empty, PageHeader, Spinner, Stat } from '../ui'

type Tab = 'feedback' | 'users' | 'audit'

// ----------------------------------------------------------------- users ---
function Users() {
  const meta = useMeta()
  const toast = useToast()
  const [users, setUsers] = useState<User[]>([])
  const [form, setForm] = useState({ email: '', name: '', password: '', role: 'analyst' as Role, sectors: [] as string[] })
  const load = useCallback(() => api<User[]>('/admin/users').then(setUsers), [])
  useEffect(() => { void load() }, [load])

  async function create(e: FormEvent) {
    e.preventDefault()
    try { await post('/admin/users', form); toast('ok', 'User created'); setForm({ email: '', name: '', password: '', role: 'analyst', sectors: [] }); await load() } catch (err: any) { toast('error', err.message) }
  }
  async function update(u: User, body: Record<string, unknown>) {
    try { await patch(`/admin/users/${u.id}`, body); await load() } catch (err: any) { toast('error', err.message) }
  }
  const toggleSector = (s: string) => setForm((f) => ({ ...f, sectors: f.sectors.includes(s) ? f.sectors.filter((x) => x !== s) : [...f.sectors, s] }))

  return (
    <>
      <div className="card table-wrap">
        <table>
          <thead><tr><th>User</th><th>Role</th><th>Sector access</th><th>Status</th></tr></thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id}>
                <td>{u.name}<div className="muted small">{u.email}</div></td>
                <td><select aria-label={`Role for ${u.email}`} value={u.role} onChange={(e) => void update(u, { role: e.target.value })}>{['analyst', 'pm', 'admin'].map((r) => <option key={r}>{r}</option>)}</select></td>
                <td>{u.role === 'admin' || u.sectors.length === 0 ? <span className="muted">All sectors</span> : u.sectors.join(', ')}</td>
                <td><button className="btn btn-ghost" onClick={() => void update(u, { is_active: !u.is_active })}>{u.is_active ? <Badge tone="good">active</Badge> : <Badge tone="bad">disabled</Badge>}</button></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <form className="card grid-form" onSubmit={create}>
        <h3 className="span-all">Add a user</h3>
        <label>Name<input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>
        <label>Email<input required type="email" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
        <label>Temporary password<input required type="password" minLength={10} autoComplete="new-password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
        <label>Role<select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as Role })}><option>analyst</option><option>pm</option><option>admin</option></select></label>
        <div className="span-all"><span className="filter-title">Sector access (none selected = all)</span>
          <div className="chips">{meta?.sectors.map((s) => <button type="button" key={s} className={`chip ${form.sectors.includes(s) ? 'chip-on' : ''}`} aria-pressed={form.sectors.includes(s)} onClick={() => toggleSector(s)}>{s}</button>)}</div></div>
        <button className="btn btn-primary">Create user</button>
      </form>
    </>
  )
}

// ----------------------------------------------------------------- audit ---
function Audit() {
  const [rows, setRows] = useState<any[] | null>(null)
  const [action, setAction] = useState('')
  useEffect(() => { api(`/admin/audit${qs({ action, limit: 200 })}`).then(setRows) }, [action])
  return (
    <>
      <div className="toolbar">
        <select aria-label="Action filter" value={action} onChange={(e) => setAction(e.target.value)}>
          <option value="">All actions</option>{['auth', 'document', 'llm', 'chat', 'feedback', 'metric', 'user'].map((a) => <option key={a} value={a}>{a}.*</option>)}
        </select>
        <span className="muted small">Metadata only — document text and chat content are never written to the audit log.</span>
      </div>
      {!rows ? <Spinner /> : (
        <div className="card table-wrap"><table>
          <thead><tr><th>When</th><th>User</th><th>Action</th><th>Resource</th><th>Detail</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r.id}><td className="nowrap">{new Date(r.at).toLocaleString()}</td><td>{r.user ?? '—'}</td><td><code>{r.action}</code></td><td>{r.resource ?? ''}</td><td className="small muted">{Object.entries(r.detail ?? {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(' ')}</td></tr>)}</tbody>
        </table></div>
      )}
    </>
  )
}

// -------------------------------------------------------------- feedback ---
const ratePct = (v: number | null | undefined) => (v == null ? '—' : `${Math.round(v * 100)}%`)

function FeedbackInbox() {
  const meta = useMeta()
  const toast = useToast()
  const [stats, setStats] = useState<any>(null)
  const [inbox, setInbox] = useState<{ total: number; items: any[] } | null>(null)
  const [f, setF] = useState({ target_type: '', sector: '', tag: '', thumbs: '', model: '' })
  const [page, setPage] = useState(0)

  useEffect(() => { api('/admin/feedback/stats').then(setStats) }, [])
  useEffect(() => { setPage(0) }, [f])
  useEffect(() => {
    api(`/admin/feedback${qs({ ...f, limit: 20, offset: page * 20 })}`).then(setInbox)
  }, [f, page])

  async function exportCases() {
    try {
      const j = await api('/admin/feedback/export')
      const url = URL.createObjectURL(new Blob([JSON.stringify(j, null, 2)], { type: 'application/json' }))
      const a = Object.assign(document.createElement('a'), { href: url, download: `feedback_gold_cases_${new Date().toISOString().slice(0, 10)}.json` })
      a.click(); URL.revokeObjectURL(url)
      toast('ok', `Exported ${j.count} gold case(s) for eval/run_eval.py`)
    } catch (e: any) { toast('error', e.message) }
  }
  if (!stats) return <Spinner label="Loading feedback" />
  const o = stats.overall
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF((x) => ({ ...x, [k]: e.target.value }))
  const byTarget = Object.entries(stats.by_target).map(([k, v]: [string, any]) => ({ name: k.replace('_', ' '), rate: v.positive_rate == null ? 0 : Math.round(v.positive_rate * 100), votes: v.votes }))
  const tags = stats.top_tags.map((t: any) => ({ name: TAG_LABELS[t.tag] ?? t.tag, count: t.count }))
  const weekly = stats.weekly.map((w: any) => ({ week: w.week.slice(5), rate: w.positive_rate == null ? null : Math.round(w.positive_rate * 100), n: w.n }))
  const models = Object.keys(stats.by_model)

  if (o.n === 0) return <Empty title="No feedback yet" hint="Thumbs, ratings, tags and corrections that users leave on summaries, metrics, sentiment tags and chat answers will appear here." />
  return (
    <>
      <div className="stats">
        <Stat label="Feedback items" value={o.n} sub={`${o.with_comment} with comments`} />
        <Stat label="Positive rate" value={ratePct(o.positive_rate)} tone="pos" sub={`${o.votes} thumbs votes`} />
        <Stat label="Average rating" value={o.avg_rating ?? '—'} sub="out of 5" />
        <Stat label="Analyst corrections" value={o.corrections} sub="override model values" />
      </div>
      <div className="grid-2">
        <section className="card"><h3>Positive rate by week</h3>
          <ResponsiveContainer width="100%" height={220}><LineChart data={weekly}><CartesianGrid stroke="var(--border)" /><XAxis dataKey="week" stroke="var(--muted)" /><YAxis domain={[0, 100]} unit="%" stroke="var(--muted)" width={44} />
            <Tooltip formatter={(v) => `${v}%`} /><Line dataKey="rate" stroke="var(--accent)" strokeWidth={2.5} connectNulls isAnimationActive={false} /></LineChart></ResponsiveContainer></section>
        <section className="card"><h3>Positive rate by output type</h3>
          <ResponsiveContainer width="100%" height={220}><BarChart data={byTarget} layout="vertical"><CartesianGrid horizontal={false} stroke="var(--border)" /><XAxis type="number" domain={[0, 100]} unit="%" stroke="var(--muted)" /><YAxis type="category" dataKey="name" width={96} stroke="var(--muted)" />
            <Tooltip formatter={(v, _n, p: any) => [`${v}% (${p.payload.votes} votes)`, 'positive']} /><Bar dataKey="rate" fill="var(--accent)" isAnimationActive={false} /></BarChart></ResponsiveContainer></section>
      </div>
      {tags.length > 0 && (
        <section className="card"><h3>What users say is wrong</h3>
          <ResponsiveContainer width="100%" height={Math.max(120, tags.length * 34)}><BarChart data={tags} layout="vertical"><CartesianGrid horizontal={false} stroke="var(--border)" /><XAxis type="number" allowDecimals={false} stroke="var(--muted)" /><YAxis type="category" dataKey="name" width={130} stroke="var(--muted)" />
            <Tooltip /><Bar dataKey="count" fill="var(--neg)" isAnimationActive={false} /></BarChart></ResponsiveContainer></section>
      )}

      <div className="toolbar">
        <select aria-label="Output type" value={f.target_type} onChange={set('target_type')}><option value="">All outputs</option>{['summary', 'metric', 'sentiment', 'chat_message'].map((t) => <option key={t} value={t}>{t.replace('_', ' ')}</option>)}</select>
        <select aria-label="Sector" value={f.sector} onChange={set('sector')}><option value="">All sectors</option>{meta?.sectors.map((s) => <option key={s}>{s}</option>)}</select>
        <select aria-label="Issue tag" value={f.tag} onChange={set('tag')}><option value="">All tags</option>{Object.entries(TAG_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        <select aria-label="Vote" value={f.thumbs} onChange={set('thumbs')}><option value="">Any vote</option><option value="1">👍 helpful</option><option value="-1">👎 not helpful</option></select>
        <select aria-label="Model" value={f.model} onChange={set('model')}><option value="">All models</option>{models.map((m) => <option key={m} value={m.split(':')[1]}>{m}</option>)}</select>
        <span className="grow" />
        <button className="btn" onClick={() => void exportCases()}>Export gold cases</button>
      </div>
      {!inbox ? <Spinner /> : inbox.items.length === 0 ? <Empty title="No feedback matches these filters" /> : (
        <div className="card table-wrap"><table>
          <thead><tr><th>When</th><th>User</th><th>Output</th><th>Vote</th><th>Issues &amp; comment</th><th>Correction</th><th>Produced by</th></tr></thead>
          <tbody>{inbox.items.map((r) => (
            <tr key={r.id}>
              <td className="nowrap">{new Date(r.created_at).toLocaleDateString()}</td><td className="small">{r.user}</td>
              <td>{r.target_type.replace('_', ' ')}{r.document_id && <div className="small"><Link to={`/documents/${r.document_id}`}>{r.document_title ?? `document ${r.document_id}`}</Link></div>}</td>
              <td>{r.thumbs === 1 ? '👍' : r.thumbs === -1 ? '👎' : '—'}{r.rating ? ` ${r.rating}★` : ''}</td>
              <td>{r.tags.map((t: string) => <Badge key={t} tone="warn">{TAG_LABELS[t] ?? t}</Badge>)} {r.comment && <div className="small">“{r.comment}”</div>}</td>
              <td className="small">{r.correction ? Object.entries(r.correction).filter(([, v]) => v != null).map(([k, v]) => `${k}: ${v}`).join(', ') : '—'}</td>
              <td className="small muted">{r.provider}{r.model ? ` · ${r.model}` : ''}{r.prompt_version ? ` · ${r.prompt_version}` : ''}</td>
            </tr>))}</tbody>
        </table></div>
      )}
      {inbox && inbox.total > 20 && (
        <nav className="pager"><button className="btn" disabled={page === 0} onClick={() => setPage(page - 1)}>← Previous</button><span className="muted">Page {page + 1} of {Math.ceil(inbox.total / 20)}</span>
          <button className="btn" disabled={(page + 1) * 20 >= inbox.total} onClick={() => setPage(page + 1)}>Next →</button></nav>
      )}
    </>
  )
}

export default function Admin() {
  const [tab, setTab] = useState<Tab>('feedback')
  return (
    <>
      <PageHeader title="Administration" subtitle="Output quality, access control and the audit trail." />
      <div className="tabs" role="tablist">
        {(['feedback', 'users', 'audit'] as Tab[]).map((t) => <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>{t === 'feedback' ? 'Feedback inbox' : t === 'users' ? 'Users & access' : 'Audit log'}</button>)}
      </div>
      {tab === 'feedback' ? <FeedbackInbox /> : tab === 'users' ? <Users /> : <Audit />}
    </>
  )
}
