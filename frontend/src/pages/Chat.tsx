import { Fragment, useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { api, post, streamSse, type ChatMsg, type Citation } from '../api'
import { FeedbackControl, useMyFeedback } from '../Feedback'
import { useFilters, useToast } from '../state'
import { FilterBar, PageHeader, ProviderChip, Spinner } from '../ui'

interface Session { id: number; title: string; created_at: string }
interface LiveMsg extends Omit<ChatMsg, 'id'> { id?: number; used?: number[]; declined?: boolean; downgraded?: boolean; reason?: string | null; streaming?: boolean }

const STARTERS = [
  'What were the most important takeaways from the latest earnings calls?',
  'Which companies lowered their outlook and why?',
  'Compare revenue growth and operating margin across the companies in my filters.',
  'What risks do management teams keep mentioning?',
]

/** Minimal, safe formatter: **bold**, "- " bullets and [n] citation chips. No raw HTML is ever injected. */
export function renderAnswer(text: string, onCite: (n: number) => void): ReactNode {
  const inline = (s: string, keyBase: string): ReactNode[] =>
    s.split(/(\*\*[^*]+\*\*|\[\d{1,2}\])/g).filter(Boolean).map((part, i) => {
      const k = `${keyBase}-${i}`
      if (/^\*\*[^*]+\*\*$/.test(part)) return <strong key={k}>{part.slice(2, -2)}</strong>
      const m = /^\[(\d{1,2})\]$/.exec(part)
      if (m) return <button key={k} type="button" className="cite" onClick={() => onCite(Number(m[1]))} aria-label={`Source ${m[1]}`}>{m[1]}</button>
      return <Fragment key={k}>{part}</Fragment>
    })
  const blocks: ReactNode[] = []
  let list: string[] = []
  const flush = () => { if (list.length) { const items = list; blocks.push(<ul key={`u${blocks.length}`}>{items.map((l, i) => <li key={i}>{inline(l, `l${blocks.length}-${i}`)}</li>)}</ul>); list = [] } }
  text.split('\n').forEach((line, i) => {
    const b = /^\s*[-*•]\s+(.*)$/.exec(line)
    if (b) { list.push(b[1]); return }
    flush()
    if (line.trim()) blocks.push(<p key={`p${i}`}>{inline(line, `p${i}`)}</p>)
  })
  flush()
  return blocks
}

function Sources({ cites, used, open, onOpen }: { cites: Citation[]; used: number[]; open: number | null; onOpen: (n: number | null) => void }) {
  if (!cites.length) return null
  return (
    <details className="sources" open={open !== null || undefined}>
      <summary>{cites.length} source{cites.length > 1 ? 's' : ''}{used.length ? ` · ${used.length} cited` : ''}</summary>
      <ol>
        {cites.map((c) => (
          <li key={c.ref} id={`src-${c.ref}`} className={open === c.ref ? 'flash' : ''} onMouseEnter={() => onOpen(null)}>
            <span className="cite static">{c.ref}</span>
            <div>
              <Link to={`/documents/${c.doc_id}`}>{c.title}</Link>
              <div className="muted small">{[c.company, c.date, c.section, c.speaker, c.page != null && c.page !== '' ? `p. ${c.page}` : null].filter(Boolean).join(' · ')}{used.length > 0 && !used.includes(c.ref) && ' · retrieved, not cited'}</div>
              <blockquote>{c.snippet}</blockquote>
            </div>
          </li>
        ))}
      </ol>
    </details>
  )
}

function Message({ m, fb, onFb }: { m: LiveMsg; fb?: any; onFb: (r: any) => void }) {
  const [open, setOpen] = useState<number | null>(null)
  const ref = useRef<HTMLDivElement>(null)
  const cite = (n: number) => {
    setOpen(n)
    requestAnimationFrame(() => ref.current?.querySelector(`#src-${n}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }))
  }
  if (m.role === 'user') return <div className="msg msg-user"><div className="bubble">{m.content}</div></div>
  return (
    <div className="msg msg-ai" ref={ref}>
      <div className="bubble">
        {m.content ? renderAnswer(m.content, cite) : <Spinner label="Searching your documents…" />}
        {m.streaming && m.content && <span className="caret" aria-hidden />}
      </div>
      {!m.streaming && (
        <>
          <Sources cites={m.citations} used={m.used ?? []} open={open} onOpen={setOpen} />
          <div className="msg-foot">
            {m.provider && m.provider !== 'none' && <ProviderChip provider={m.provider} model={m.model ?? undefined} downgraded={m.downgraded} reason={m.reason} />}
            {m.id && <FeedbackControl targetType="chat_message" targetId={m.id} record={fb} onSaved={onFb} label="Helpful?" />}
          </div>
        </>
      )}
    </div>
  )
}

export default function Chat() {
  const { filters } = useFilters()
  const toast = useToast()
  const [sessions, setSessions] = useState<Session[]>([])
  const [sid, setSid] = useState<number | null>(null)
  const [msgs, setMsgs] = useState<LiveMsg[]>([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const abort = useRef<AbortController | null>(null)
  const end = useRef<HTMLDivElement>(null)

  const aiIds = msgs.filter((m) => m.role === 'assistant' && m.id).map((m) => m.id!)
  const fb = useMyFeedback('chat_message', aiIds)

  const loadSessions = useCallback(() => api<Session[]>('/chat/sessions').then(setSessions).catch(() => {}), [])
  useEffect(() => { void loadSessions() }, [loadSessions])
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [msgs])
  useEffect(() => () => abort.current?.abort(), [])

  async function open(id: number) {
    setSid(id)
    const s = await api<{ messages: ChatMsg[] }>(`/chat/sessions/${id}`)
    setMsgs(s.messages.map((m) => ({ ...m, used: [...new Set([...m.content.matchAll(/\[(\d{1,2})\]/g)].map((x) => Number(x[1])))] })))
  }
  async function remove(id: number) {
    await api(`/chat/sessions/${id}`, { method: 'DELETE' })
    if (sid === id) { setSid(null); setMsgs([]) }
    void loadSessions()
  }

  async function ask(q: string) {
    q = q.trim()
    if (q.length < 2 || busy) return
    setBusy(true); setText('')
    let id = sid
    try {
      if (id === null) { id = (await post<{ id: number }>('/chat/sessions')).id; setSid(id) }
      setMsgs((m) => [...m, { role: 'user', content: q, citations: [], provider: null, model: null, created_at: '' }, { role: 'assistant', content: '', citations: [], provider: null, model: null, created_at: '', streaming: true }])
      const patchLast = (fn: (m: LiveMsg) => LiveMsg) => setMsgs((all) => all.map((m, i) => (i === all.length - 1 ? fn(m) : m)))
      const ac = new AbortController()
      abort.current = ac
      await streamSse(`/chat/sessions/${id}/messages`, {
        method: 'POST',
        body: JSON.stringify({ question: q, sectors: filters.sectors.length ? filters.sectors : null, date_from: filters.dateFrom || null, date_to: filters.dateTo || null }),
      }, ({ event, data }) => {
        if (event === 'citations') patchLast((m) => ({ ...m, citations: data.citations }))
        else if (event === 'provider') patchLast((m) => ({ ...m, provider: data.provider, model: data.model, downgraded: data.downgraded, reason: data.reason }))
        else if (event === 'token') patchLast((m) => ({ ...m, content: m.content + data.t }))
        else if (event === 'done') patchLast((m) => ({ ...m, id: data.message_id, used: data.used, declined: data.declined, provider: data.provider, model: data.model, streaming: false }))
      }, ac.signal)
      void loadSessions()
    } catch (e: any) {
      if (e.name !== 'AbortError') toast('error', e.message || 'The assistant could not answer')
      setMsgs((all) => all.map((m) => ({ ...m, streaming: false })))
    } finally { setBusy(false); abort.current = null }
  }

  const scope = [filters.sectors.length ? filters.sectors.join(', ') : 'all sectors', filters.dateFrom || filters.dateTo ? `${filters.dateFrom || '…'} → ${filters.dateTo || '…'}` : 'any date'].join(' · ')

  return (
    <>
      <PageHeader title="Research assistant" subtitle="Ask questions across your documents. Every answer cites its sources, and says so when it can't find support." />
      <FilterBar />
      <div className="chat">
        <aside className="chat-list card" aria-label="Conversations">
          <button className="btn btn-primary btn-block" onClick={() => { setSid(null); setMsgs([]) }}>+ New conversation</button>
          <ul>
            {sessions.map((s) => (
              <li key={s.id} className={s.id === sid ? 'on' : ''}>
                <button className="chat-item" onClick={() => void open(s.id)} title={s.title}>{s.title}</button>
                <button className="icon-btn" aria-label={`Delete conversation ${s.title}`} onClick={() => void remove(s.id)}>✕</button>
              </li>
            ))}
            {sessions.length === 0 && <li className="muted small">No conversations yet.</li>}
          </ul>
        </aside>
        <section className="chat-main card">
          <div className="thread" aria-live="polite">
            {msgs.length === 0 && (
              <div className="starters">
                <h2>What would you like to know?</h2>
                <p className="muted">Searching: {scope}</p>
                {STARTERS.map((s) => <button key={s} className="starter" onClick={() => void ask(s)}>{s}</button>)}
              </div>
            )}
            {msgs.map((m, i) => <Message key={m.id ?? `t${i}`} m={m} fb={m.id ? fb.map[String(m.id)] : undefined} onFb={fb.put} />)}
            <div ref={end} />
          </div>
          <form className="composer" onSubmit={(e) => { e.preventDefault(); void ask(text) }}>
            <textarea aria-label="Your question" rows={2} value={text} placeholder={`Ask about revenue, margins, guidance, risks…  (searching ${scope})`}
              onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void ask(text) } }} />
            {busy ? <button type="button" className="btn" onClick={() => abort.current?.abort()}>Stop</button> : <button className="btn btn-primary" disabled={text.trim().length < 2}>Ask</button>}
          </form>
        </section>
      </div>
    </>
  )
}
