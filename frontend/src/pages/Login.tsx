import { useState, type FormEvent } from 'react'
import { useAuth } from '../state'
import { Spinner } from '../ui'

const DEMO = [
  ['Analyst', 'analyst@finainsight.local', 'Analyst!2026demo'],
  ['Portfolio manager', 'pm@finainsight.local', 'Pm!2026demo'],
  ['Admin', 'admin@finainsight.local', 'Admin!2026demo'],
  ['Analyst (Tech + Healthcare only)', 'tech.analyst@finainsight.local', 'Analyst!2026demo'],
]

export default function Login() {
  const { login } = useAuth()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true); setError('')
    try { await login(email.trim(), password) } catch (err: any) { setError(err.message || 'Sign-in failed') } finally { setBusy(false) }
  }

  return (
    <main className="login">
      <form className="login-card card" onSubmit={submit} aria-labelledby="login-title">
        <div className="brand brand-lg"><span className="logo" aria-hidden>↗</span><span id="login-title">FinAInsight</span></div>
        <p className="muted">AI research assistant for financial analysts</p>
        <label htmlFor="email">Email</label>
        <input id="email" type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        <label htmlFor="password">Password</label>
        <input id="password" type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        {error && <div className="form-error" role="alert">{error}</div>}
        <button className="btn btn-primary btn-block" disabled={busy}>{busy ? <Spinner label="Signing in" /> : 'Sign in'}</button>
        {import.meta.env.DEV && (
          <details className="demo">
            <summary>Demo accounts (development only)</summary>
            <ul>
              {DEMO.map(([name, mail, pw]) => (
                <li key={mail}><button type="button" className="link-btn" onClick={() => { setEmail(mail); setPassword(pw) }}>{name}</button><span className="muted small"> {mail}</span></li>
              ))}
            </ul>
          </details>
        )}
      </form>
    </main>
  )
}
