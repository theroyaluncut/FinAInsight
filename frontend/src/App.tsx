import { lazy, Suspense, useEffect, useState, type ReactNode } from 'react'
import { Navigate, NavLink, Outlet, Route, Routes } from 'react-router-dom'
import { api } from './api'
const Admin = lazy(() => import('./pages/Admin'))
const Chat = lazy(() => import('./pages/Chat'))
const Dashboard = lazy(() => import('./pages/Dashboard'))
const DocumentView = lazy(() => import('./pages/DocumentView'))
import Library from './pages/Library'
import Login from './pages/Login'
const Market = lazy(() => import('./pages/Market'))
const Search = lazy(() => import('./pages/Search'))
import { useAuth } from './state'
import { Badge, Spinner } from './ui'

interface SystemInfo { llm_provider: string; llm_external: boolean; summary_model: string; market_provider: string }

function Shell() {
  const { user, logout } = useAuth()
  const [sys, setSys] = useState<SystemInfo | null>(null)
  useEffect(() => { api<SystemInfo>('/meta/system').then(setSys).catch(() => {}) }, [])
  const nav: [string, string][] = [['/', 'Library'], ['/dashboard', 'Sentiment'], ['/search', 'Search'], ['/assistant', 'Assistant'], ['/market', 'Market']]
  if (user?.role === 'admin') nav.push(['/admin', 'Admin'])
  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar">
        <div className="brand"><span className="logo" aria-hidden>↗</span> FinAInsight</div>
        <nav aria-label="Main">
          {nav.map(([to, label]) => <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => (isActive ? 'on' : '')}>{label}</NavLink>)}
        </nav>
        <div className="sidebar-foot">
          {sys && (
            <div className="sys small">
              <div><span className="muted">AI engine</span> <Badge tone={sys.llm_external ? 'info' : 'neutral'}>{sys.llm_external ? `Claude` : 'Offline'}</Badge></div>
              <div><span className="muted">Market data</span> <Badge>{sys.market_provider}</Badge></div>
            </div>
          )}
          <div className="who">
            <strong>{user?.name}</strong>
            <span className="muted small">{user?.role}{user?.sectors.length ? ` · ${user.sectors.join(', ')}` : ''}</span>
            <button className="btn btn-ghost" onClick={logout}>Sign out</button>
          </div>
        </div>
      </aside>
      <main id="main" className="content"><Suspense fallback={<Spinner label="Loading" />}><Outlet /></Suspense></main>
    </div>
  )
}

function RequireAdmin({ children }: { children: ReactNode }) {
  const { user } = useAuth()
  return user?.role === 'admin' ? <>{children}</> : <Navigate to="/" replace />
}

export default function App() {
  const { user, loading } = useAuth()
  if (loading) return <div className="center"><Spinner label="Loading" /></div>
  if (!user) return <Login />
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<Library />} />
        <Route path="documents/:id" element={<DocumentView />} />
        <Route path="dashboard" element={<Dashboard />} />
        <Route path="search" element={<Search />} />
        <Route path="assistant" element={<Chat />} />
        <Route path="market" element={<Market />} />
        <Route path="admin" element={<RequireAdmin><Admin /></RequireAdmin>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
