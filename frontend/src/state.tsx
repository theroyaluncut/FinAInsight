import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { api, post, setAuthLostHandler, tokenStore, type Filters, type User } from './api'

// ---------------------------------------------------------------- auth ---
interface AuthCtx {
  user: User | null
  loading: boolean
  login: (email: string, password: string) => Promise<void>
  logout: () => void
}
const Auth = createContext<AuthCtx>(null!)
export const useAuth = () => useContext(Auth)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(!!tokenStore.get())

  useEffect(() => {
    setAuthLostHandler(() => setUser(null))
    if (!tokenStore.get()) return
    api<User>('/auth/me').then(setUser).catch(() => tokenStore.set(null)).finally(() => setLoading(false))
  }, [])

  const login = useCallback(async (email: string, password: string) => {
    const r = await post('/auth/login', { email, password })
    tokenStore.set({ access_token: r.access_token, refresh_token: r.refresh_token })
    setUser(r.user)
  }, [])
  const logout = useCallback(() => { tokenStore.set(null); setUser(null) }, [])

  const value = useMemo(() => ({ user, loading, login, logout }), [user, loading, login, logout])
  return <Auth.Provider value={value}>{children}</Auth.Provider>
}

// ------------------------------------------------------------- filters ---
// Shared across Library, Dashboard and Assistant so the analyst's scope follows them around.
interface FilterCtx {
  filters: Filters
  setSectors: (s: string[]) => void
  setDates: (from: string, to: string) => void
  reset: () => void
  active: boolean
}
const Flt = createContext<FilterCtx>(null!)
export const useFilters = () => useContext(Flt)

const FKEY = 'finainsight.filters'
const EMPTY: Filters = { sectors: [], dateFrom: '', dateTo: '' }

export function FilterProvider({ children }: { children: ReactNode }) {
  const [filters, setFilters] = useState<Filters>(() => {
    try { return { ...EMPTY, ...JSON.parse(localStorage.getItem(FKEY) || '{}') } } catch { return EMPTY }
  })
  useEffect(() => { localStorage.setItem(FKEY, JSON.stringify(filters)) }, [filters])

  const value = useMemo<FilterCtx>(() => ({
    filters,
    setSectors: (sectors) => setFilters((f) => ({ ...f, sectors })),
    setDates: (dateFrom, dateTo) => setFilters((f) => ({ ...f, dateFrom, dateTo })),
    reset: () => setFilters(EMPTY),
    active: filters.sectors.length > 0 || !!filters.dateFrom || !!filters.dateTo,
  }), [filters])
  return <Flt.Provider value={value}>{children}</Flt.Provider>
}

// --------------------------------------------------------------- toasts ---
interface Toast { id: number; kind: 'ok' | 'error' | 'info'; text: string }
const Toasts = createContext<(kind: Toast['kind'], text: string) => void>(() => {})
export const useToast = () => useContext(Toasts)

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([])
  const push = useCallback((kind: Toast['kind'], text: string) => {
    const id = Date.now() + Math.random()
    setItems((x) => [...x.slice(-3), { id, kind, text }])
    setTimeout(() => setItems((x) => x.filter((t) => t.id !== id)), 5000)
  }, [])
  return (
    <Toasts.Provider value={push}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {items.map((t) => <div key={t.id} className={`toast toast-${t.kind}`}>{t.text}</div>)}
      </div>
    </Toasts.Provider>
  )
}

// ------------------------------------------------------- meta (filters) ---
export interface Meta {
  sectors: string[]; doc_types: string[]; classifications: string[]; feedback_tags: string[]
  date_min: string | null; date_max: string | null; companies: { company: string; ticker: string | null; sector: string | null }[]
}
export function useMeta(): Meta | null {
  const { user } = useAuth()
  const [meta, setMeta] = useState<Meta | null>(null)
  useEffect(() => { if (user) api<Meta>('/meta/filters').then(setMeta).catch(() => {}) }, [user])
  return meta
}
