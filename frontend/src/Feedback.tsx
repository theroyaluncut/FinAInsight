import { useCallback, useEffect, useState } from 'react'
import { api, post, qs, type FeedbackRecord, type TargetType } from './api'
import { useAuth, useToast } from './state'

export const TAG_LABELS: Record<string, string> = {
  wrong_number: 'Wrong number', missing_key_point: 'Missing key point', hallucination: 'Made-up content',
  wrong_sentiment: 'Wrong sentiment', outdated: 'Outdated', too_long: 'Too long', too_short: 'Too short', other: 'Other',
}

/** Loads the current user's existing feedback for a set of targets in one request. */
export function useMyFeedback(targetType: TargetType, ids: number[]) {
  const [map, setMap] = useState<Record<string, FeedbackRecord>>({})
  const key = ids.join(',')
  useEffect(() => {
    if (!key) return
    api<Record<string, FeedbackRecord>>(`/feedback/mine${qs({ target_type: targetType, target_ids: key })}`).then(setMap).catch(() => {})
  }, [targetType, key])
  const put = useCallback((r: FeedbackRecord) => setMap((m) => ({ ...m, [String(r.target_id)]: r })), [])
  return { map, put }
}

export interface CorrectionSpec {
  kind: 'metric' | 'sentiment'
  value?: number
  period?: string | null
  label?: string
  corrected?: boolean
}

interface Props {
  targetType: TargetType
  targetId: number
  record?: FeedbackRecord
  onSaved?: (r: FeedbackRecord) => void
  correction?: CorrectionSpec
  label?: string
  compact?: boolean
}

/** Thumbs + rating, issue tags, comment and (for metrics/sentiment) an inline correction. Attached to every generated output. */
export function FeedbackControl({ targetType, targetId, record, onSaved, correction, label = 'Was this useful?', compact }: Props) {
  const { user } = useAuth()
  const toast = useToast()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [thumbs, setThumbs] = useState<number | null>(record?.thumbs ?? null)
  const [rating, setRating] = useState<number | null>(record?.rating ?? null)
  const [tags, setTags] = useState<string[]>(record?.tags ?? [])
  const [comment, setComment] = useState(record?.comment ?? '')
  const [corrValue, setCorrValue] = useState(String(record?.correction?.value ?? correction?.value ?? ''))
  const [corrPeriod, setCorrPeriod] = useState(String(record?.correction?.period ?? correction?.period ?? ''))
  const [corrLabel, setCorrLabel] = useState(String(record?.correction?.label ?? correction?.label ?? 'neutral'))
  const [saved, setSaved] = useState(!!record)

  useEffect(() => {
    if (!record) return
    setThumbs(record.thumbs); setRating(record.rating); setTags(record.tags); setComment(record.comment ?? ''); setSaved(true)
  }, [record])

  const canCorrect = !!correction && (user?.role === 'analyst' || user?.role === 'admin')

  async function send(extra: Record<string, unknown> = {}, next: { thumbs?: number | null } = {}) {
    const t = next.thumbs !== undefined ? next.thumbs : thumbs
    setBusy(true)
    try {
      const body: Record<string, unknown> = {
        target_type: targetType, target_id: targetId, thumbs: t, rating, tags, comment: comment.trim() || null, ...extra,
      }
      const r = await post<FeedbackRecord>('/feedback', body)
      setSaved(true)
      onSaved?.(r)
      return r
    } catch (e: any) {
      toast('error', e.message || 'Could not save feedback')
      throw e
    } finally { setBusy(false) }
  }

  async function vote(v: 1 | -1) {
    const nv = thumbs === v ? null : v
    setThumbs(nv)
    if (nv === null && !rating && !tags.length && !comment.trim()) return // nothing left to store
    try {
      await send({}, { thumbs: nv })
      if (nv === -1) setOpen(true)
      else if (nv === 1) toast('ok', 'Thanks for the feedback')
    } catch { setThumbs(thumbs) }
  }

  async function saveDetails() {
    const extra: Record<string, unknown> = {}
    if (canCorrect && correction) {
      if (correction.kind === 'metric' && corrValue.trim() !== '' && Number(corrValue) !== correction.value) {
        const n = Number(corrValue)
        if (!Number.isFinite(n)) { toast('error', 'Enter a valid number'); return }
        extra.correction = { value: n, period: corrPeriod.trim() || null }
      }
      if (correction.kind === 'sentiment' && corrLabel !== correction.label) extra.correction = { label: corrLabel }
    }
    if (thumbs === null && !rating && !tags.length && !comment.trim() && !extra.correction) { toast('info', 'Add a rating, tag, comment or correction first'); return }
    try {
      await send(extra)
      toast('ok', extra.correction ? 'Correction saved — it now overrides the model value' : 'Feedback saved')
      setOpen(false)
    } catch { /* toast shown */ }
  }

  async function clearCorrection() {
    try { await send({ clear_correction: true }); toast('ok', 'Correction removed'); setOpen(false) } catch { /* toast shown */ }
  }

  return (
    <div className={`fb ${compact ? 'fb-compact' : ''}`}>
      <div className="fb-row">
        {!compact && <span className="muted fb-label">{label}</span>}
        <button type="button" className={`icon-btn ${thumbs === 1 ? 'on' : ''}`} aria-pressed={thumbs === 1} aria-label="Helpful" title="Helpful" disabled={busy} onClick={() => vote(1)}>👍</button>
        <button type="button" className={`icon-btn ${thumbs === -1 ? 'on bad' : ''}`} aria-pressed={thumbs === -1} aria-label="Not helpful" title="Not helpful" disabled={busy} onClick={() => vote(-1)}>👎</button>
        <button type="button" className="link-btn" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          {canCorrect ? 'Rate / correct' : 'Details'}
        </button>
        {saved && <span className="muted fb-saved" aria-live="polite">✓ saved</span>}
      </div>

      {open && (
        <form className="fb-panel card" onSubmit={(e) => { e.preventDefault(); void saveDetails() }}>
          <div className="fb-field">
            <span className="fb-field-label">Rating</span>
            <div className="stars" role="radiogroup" aria-label="Rating">
              {[1, 2, 3, 4, 5].map((n) => (
                <button key={n} type="button" role="radio" aria-checked={rating === n} aria-label={`${n} star${n > 1 ? 's' : ''}`}
                  className={`star ${rating !== null && n <= rating ? 'on' : ''}`} onClick={() => setRating(rating === n ? null : n)}>★</button>
              ))}
            </div>
          </div>
          <div className="fb-field">
            <span className="fb-field-label">What was wrong?</span>
            <div className="chips">
              {Object.entries(TAG_LABELS).map(([k, v]) => (
                <button key={k} type="button" className={`chip ${tags.includes(k) ? 'chip-on' : ''}`} aria-pressed={tags.includes(k)}
                  onClick={() => setTags(tags.includes(k) ? tags.filter((t) => t !== k) : [...tags, k])}>{v}</button>
              ))}
            </div>
          </div>
          {canCorrect && correction?.kind === 'metric' && (
            <div className="fb-field">
              <span className="fb-field-label">Correct value</span>
              <div className="row gap-s">
                <input aria-label="Correct value" inputMode="decimal" value={corrValue} onChange={(e) => setCorrValue(e.target.value)} placeholder="e.g. 1250" />
                <input aria-label="Period" value={corrPeriod} onChange={(e) => setCorrPeriod(e.target.value)} placeholder="Period, e.g. Q3 2026" />
              </div>
              <span className="muted small">Values in the metric's own unit (USD millions, %, or USD). Your correction replaces the model value for everyone.</span>
            </div>
          )}
          {canCorrect && correction?.kind === 'sentiment' && (
            <div className="fb-field">
              <span className="fb-field-label">Correct sentiment</span>
              <select aria-label="Correct sentiment" value={corrLabel} onChange={(e) => setCorrLabel(e.target.value)}>
                <option value="positive">Positive</option><option value="neutral">Neutral</option><option value="negative">Negative</option>
              </select>
            </div>
          )}
          <div className="fb-field">
            <label className="fb-field-label" htmlFor={`c-${targetType}-${targetId}`}>Comment</label>
            <textarea id={`c-${targetType}-${targetId}`} rows={2} maxLength={2000} value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Optional — visible to you and admins only" />
          </div>
          <div className="row gap-s">
            <button type="submit" className="btn btn-primary" disabled={busy}>Save feedback</button>
            <button type="button" className="btn btn-ghost" onClick={() => setOpen(false)}>Cancel</button>
            {correction?.corrected && canCorrect && <button type="button" className="btn btn-ghost" onClick={() => void clearCorrection()}>Remove correction</button>}
          </div>
        </form>
      )}
    </div>
  )
}
