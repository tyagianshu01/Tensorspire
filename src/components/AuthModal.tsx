import { Cloud, Lock, Mail, X } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { isSupabaseConfigured, supabase } from '../lib/supabaseClient'

type AuthModalProps = {
  isOpen: boolean
  onClose: () => void
}

type AuthMode = 'signin' | 'signup' | 'magic'

export function AuthModal({ isOpen, onClose }: AuthModalProps) {
  const [authMode, setAuthMode] = useState<AuthMode>('signin')
  const [email, setEmail] = useState<string>('')
  const [password, setPassword] = useState<string>('')
  const [busy, setBusy] = useState<boolean>(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [infoMsg, setInfoMsg] = useState<string | null>(null)

  if (!isOpen) return null

  const handleOAuth = async (provider: 'google' | 'github') => {
    if (!supabase) return
    setBusy(true)
    setErrorMsg(null)
    setInfoMsg(null)
    const { error } = await supabase.auth.signInWithOAuth({
      provider,
      options: {
        redirectTo: window.location.origin,
      },
    })
    if (error) {
      setErrorMsg(error.message)
      setBusy(false)
    }
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (!supabase) return
    const trimmedEmail = email.trim()
    if (!trimmedEmail) {
      setErrorMsg('Enter your email address.')
      return
    }

    setBusy(true)
    setErrorMsg(null)
    setInfoMsg(null)

    try {
      if (authMode === 'magic') {
        const { error } = await supabase.auth.signInWithOtp({
          email: trimmedEmail,
          options: { emailRedirectTo: window.location.origin },
        })
        if (error) {
          setErrorMsg(error.message)
        } else {
          setInfoMsg('Check your email for a one-click sign-in link.')
        }
      } else if (authMode === 'signup') {
        if (password.length < 6) {
          setErrorMsg('Password must be at least 6 characters.')
          setBusy(false)
          return
        }
        const { data, error } = await supabase.auth.signUp({
          email: trimmedEmail,
          password,
          options: { emailRedirectTo: window.location.origin },
        })
        if (error) {
          setErrorMsg(error.message)
        } else if (data.session) {
          onClose()
        } else {
          setInfoMsg('Account created. Check your inbox to confirm your email.')
        }
      } else {
        const { error } = await supabase.auth.signInWithPassword({
          email: trimmedEmail,
          password,
        })
        if (error) {
          setErrorMsg(error.message)
        } else {
          onClose()
        }
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <div
      className="auth-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
      onClick={onClose}
    >
      <div className="auth-modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="auth-modal-head">
          <div className="auth-modal-title-wrap">
            <span className="auth-cloud-badge">
              <Cloud size={13} strokeWidth={2.2} aria-hidden="true" />
              Cloud Sync
            </span>
            <h2 id="auth-modal-title">Sign in to TensorSpire</h2>
            <p>Sync solved drills, code drafts, study notes, and Arena ELO across devices.</p>
          </div>
          <button type="button" className="btn-ghost auth-close-btn" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>

        {!isSupabaseConfigured ? (
          <div className="auth-notice-box">
            <strong>Supabase not configured yet</strong>
            <p>
              Add <code>VITE_SUPABASE_URL</code> and <code>VITE_SUPABASE_ANON_KEY</code> to{' '}
              <code>.env.local</code> (or Cloudflare Pages environment variables) and run{' '}
              <code>supabase/schema.sql</code> in your Supabase SQL Editor.
            </p>
          </div>
        ) : (
          <>
            <div className="auth-oauth-row">
              <button
                type="button"
                className="btn-secondary auth-oauth-btn"
                disabled={busy}
                onClick={() => void handleOAuth('github')}
              >
                Continue with GitHub
              </button>
              <button
                type="button"
                className="btn-secondary auth-oauth-btn"
                disabled={busy}
                onClick={() => void handleOAuth('google')}
              >
                Continue with Google
              </button>
            </div>

            <div className="auth-divider">
              <span>or with email</span>
            </div>

            <div className="segmented-control auth-mode-tabs" role="tablist" aria-label="Authentication method">
              <button
                type="button"
                className={`seg-btn ${authMode === 'signin' ? 'is-active' : ''}`}
                onClick={() => {
                  setAuthMode('signin')
                  setErrorMsg(null)
                  setInfoMsg(null)
                }}
              >
                Sign In
              </button>
              <button
                type="button"
                className={`seg-btn ${authMode === 'signup' ? 'is-active' : ''}`}
                onClick={() => {
                  setAuthMode('signup')
                  setErrorMsg(null)
                  setInfoMsg(null)
                }}
              >
                Create Account
              </button>
              <button
                type="button"
                className={`seg-btn ${authMode === 'magic' ? 'is-active' : ''}`}
                onClick={() => {
                  setAuthMode('magic')
                  setErrorMsg(null)
                  setInfoMsg(null)
                }}
              >
                Magic Link
              </button>
            </div>

            <form className="auth-form" onSubmit={(e) => void handleSubmit(e)}>
              <label className="auth-field">
                <span>
                  <Mail size={12} aria-hidden="true" /> Email
                </span>
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@domain.com"
                  autoComplete="email"
                />
              </label>

              {authMode !== 'magic' && (
                <label className="auth-field">
                  <span>
                    <Lock size={12} aria-hidden="true" /> Password
                  </span>
                  <input
                    type="password"
                    required
                    minLength={6}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="At least 6 characters"
                    autoComplete={authMode === 'signup' ? 'new-password' : 'current-password'}
                  />
                </label>
              )}

              {errorMsg && (
                <div className="auth-msg is-error" role="alert">
                  {errorMsg}
                </div>
              )}
              {infoMsg && (
                <div className="auth-msg is-info" role="status">
                  {infoMsg}
                </div>
              )}

              <button type="submit" className="btn-primary auth-submit-btn" disabled={busy}>
                {busy
                  ? 'Working…'
                  : authMode === 'magic'
                    ? 'Send Magic Link'
                    : authMode === 'signup'
                      ? 'Create Account'
                      : 'Sign In'}
              </button>
            </form>
          </>
        )}
      </div>
    </div>
  )
}
