import React, { useState, useMemo, useEffect, useRef } from 'react';
import { Server, Eye, EyeOff, Check, X, LogIn, UserPlus } from 'lucide-react';
import Toast from './Toast.jsx';
import './Auth.css';

// Turn a failed login/signup response into the notification's title + message
function describeFailure(isSignup, status, serverMsg) {
  if (!isSignup) {
    if (status === 401) {
      return { kind: 'error', title: 'Incorrect username or password',
        message: 'Please check your details and try again. 5 wrong attempts in a row will lock the account for 15 minutes.' };
    }
    if (status === 423) return { kind: 'locked', title: 'Account temporarily locked', message: serverMsg };
    if (status === 403) return { kind: 'suspended', title: 'Account suspended', message: 'This account has been suspended by the administrator.' };
    if (status === 400) return { kind: 'error', title: 'Missing details', message: serverMsg };
  } else {
    if (status === 409) return { kind: 'error', title: 'Username already taken', message: 'Please choose a different username.' };
    if (status === 400) return { kind: 'error', title: 'Sign up failed', message: serverMsg };
  }
  return { kind: 'error', title: isSignup ? 'Sign up failed' : 'Login failed',
    message: serverMsg || 'Could not reach the server. Make sure the backend is running.' };
}

// Must match PASSWORD_RULES in backend/auth_db.py (the server enforces them too)
const PASSWORD_RULES = [
  { key: 'length', label: 'At least 8 characters', test: (p) => p.length >= 8 },
  { key: 'upper', label: 'One uppercase letter (A-Z)', test: (p) => /[A-Z]/.test(p) },
  { key: 'lower', label: 'One lowercase letter (a-z)', test: (p) => /[a-z]/.test(p) },
  { key: 'digit', label: 'One number (0-9)', test: (p) => /[0-9]/.test(p) },
  { key: 'special', label: 'One special character (!@#$%.&* ...)', test: (p) => /[^A-Za-z0-9\s]/.test(p) }
];
const USERNAME_RE = /^[A-Za-z0-9_.-]{3,32}$/;

function PasswordField({ id, label, value, onChange, show, onToggle, autoComplete, invalid, inputRef }) {
  return (
    <div className="auth-field">
      <label htmlFor={id}>{label}</label>
      <div className={`auth-input-wrap ${invalid ? 'invalid' : ''}`}>
        <input
          id={id}
          ref={inputRef}
          type={show ? 'text' : 'password'}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          autoComplete={autoComplete}
          maxLength={128}
        />
        <button type="button" className="auth-eye" onClick={onToggle} aria-label={show ? 'Hide password' : 'Show password'}>
          {show ? <EyeOff size={16} /> : <Eye size={16} />}
        </button>
      </div>
    </div>
  );
}

export default function AuthPage({ mode, onSwitchMode, onAuthed }) {
  const isSignup = mode === 'signup';
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [showPw, setShowPw] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [toast, setToast] = useState(null);
  const [busy, setBusy] = useState(false);
  const passwordRef = useRef(null);

  // Clear the form when switching between login and signup
  useEffect(() => {
    setPassword('');
    setConfirm('');
    setToast(null);
  }, [mode]);

  const ruleResults = useMemo(() => PASSWORD_RULES.map(r => ({ ...r, ok: r.test(password) })), [password]);
  const allRulesOk = ruleResults.every(r => r.ok);
  const usernameOk = USERNAME_RE.test(username.trim());
  const confirmMatches = confirm.length > 0 && confirm === password;

  const canSubmit = isSignup
    ? usernameOk && allRulesOk && confirmMatches && !busy
    : username.trim().length > 0 && password.length > 0 && !busy;

  const submit = async (e) => {
    e.preventDefault();
    if (!canSubmit) return;
    setBusy(true);
    try {
      const res = await fetch(isSignup ? '/api/auth/signup' : '/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          isSignup
            ? { username: username.trim(), password, confirm_password: confirm }
            : { username: username.trim(), password }
        )
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.success) {
        setToast({ id: Date.now(), ...describeFailure(isSignup, res.status, data.error) });
        if (!isSignup && res.status === 401) {
          // keep the username, clear the wrong password and put the cursor back in it
          setPassword('');
          setTimeout(() => passwordRef.current?.focus(), 0);
        }
        return;
      }
      setToast(null);
      onAuthed(data.user);
    } catch {
      setToast({ id: Date.now(), ...describeFailure(isSignup, 0, null) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="auth-shell">
      <Toast toast={toast} onClose={() => setToast(null)} />
      <div className="auth-brand">
        <div className="brand-icon"><Server size={20} color="#fff" /></div>
        <span className="brand-title">Predibal AI</span>
        <span className="brand-badge">Pipeline v2.48</span>
      </div>

      <form className="auth-card" onSubmit={submit} noValidate>
        <div className="auth-heading">
          <h1>{isSignup ? 'Create your account' : 'Welcome back'}</h1>
          <p>
            {isSignup
              ? 'Sign up to size Raspberry Pi clusters, pick topologies and generate load-balancer code.'
              : 'Log in to continue to the Predibal cluster planning agent.'}
          </p>
        </div>

        <div className="auth-field">
          <label htmlFor="username">Username</label>
          <div className={`auth-input-wrap ${isSignup && username && !usernameOk ? 'invalid' : ''}`}>
            <input
              id="username"
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              autoFocus
              maxLength={32}
            />
          </div>
          {isSignup && (
            <div className={`auth-hint ${username && !usernameOk ? 'bad' : ''}`}>
              3-32 characters: letters, numbers, _ . or -
            </div>
          )}
        </div>

        <PasswordField
          id="password"
          label="Password"
          value={password}
          onChange={setPassword}
          inputRef={passwordRef}
          show={showPw}
          onToggle={() => setShowPw(s => !s)}
          autoComplete={isSignup ? 'new-password' : 'current-password'}
          invalid={isSignup && password.length > 0 && !allRulesOk}
        />

        {isSignup && (
          <ul className="pw-rules" aria-label="Password requirements">
            {ruleResults.map(r => (
              <li key={r.key} className={r.ok ? 'ok' : ''}>
                {r.ok ? <Check size={13} /> : <X size={13} />}
                <span>{r.label}</span>
              </li>
            ))}
          </ul>
        )}

        {isSignup && (
          <>
            <PasswordField
              id="confirm"
              label="Confirm password"
              value={confirm}
              onChange={setConfirm}
              show={showConfirm}
              onToggle={() => setShowConfirm(s => !s)}
              autoComplete="new-password"
              invalid={confirm.length > 0 && !confirmMatches}
            />
            {confirm.length > 0 && (
              <div className={`auth-hint ${confirmMatches ? 'good' : 'bad'}`}>
                {confirmMatches ? 'Passwords match' : 'Passwords do not match'}
              </div>
            )}
          </>
        )}

        <button type="submit" className="auth-submit" disabled={!canSubmit}>
          {busy ? <div className="spinner" /> : isSignup ? <UserPlus size={16} /> : <LogIn size={16} />}
          <span>{busy ? 'Please wait...' : isSignup ? 'Sign up' : 'Log in'}</span>
        </button>

        <div className="auth-switch">
          {isSignup ? 'Already have an account?' : "Don't have an account?"}{' '}
          <button type="button" onClick={() => onSwitchMode(isSignup ? 'login' : 'signup')}>
            {isSignup ? 'Log in' : 'Sign up'}
          </button>
        </div>
      </form>
    </div>
  );
}
