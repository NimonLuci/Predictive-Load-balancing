import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  Server, LayoutDashboard, Users, ListChecks, KeyRound, MonitorSmartphone, ScrollText, Cpu,
  RefreshCw, LogOut, ArrowLeft, Search, X, Download, Ban, Unlock, Trash2, Power, UserCheck,
  ChevronLeft, ChevronRight, AlertTriangle, ShieldCheck, Lock, Code2, FileJson
} from 'lucide-react';
import './Admin.css';

/* ------------------------------------------------------------------ */
/* Formatting helpers                                                  */
/* ------------------------------------------------------------------ */
const toDate = (s) => (s ? new Date(s.replace(' ', 'T') + 'Z') : null);

function fmtTime(s) {
  const d = toDate(s);
  if (!d) return '—';
  return d.toLocaleString([], { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function fmtAgo(s) {
  const d = toDate(s);
  if (!d) return 'never';
  const sec = Math.max(0, Math.round((Date.now() - d.getTime()) / 1000));
  if (sec < 60) return `${sec}s ago`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
  if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
  return `${Math.floor(sec / 86400)}d ago`;
}

const fmtMs = (v) => (v === null || v === undefined ? '—' : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);
const fmtNum = (v) => (v === null || v === undefined ? '—' : Number(v).toLocaleString());
const fmtPct = (v) => (v === null || v === undefined ? '—' : `${v}%`);

function fmtBytes(b) {
  if (!b && b !== 0) return '—';
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(2)} MB`;
}

function fmtDuration(sec) {
  const d = Math.floor(sec / 86400), h = Math.floor((sec % 86400) / 3600), m = Math.floor((sec % 3600) / 60);
  return [d && `${d}d`, (d || h) && `${h}h`, `${m}m`].filter(Boolean).join(' ');
}

function shortUA(ua) {
  if (!ua) return '—';
  const browser = /Edg\//.test(ua) ? 'Edge' : /Chrome\//.test(ua) ? 'Chrome' : /Firefox\//.test(ua) ? 'Firefox'
    : /Safari\//.test(ua) ? 'Safari' : /python|curl|werkzeug/i.test(ua) ? 'Script' : 'Browser';
  const os = /Windows/.test(ua) ? 'Windows' : /Android/.test(ua) ? 'Android' : /iPhone|iPad/.test(ua) ? 'iOS'
    : /Mac OS/.test(ua) ? 'macOS' : /Linux/.test(ua) ? 'Linux' : '';
  return os ? `${browser} · ${os}` : browser;
}

const STATUS_TONE = {
  success: 'good', infeasible: 'warn', error: 'bad', rejected: 'muted',
  login_success: 'good', signup: 'info', logout: 'muted', login_failed: 'bad', account_locked: 'bad', login_blocked: 'warn',
  active: 'good', online: 'good', suspended: 'bad', revoked: 'muted', expired: 'muted', admin: 'gold', user: 'info'
};

function Badge({ value, tone, children }) {
  const t = tone || STATUS_TONE[value] || 'muted';
  return <span className={`adm-badge ${t}`}>{children || String(value || '—').replace(/_/g, ' ')}</span>;
}

/* ------------------------------------------------------------------ */
/* Small building blocks                                               */
/* ------------------------------------------------------------------ */
function Stat({ label, value, sub, tone }) {
  return (
    <div className={`adm-stat ${tone || ''}`}>
      <div className="adm-stat-label">{label}</div>
      <div className="adm-stat-value">{value}</div>
      {sub && <div className="adm-stat-sub">{sub}</div>}
    </div>
  );
}

function Panel({ title, actions, children, className }) {
  return (
    <section className={`adm-panel ${className || ''}`}>
      {(title || actions) && (
        <div className="adm-panel-head">
          <h3>{title}</h3>
          {actions && <div className="adm-panel-actions">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

function Empty({ children }) {
  return <div className="adm-empty">{children}</div>;
}

function Pager({ total, limit, offset, onChange }) {
  if (total <= limit) return <div className="adm-pager"><span>{fmtNum(total)} record(s)</span></div>;
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.ceil(total / limit);
  return (
    <div className="adm-pager">
      <span>{fmtNum(offset + 1)}–{fmtNum(Math.min(offset + limit, total))} of {fmtNum(total)}</span>
      <button disabled={page <= 1} onClick={() => onChange(Math.max(0, offset - limit))}><ChevronLeft size={14} /></button>
      <span>Page {page} / {pages}</span>
      <button disabled={page >= pages} onClick={() => onChange(offset + limit)}><ChevronRight size={14} /></button>
    </div>
  );
}

function Modal({ title, subtitle, onClose, children, wide }) {
  useEffect(() => {
    const onKey = (e) => e.key === 'Escape' && onClose();
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  return (
    <div className="adm-modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`adm-modal ${wide ? 'wide' : ''}`} role="dialog" aria-modal="true">
        <div className="adm-modal-head">
          <div>
            <h2>{title}</h2>
            {subtitle && <div className="adm-modal-sub">{subtitle}</div>}
          </div>
          <button className="adm-icon-btn" onClick={onClose} aria-label="Close"><X size={18} /></button>
        </div>
        <div className="adm-modal-body">{children}</div>
      </div>
    </div>
  );
}

/* Stacked daily bar chart (queries by outcome) */
const QUERY_SERIES = [
  { key: 'success', label: 'Success', color: '#34d399' },
  { key: 'infeasible', label: 'Infeasible', color: '#fbbf24' },
  { key: 'error', label: 'Error', color: '#f87171' },
  { key: 'rejected', label: 'Rejected', color: '#64748b' }
];

function DailyBars({ data, series, height = 170 }) {
  const [hover, setHover] = useState(null);
  const totals = data.map(d => series.reduce((s, ser) => s + (d[ser.key] || 0), 0));
  const max = Math.max(1, ...totals);
  return (
    <div className="adm-chart">
      {series.length > 1 && (
        <div className="adm-legend">
          {series.map(s => (
            <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>
          ))}
        </div>
      )}
      <div className="adm-chart-area" style={{ height }}>
        <div className="adm-chart-ymax">{max}</div>
        <div className="adm-chart-grid" />
        {data.map((d, i) => (
          <div
            key={d.day}
            className="adm-chart-col"
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
          >
            <div className="adm-chart-stack" style={{ height: `${(totals[i] / max) * 100}%` }}>
              {series.map(s => (d[s.key] ? (
                <div key={s.key} className="adm-chart-seg"
                  style={{ flexGrow: d[s.key], background: s.color }} />
              ) : null))}
            </div>
            {hover === i && (
              <div className={`adm-tip ${i > data.length / 2 ? 'left' : ''}`}>
                <strong>{new Date(d.day + 'T00:00:00').toLocaleDateString([], { weekday: 'short', day: '2-digit', month: 'short' })}</strong>
                {series.map(s => (
                  <div key={s.key}><i style={{ background: s.color }} />{s.label}: {d[s.key] || 0}</div>
                ))}
                {series.length > 1 && <div className="adm-tip-total">Total: {totals[i]}</div>}
              </div>
            )}
          </div>
        ))}
      </div>
      <div className="adm-chart-x">
        {data.map((d, i) => (
          <span key={d.day}>{i % 2 === (data.length - 1) % 2 ? d.day.slice(5).replace('-', '/') : ''}</span>
        ))}
      </div>
    </div>
  );
}

function DistList({ items, color = '#38bdf8', format = (l) => l }) {
  if (!items || !items.length) return <Empty>No data yet.</Empty>;
  const max = Math.max(...items.map(i => i.count));
  const total = items.reduce((s, i) => s + i.count, 0);
  return (
    <div className="adm-dist">
      {items.map(it => (
        <div key={it.label} className="adm-dist-row" title={`${format(it.label)}: ${it.count}`}>
          <span className="adm-dist-label">{format(it.label)}</span>
          <div className="adm-dist-track">
            <div className="adm-dist-bar" style={{ width: `${(it.count / max) * 100}%`, background: color }} />
          </div>
          <span className="adm-dist-val">{it.count} <em>{Math.round((it.count / total) * 100)}%</em></span>
        </div>
      ))}
    </div>
  );
}

const ALG_NAMES = { rr: 'Round Robin', lc: 'Least Connections', threshold: 'Threshold', ql: 'Q-Learning', ga: 'Genetic Algorithm', dqn: 'Deep Q-Network' };
const algName = (a) => ALG_NAMES[a] || a;

/* ------------------------------------------------------------------ */
/* Overview tab                                                        */
/* ------------------------------------------------------------------ */
function OverviewTab({ api, refreshKey, onOpenUser, onOpenQuery }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState('');

  useEffect(() => {
    api(`/api/admin/overview?tz_offset_min=${-new Date().getTimezoneOffset()}`)
      .then(d => { setData(d); setErr(''); })
      .catch(e => setErr(e.message));
  }, [api, refreshKey]);

  if (err) return <div className="adm-error"><AlertTriangle size={16} />{err}</div>;
  if (!data) return <div className="adm-loading"><div className="spinner" />Loading overview...</div>;

  const { users, sessions, queries, latency, security, daily, distributions } = data;
  const st = queries.by_status || {};

  return (
    <div className="adm-stack">
      <div className="adm-stats">
        <Stat label="Total users" value={fmtNum(users.regular)} sub={`+${users.new_24h} today · +${users.new_7d} this week`} />
        <Stat label="Online now" value={fmtNum(users.online_now)} sub={`${sessions.active} active session(s)`} tone="good" />
        <Stat label="Active (7 days)" value={fmtNum(users.active_7d)} sub="users who ran a query" />
        <Stat label="Queries" value={fmtNum(queries.total)} sub={`${queries.last_24h} in last 24h`} />
        <Stat label="Success rate" value={fmtPct(queries.success_rate)}
          sub={`${st.success || 0} ok · ${st.infeasible || 0} infeasible · ${st.error || 0} errors`} />
        <Stat label="Avg pipeline time" value={fmtMs(latency.total_ms.avg)} sub={`p95 ${fmtMs(latency.total_ms.p95)}`} />
        <Stat label="Failed logins (24h)" value={fmtNum(security.failed_logins_24h)}
          sub={`${security.lockouts_24h} lockout(s) · ${security.unknown_username_24h} unknown name(s)`}
          tone={security.failed_logins_24h ? 'warn' : ''} />
        <Stat label="Locked / suspended" value={`${users.locked} / ${users.suspended}`} sub="accounts"
          tone={users.locked || users.suspended ? 'bad' : ''} />
      </div>

      <div className="adm-grid-2">
        <Panel title="Queries per day (last 14 days)">
          <DailyBars data={daily.queries} series={QUERY_SERIES} />
        </Panel>
        <Panel title="Live activity feed">
          <div className="adm-feed">
            {data.activity.length === 0 && <Empty>No activity yet.</Empty>}
            {data.activity.map((e, i) => (
              <div
                key={`${e.type}-${e.ref_id}-${i}`}
                className={`adm-feed-item ${e.type === 'query' ? 'clickable' : ''}`}
                onClick={() => e.type === 'query' && onOpenQuery(e.ref_id)}
              >
                <span className={`adm-feed-dot ${e.type}`} />
                <div className="adm-feed-main">
                  <div className="adm-feed-top">
                    <strong>{e.username || 'unknown'}</strong>
                    <Badge value={e.status} />
                    <span className="adm-feed-time" title={fmtTime(e.time)}>{fmtAgo(e.time)}</span>
                  </div>
                  <div className="adm-feed-text">{e.text}</div>
                  {e.meta && <div className="adm-feed-meta">{e.meta}</div>}
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      <div className="adm-grid-3">
        <Panel title="New signups per day">
          <DailyBars data={daily.signups} series={[{ key: 'count', label: 'Signups', color: '#818cf8' }]} height={110} />
        </Panel>
        <Panel title="Successful logins per day">
          <DailyBars data={daily.logins} series={[{ key: 'count', label: 'Logins', color: '#38bdf8' }]} height={110} />
        </Panel>
        <Panel title="Failed logins per day">
          <DailyBars data={daily.failed_logins} series={[{ key: 'count', label: 'Failed', color: '#f87171' }]} height={110} />
        </Panel>
      </div>

      <div className="adm-grid-2">
        <Panel title="Pipeline latency by stage">
          <table className="adm-table compact">
            <thead><tr><th>Stage</th><th>Average</th><th>Median</th><th>p95</th><th>Max</th></tr></thead>
            <tbody>
              {[['Model 1 (workload + sizing)', 'model1_ms'], ['Topology predictor', 'topology_ms'],
                ['Model 2 (LB + code)', 'model2_ms'], ['Pipeline total', 'total_ms'], ['Server round trip', 'server_ms']]
                .map(([label, k]) => (
                  <tr key={k} className={k === 'total_ms' ? 'strong' : ''}>
                    <td>{label}</td><td>{fmtMs(latency[k].avg)}</td><td>{fmtMs(latency[k].p50)}</td>
                    <td>{fmtMs(latency[k].p95)}</td><td>{fmtMs(latency[k].max)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
          <div className="adm-note">Based on the last {latency.total_ms.count} completed queries.</div>
        </Panel>
        <Panel title="Most active users">
          {data.top_users.length === 0 ? <Empty>No queries yet.</Empty> : (
            <table className="adm-table compact">
              <thead><tr><th>User</th><th>Queries</th><th>Success</th><th>Errors</th><th>Last query</th></tr></thead>
              <tbody>
                {data.top_users.map(u => (
                  <tr key={u.user_id} className="clickable" onClick={() => onOpenUser(u.user_id)}>
                    <td><strong>{u.username}</strong></td><td>{u.queries}</td><td>{u.success}</td>
                    <td className={u.errors ? 'bad-text' : ''}>{u.errors}</td><td>{fmtAgo(u.last_query_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>
      </div>

      <div className="adm-grid-4">
        <Panel title="Workload types requested"><DistList items={distributions.task} format={(l) => l.replace(/_/g, ' ')} /></Panel>
        <Panel title="Topologies selected"><DistList items={distributions.topology} color="#a78bfa" format={(l) => l.replace(/_/g, ' ')} /></Panel>
        <Panel title="Load-balancing algorithms"><DistList items={distributions.algorithm} color="#34d399" format={algName} /></Panel>
        <Panel title="Cluster sizes (nodes)"><DistList items={distributions.n_nodes} color="#fbbf24" format={(l) => `${l} node${l === '1' ? '' : 's'}`} /></Panel>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Users tab                                                           */
/* ------------------------------------------------------------------ */
function UsersTab({ api, refreshKey, onOpenUser }) {
  const [users, setUsers] = useState(null);
  const [search, setSearch] = useState('');
  const [status, setStatus] = useState('');
  const [role, setRole] = useState('');
  const [err, setErr] = useState('');

  useEffect(() => {
    const q = new URLSearchParams({ search, status, role });
    api(`/api/admin/users?${q}`).then(d => { setUsers(d.users); setErr(''); }).catch(e => setErr(e.message));
  }, [api, refreshKey, search, status, role]);

  return (
    <Panel
      title={`Users ${users ? `(${users.length})` : ''}`}
      actions={<a className="adm-btn ghost" href="/api/admin/export/users.csv"><Download size={14} />CSV</a>}
    >
      <div className="adm-toolbar">
        <div className="adm-search"><Search size={14} />
          <input placeholder="Search username..." value={search} onChange={(e) => setSearch(e.target.value)} />
        </div>
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option><option value="active">Active</option><option value="suspended">Suspended</option>
        </select>
        <select value={role} onChange={(e) => setRole(e.target.value)}>
          <option value="">All roles</option><option value="user">Users</option><option value="admin">Admins</option>
        </select>
      </div>
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {!users ? <div className="adm-loading"><div className="spinner" />Loading...</div> : users.length === 0 ? <Empty>No users match.</Empty> : (
        <div className="adm-table-wrap">
          <table className="adm-table">
            <thead>
              <tr>
                <th>User</th><th>Role</th><th>Status</th><th>Signed up</th><th>Last login</th><th>Last seen</th>
                <th>Queries</th><th>Success</th><th>Errors</th><th>Sessions</th><th>Failed logins</th>
              </tr>
            </thead>
            <tbody>
              {users.map(u => (
                <tr key={u.id} className="clickable" onClick={() => onOpenUser(u.id)}>
                  <td>
                    <div className="adm-user-cell">
                      <span className={`adm-online ${u.online ? 'on' : ''}`} title={u.online ? 'Online now' : 'Offline'} />
                      <strong>{u.username}</strong>
                      {u.locked && <span title="Locked after failed logins"><Lock size={12} className="bad-text" /></span>}
                    </div>
                  </td>
                  <td><Badge value={u.role} /></td>
                  <td><Badge value={u.status} /></td>
                  <td title={fmtTime(u.created_at)}>{fmtAgo(u.created_at)}</td>
                  <td title={fmtTime(u.last_login_at)}>{fmtAgo(u.last_login_at)}</td>
                  <td title={fmtTime(u.last_seen_at)}>{u.online ? <span className="good-text">online</span> : fmtAgo(u.last_seen_at)}</td>
                  <td>{u.query_count}</td>
                  <td>{fmtPct(u.success_rate)}</td>
                  <td className={u.error_count ? 'bad-text' : ''}>{u.error_count}</td>
                  <td>{u.active_sessions}</td>
                  <td className={u.failed_login_count ? 'warn-text' : ''}>{u.failed_login_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

/* ------------------------------------------------------------------ */
/* User detail modal                                                   */
/* ------------------------------------------------------------------ */
function UserDetailModal({ userId, api, onClose, onChanged, onOpenQuery }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState('');
  const [msg, setMsg] = useState('');
  const [sub, setSub] = useState('queries');
  const [confirming, setConfirming] = useState(null);
  const [pw, setPw] = useState({ a: '', b: '' });
  const [delName, setDelName] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    api(`/api/admin/users/${userId}`).then(x => { setD(x); setErr(''); }).catch(e => setErr(e.message));
  }, [api, userId]);
  useEffect(load, [load]);

  const run = async (label, path, method = 'POST', body) => {
    setBusy(true); setErr(''); setMsg('');
    try {
      const r = await api(path, { method, body: body ? JSON.stringify(body) : undefined });
      setMsg(`${label} - done${r.sessions_ended ? ` (${r.sessions_ended} session(s) ended)` : ''}.`);
      setConfirming(null); setPw({ a: '', b: '' });
      onChanged();
      if (method === 'DELETE') { onClose(); return; }
      load();
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (!d) {
    return (
      <Modal title="User" onClose={onClose} wide>
        {err ? <div className="adm-error"><AlertTriangle size={16} />{err}</div> : <div className="adm-loading"><div className="spinner" />Loading...</div>}
      </Modal>
    );
  }

  const u = d.user;
  const isAdmin = u.role === 'admin';

  return (
    <Modal
      wide
      onClose={onClose}
      title={<span className="adm-title-row"><span className={`adm-online ${u.online ? 'on' : ''}`} />{u.username} <Badge value={u.role} /> <Badge value={u.status} />{u.locked && <Badge tone="bad">locked</Badge>}</span>}
      subtitle={`User #${u.id} · signed up ${fmtTime(u.created_at)}`}
    >
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {msg && <div className="adm-success">{msg}</div>}

      <div className="adm-stats small">
        <Stat label="Queries" value={u.query_count} sub={`${u.success_count} ok · ${u.infeasible_count} infeasible`} />
        <Stat label="Success rate" value={fmtPct(u.success_rate)} />
        <Stat label="Errors" value={u.error_count} tone={u.error_count ? 'bad' : ''} />
        <Stat label="Avg pipeline time" value={fmtMs(d.latency.avg)} sub={`p95 ${fmtMs(d.latency.p95)}`} />
        <Stat label="Logins" value={u.login_count} sub={`${u.failed_login_count} failed`} />
        <Stat label="Active sessions" value={u.active_sessions} sub={u.online ? 'online now' : `seen ${fmtAgo(u.last_seen_at)}`} tone={u.online ? 'good' : ''} />
      </div>

      <div className="adm-kv">
        <div><span>Last login</span>{fmtTime(u.last_login_at)}</div>
        <div><span>Last seen</span>{fmtTime(u.last_seen_at)}</div>
        <div><span>Last query</span>{fmtTime(u.last_query_at)}</div>
        <div><span>Password last changed</span>{fmtTime(u.password_changed_at)}</div>
        <div><span>Failed attempts (current streak)</span>{u.failed_attempts}{u.locked ? ` · locked until ${fmtTime(u.locked_until)}` : ''}</div>
        <div><span>Signup IP</span>{u.signup_ip || '—'}</div>
        <div className="full"><span>Signup device</span>{u.signup_user_agent || '—'}</div>
        {d.task_breakdown.length > 0 && (
          <div className="full"><span>Workloads requested</span>{d.task_breakdown.map(t => `${t.label.replace(/_/g, ' ')} (${t.count})`).join(', ')}</div>
        )}
      </div>

      {isAdmin ? (
        <div className="adm-note protected"><ShieldCheck size={14} />Admin accounts are protected - they cannot be suspended, logged out, reset or deleted from this panel.</div>
      ) : (
        <div className="adm-actions">
          {u.status === 'active'
            ? <button className="adm-btn warn" disabled={busy} onClick={() => setConfirming('suspend')}><Ban size={14} />Suspend</button>
            : <button className="adm-btn good" disabled={busy} onClick={() => run('Account reactivated', `/api/admin/users/${u.id}/status`, 'POST', { status: 'active' })}><UserCheck size={14} />Reactivate</button>}
          <button className="adm-btn" disabled={busy || !u.active_sessions} onClick={() => setConfirming('logout')}><Power size={14} />Force log out</button>
          <button className="adm-btn" disabled={busy || (!u.locked && !u.failed_attempts)} onClick={() => run('Account unlocked', `/api/admin/users/${u.id}/unlock`)}><Unlock size={14} />Unlock</button>
          <button className="adm-btn" disabled={busy} onClick={() => setConfirming(confirming === 'reset' ? null : 'reset')}><KeyRound size={14} />Reset password</button>
          <button className="adm-btn bad" disabled={busy} onClick={() => setConfirming(confirming === 'delete' ? null : 'delete')}><Trash2 size={14} />Delete account</button>
        </div>
      )}

      {confirming === 'suspend' && (
        <div className="adm-confirm">
          <span>Suspend <strong>{u.username}</strong>? They will be logged out immediately and cannot log in until reactivated.</span>
          <button className="adm-btn warn" disabled={busy} onClick={() => run('Account suspended', `/api/admin/users/${u.id}/status`, 'POST', { status: 'suspended' })}>Suspend</button>
          <button className="adm-btn ghost" onClick={() => setConfirming(null)}>Cancel</button>
        </div>
      )}
      {confirming === 'logout' && (
        <div className="adm-confirm">
          <span>End all {u.active_sessions} session(s) of <strong>{u.username}</strong>? They can log in again.</span>
          <button className="adm-btn" disabled={busy} onClick={() => run('Logged out', `/api/admin/users/${u.id}/force-logout`)}>End sessions</button>
          <button className="adm-btn ghost" onClick={() => setConfirming(null)}>Cancel</button>
        </div>
      )}
      {confirming === 'reset' && (
        <div className="adm-confirm column">
          <span>Set a new password for <strong>{u.username}</strong> (same rules as signup). Their sessions will be ended.</span>
          <div className="adm-inline-form">
            <input type="password" placeholder="New password" value={pw.a} onChange={(e) => setPw({ ...pw, a: e.target.value })} autoComplete="new-password" />
            <input type="password" placeholder="Confirm new password" value={pw.b} onChange={(e) => setPw({ ...pw, b: e.target.value })} autoComplete="new-password" />
            <button className="adm-btn" disabled={busy || !pw.a || pw.a !== pw.b}
              onClick={() => run('Password reset', `/api/admin/users/${u.id}/reset-password`, 'POST', { new_password: pw.a, confirm_password: pw.b })}>Save</button>
            <button className="adm-btn ghost" onClick={() => setConfirming(null)}>Cancel</button>
          </div>
        </div>
      )}
      {confirming === 'delete' && (
        <div className="adm-confirm column bad">
          <span>Permanently delete <strong>{u.username}</strong>? This cannot be undone. Their past queries and login history stay in the logs. Type the username to confirm.</span>
          <div className="adm-inline-form">
            <input placeholder={u.username} value={delName} onChange={(e) => setDelName(e.target.value)} />
            <button className="adm-btn bad" disabled={busy || delName.toLowerCase() !== u.username.toLowerCase()}
              onClick={() => run('Account deleted', `/api/admin/users/${u.id}`, 'DELETE', { confirm_username: delName })}>Delete permanently</button>
            <button className="adm-btn ghost" onClick={() => setConfirming(null)}>Cancel</button>
          </div>
        </div>
      )}

      <div className="adm-subtabs">
        {[['queries', `Queries (${d.queries.length})`], ['logins', `Login history (${d.logins.length})`],
          ['sessions', `Sessions (${d.sessions.length})`], ['actions', `Admin actions (${d.admin_actions.length})`]].map(([k, l]) => (
          <button key={k} className={sub === k ? 'active' : ''} onClick={() => setSub(k)}>{l}</button>
        ))}
      </div>

      <div className="adm-table-wrap">
        {sub === 'queries' && (d.queries.length === 0 ? <Empty>This user has not run any queries.</Empty> : (
          <table className="adm-table compact">
            <thead><tr><th>Time</th><th>Prompt</th><th>Status</th><th>Task</th><th>Nodes</th><th>Topology</th><th>Algorithm</th><th>Time</th></tr></thead>
            <tbody>
              {d.queries.map(q => (
                <tr key={q.id} className="clickable" onClick={() => onOpenQuery(q.id)}>
                  <td className="nowrap">{fmtTime(q.created_at)}</td>
                  <td className="adm-prompt-cell" title={q.prompt}>{q.prompt || <em>(empty)</em>}</td>
                  <td><Badge value={q.status} /></td><td>{q.task || '—'}</td><td>{q.n_nodes ?? '—'}</td>
                  <td>{q.topology || '—'}</td><td>{q.algorithm ? algName(q.algorithm) : '—'}</td><td className="nowrap">{fmtMs(q.total_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ))}
        {sub === 'logins' && (d.logins.length === 0 ? <Empty>No login events.</Empty> : (
          <table className="adm-table compact">
            <thead><tr><th>Time</th><th>Event</th><th>Detail</th><th>IP</th><th>Device</th></tr></thead>
            <tbody>
              {d.logins.map(e => (
                <tr key={e.id}><td className="nowrap">{fmtTime(e.created_at)}</td><td><Badge value={e.event} /></td>
                  <td>{e.detail || '—'}</td><td>{e.ip || '—'}</td><td title={e.user_agent}>{shortUA(e.user_agent)}</td></tr>
              ))}
            </tbody>
          </table>
        ))}
        {sub === 'sessions' && (d.sessions.length === 0 ? <Empty>No sessions.</Empty> : (
          <table className="adm-table compact">
            <thead><tr><th>Started</th><th>Last seen</th><th>Expires</th><th>State</th><th>IP</th><th>Device</th><th>Ended because</th></tr></thead>
            <tbody>
              {d.sessions.map(s => (
                <tr key={s.id}><td className="nowrap">{fmtTime(s.created_at)}</td><td>{fmtAgo(s.last_seen_at)}</td>
                  <td className="nowrap">{fmtTime(s.expires_at)}</td><td><Badge value={s.state} /></td><td>{s.ip || '—'}</td>
                  <td title={s.user_agent}>{shortUA(s.user_agent)}</td><td>{(s.revoke_reason || '—').replace(/_/g, ' ')}</td></tr>
              ))}
            </tbody>
          </table>
        ))}
        {sub === 'actions' && (d.admin_actions.length === 0 ? <Empty>No admin actions on this account.</Empty> : (
          <table className="adm-table compact">
            <thead><tr><th>Time</th><th>Admin</th><th>Action</th><th>Detail</th></tr></thead>
            <tbody>
              {d.admin_actions.map(a => (
                <tr key={a.id}><td className="nowrap">{fmtTime(a.created_at)}</td><td>{a.admin_username}</td>
                  <td>{a.action.replace(/_/g, ' ')}</td><td>{a.detail || '—'}</td></tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>
    </Modal>
  );
}

/* ------------------------------------------------------------------ */
/* Queries tab + detail                                                */
/* ------------------------------------------------------------------ */
const PAGE = 25;

function QueriesTab({ api, refreshKey, onOpenQuery }) {
  const [data, setData] = useState(null);
  const [f, setF] = useState({ search: '', status: '', task: '', topology: '', algorithm: '' });
  const [searchDraft, setSearchDraft] = useState('');
  const [offset, setOffset] = useState(0);
  const [err, setErr] = useState('');

  useEffect(() => {
    const t = setTimeout(() => { setF(prev => ({ ...prev, search: searchDraft })); setOffset(0); }, 300);
    return () => clearTimeout(t);
  }, [searchDraft]);

  useEffect(() => {
    const q = new URLSearchParams({ ...f, limit: PAGE, offset });
    api(`/api/admin/queries?${q}`).then(d => { setData(d); setErr(''); }).catch(e => setErr(e.message));
  }, [api, refreshKey, f, offset]);

  const setFilter = (k, v) => { setF(prev => ({ ...prev, [k]: v })); setOffset(0); };
  const opts = data?.filters || {};

  return (
    <Panel title="All pipeline queries" actions={<a className="adm-btn ghost" href="/api/admin/export/queries.csv"><Download size={14} />CSV</a>}>
      <div className="adm-toolbar">
        <div className="adm-search"><Search size={14} />
          <input placeholder="Search prompt, username or error..." value={searchDraft} onChange={(e) => setSearchDraft(e.target.value)} />
        </div>
        {['status', 'task', 'topology', 'algorithm'].map(k => (
          <select key={k} value={f[k]} onChange={(e) => setFilter(k, e.target.value)}>
            <option value="">{`All ${k === 'status' ? 'outcomes' : k === 'task' ? 'workloads' : k === 'topology' ? 'topologies' : 'algorithms'}`}</option>
            {(opts[k] || []).map(v => <option key={v} value={v}>{k === 'algorithm' ? algName(v) : String(v).replace(/_/g, ' ')}</option>)}
          </select>
        ))}
      </div>
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {!data ? <div className="adm-loading"><div className="spinner" />Loading...</div> : data.queries.length === 0 ? <Empty>No queries match.</Empty> : (
        <>
          <div className="adm-table-wrap">
            <table className="adm-table">
              <thead>
                <tr><th>Time</th><th>User</th><th>Prompt</th><th>Outcome</th><th>Workload</th><th>Nodes</th><th>Topology</th><th>Algorithm</th><th>Pipeline</th></tr>
              </thead>
              <tbody>
                {data.queries.map(q => (
                  <tr key={q.id} className="clickable" onClick={() => onOpenQuery(q.id)}>
                    <td className="nowrap" title={fmtTime(q.created_at)}>{fmtTime(q.created_at)}</td>
                    <td><strong>{q.username || '—'}</strong></td>
                    <td className="adm-prompt-cell" title={q.prompt}>{q.prompt || <em>(empty)</em>}</td>
                    <td><Badge value={q.status} /></td>
                    <td>{q.task ? q.task.replace(/_/g, ' ') : '—'}</td>
                    <td>{q.n_nodes ?? '—'}</td>
                    <td>{q.topology || '—'}</td>
                    <td>{q.algorithm ? algName(q.algorithm) : '—'}</td>
                    <td className="nowrap">{fmtMs(q.total_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager total={data.total} limit={PAGE} offset={offset} onChange={setOffset} />
        </>
      )}
    </Panel>
  );
}

function QueryDetailModal({ queryId, api, onClose, onOpenUser }) {
  const [q, setQ] = useState(null);
  const [err, setErr] = useState('');
  const [show, setShow] = useState(null);

  useEffect(() => {
    api(`/api/admin/queries/${queryId}`).then(d => setQ(d.query)).catch(e => setErr(e.message));
  }, [api, queryId]);

  const r = q?.response || {};
  const code = r?.model2?.code;
  const counts = q?.node_type_counts ? Object.entries(q.node_type_counts).map(([k, v]) => `${v}× ${k}`).join(', ') : '—';

  return (
    <Modal wide onClose={onClose} title={`Query #${queryId}`} subtitle={q ? `${q.username || 'unknown user'} · ${fmtTime(q.created_at)}` : ''}>
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {!q && !err && <div className="adm-loading"><div className="spinner" />Loading...</div>}
      {q && (
        <>
          <div className="adm-prompt-box">{q.prompt || <em>(empty prompt)</em>}</div>
          {q.error_message && (
            <div className={q.status === 'infeasible' ? 'adm-note warn' : 'adm-error'}>
              <AlertTriangle size={16} />{q.status === 'infeasible' ? 'Infeasible: ' : ''}{q.error_message}
            </div>
          )}
          <div className="adm-kv">
            <div><span>User</span>{q.user_id ? <button className="adm-link" onClick={() => onOpenUser(q.user_id)}>{q.username}</button> : (q.username || '—')}</div>
            <div><span>Outcome</span><Badge value={q.status} /> <span className="muted"> HTTP {q.http_status}</span></div>
            <div><span>Workload</span>{q.task ? q.task.replace(/_/g, ' ') : '—'}</div>
            <div><span>Cluster</span>{q.n_nodes ?? '—'} node(s) · {counts}</div>
            <div><span>Planning status</span>{q.planning_status || '—'}</div>
            <div><span>Topology</span>{q.topology || '—'}</div>
            <div><span>Algorithm</span>{q.algorithm ? algName(q.algorithm) : '—'}</div>
            <div><span>Timings</span>M1 {fmtMs(q.model1_ms)} · Topo {fmtMs(q.topology_ms)} · M2 {fmtMs(q.model2_ms)} · total {fmtMs(q.total_ms)}</div>
            <div><span>Server round trip</span>{fmtMs(q.server_ms)}</div>
            <div><span>IP</span>{q.ip || '—'}</div>
            <div className="full"><span>Device</span>{q.user_agent || '—'}</div>
          </div>
          <div className="adm-actions">
            {code && <button className={`adm-btn ${show === 'code' ? 'active' : ''}`} onClick={() => setShow(show === 'code' ? null : 'code')}><Code2 size={14} />Generated router code</button>}
            <button className={`adm-btn ${show === 'json' ? 'active' : ''}`} onClick={() => setShow(show === 'json' ? null : 'json')}><FileJson size={14} />Full pipeline response (JSON)</button>
            {r?.traceback && <button className={`adm-btn bad ${show === 'tb' ? 'active' : ''}`} onClick={() => setShow(show === 'tb' ? null : 'tb')}><AlertTriangle size={14} />Error traceback</button>}
          </div>
          {show === 'code' && <pre className="adm-pre">{code}</pre>}
          {show === 'json' && <pre className="adm-pre">{JSON.stringify(r, null, 2)}</pre>}
          {show === 'tb' && <pre className="adm-pre bad">{r.traceback}</pre>}
        </>
      )}
    </Modal>
  );
}

/* ------------------------------------------------------------------ */
/* Login activity, sessions, audit, system                             */
/* ------------------------------------------------------------------ */
function LoginsTab({ api, refreshKey, onOpenUser }) {
  const [data, setData] = useState(null);
  const [event, setEvent] = useState('');
  const [searchDraft, setSearchDraft] = useState('');
  const [search, setSearch] = useState('');
  const [offset, setOffset] = useState(0);
  const [err, setErr] = useState('');

  useEffect(() => { const t = setTimeout(() => { setSearch(searchDraft); setOffset(0); }, 300); return () => clearTimeout(t); }, [searchDraft]);
  useEffect(() => {
    api(`/api/admin/logins?${new URLSearchParams({ event, search, limit: PAGE, offset })}`)
      .then(d => { setData(d); setErr(''); }).catch(e => setErr(e.message));
  }, [api, refreshKey, event, search, offset]);

  return (
    <Panel title="Login & signup activity" actions={<a className="adm-btn ghost" href="/api/admin/export/logins.csv"><Download size={14} />CSV</a>}>
      <div className="adm-toolbar">
        <div className="adm-search"><Search size={14} />
          <input placeholder="Search username, IP or detail..." value={searchDraft} onChange={(e) => setSearchDraft(e.target.value)} />
        </div>
        <select value={event} onChange={(e) => { setEvent(e.target.value); setOffset(0); }}>
          <option value="">All events</option>
          {(data?.event_types || []).map(t => <option key={t} value={t}>{t.replace(/_/g, ' ')}</option>)}
        </select>
      </div>
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {!data ? <div className="adm-loading"><div className="spinner" />Loading...</div> : data.events.length === 0 ? <Empty>No events.</Empty> : (
        <>
          <div className="adm-table-wrap">
            <table className="adm-table">
              <thead><tr><th>Time</th><th>Username</th><th>Event</th><th>Detail</th><th>IP</th><th>Device</th></tr></thead>
              <tbody>
                {data.events.map(e => (
                  <tr key={e.id} className={e.user_id ? 'clickable' : ''} onClick={() => e.user_id && onOpenUser(e.user_id)}>
                    <td className="nowrap">{fmtTime(e.created_at)}</td>
                    <td><strong>{e.username || '—'}</strong>{!e.user_id && e.event === 'login_failed' && <span className="muted"> (no such user)</span>}</td>
                    <td><Badge value={e.event} /></td><td>{e.detail || '—'}</td><td>{e.ip || '—'}</td>
                    <td title={e.user_agent}>{shortUA(e.user_agent)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager total={data.total} limit={PAGE} offset={offset} onChange={setOffset} />
        </>
      )}
    </Panel>
  );
}

function SessionsTab({ api, refreshKey, onOpenUser }) {
  const [rows, setRows] = useState(null);
  const [activeOnly, setActiveOnly] = useState(true);
  const [err, setErr] = useState('');
  const [tick, setTick] = useState(0);

  useEffect(() => {
    api(`/api/admin/sessions?active_only=${activeOnly ? 1 : 0}`).then(d => { setRows(d.sessions); setErr(''); }).catch(e => setErr(e.message));
  }, [api, refreshKey, activeOnly, tick]);

  const revoke = async (id) => {
    try { await api(`/api/admin/sessions/${id}/revoke`, { method: 'POST' }); setTick(t => t + 1); }
    catch (e) { setErr(e.message); }
  };

  return (
    <Panel
      title={`Sessions ${rows ? `(${rows.length})` : ''}`}
      actions={<>
        <label className="adm-check"><input type="checkbox" checked={activeOnly} onChange={(e) => setActiveOnly(e.target.checked)} />Active only</label>
        <a className="adm-btn ghost" href="/api/admin/export/sessions.csv"><Download size={14} />CSV</a>
      </>}
    >
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {!rows ? <div className="adm-loading"><div className="spinner" />Loading...</div> : rows.length === 0 ? <Empty>No sessions.</Empty> : (
        <div className="adm-table-wrap">
          <table className="adm-table">
            <thead><tr><th>User</th><th>State</th><th>Started</th><th>Last seen</th><th>Expires</th><th>IP</th><th>Device</th><th></th></tr></thead>
            <tbody>
              {rows.map(s => (
                <tr key={s.id}>
                  <td><button className="adm-link" onClick={() => onOpenUser(s.user_id)}>{s.username}</button>{s.is_current && <span className="muted"> (you, this browser)</span>}</td>
                  <td><Badge value={s.state} /></td>
                  <td className="nowrap">{fmtTime(s.created_at)}</td>
                  <td>{fmtAgo(s.last_seen_at)}</td>
                  <td className="nowrap">{fmtTime(s.expires_at)}</td>
                  <td>{s.ip || '—'}</td>
                  <td title={s.user_agent}>{shortUA(s.user_agent)}</td>
                  <td>{!s.revoked_at && !s.is_current && s.state !== 'expired' && (
                    <button className="adm-btn small" onClick={() => revoke(s.id)}><Power size={12} />End</button>
                  )}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

function AuditTab({ api, refreshKey, onOpenUser }) {
  const [data, setData] = useState(null);
  const [offset, setOffset] = useState(0);
  const [err, setErr] = useState('');
  useEffect(() => {
    api(`/api/admin/audit?limit=${PAGE}&offset=${offset}`).then(d => { setData(d); setErr(''); }).catch(e => setErr(e.message));
  }, [api, refreshKey, offset]);
  return (
    <Panel title="Admin audit log" actions={<a className="adm-btn ghost" href="/api/admin/export/audit.csv"><Download size={14} />CSV</a>}>
      <div className="adm-note">Every action taken from this panel is recorded here and cannot be edited.</div>
      {err && <div className="adm-error"><AlertTriangle size={16} />{err}</div>}
      {!data ? <div className="adm-loading"><div className="spinner" />Loading...</div> : data.entries.length === 0 ? <Empty>No admin actions yet.</Empty> : (
        <>
          <div className="adm-table-wrap">
            <table className="adm-table">
              <thead><tr><th>Time</th><th>Admin</th><th>Action</th><th>Target</th><th>Detail</th><th>IP</th></tr></thead>
              <tbody>
                {data.entries.map(a => (
                  <tr key={a.id}>
                    <td className="nowrap">{fmtTime(a.created_at)}</td><td>{a.admin_username}</td>
                    <td><strong>{a.action.replace(/_/g, ' ')}</strong></td>
                    <td>{a.target_user_id && a.action !== 'delete_user'
                      ? <button className="adm-link" onClick={() => onOpenUser(a.target_user_id)}>{a.target_username}</button>
                      : (a.target_username || '—')}</td>
                    <td>{a.detail || '—'}</td><td>{a.ip || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager total={data.total} limit={PAGE} offset={offset} onChange={setOffset} />
        </>
      )}
    </Panel>
  );
}

function SystemTab({ api, refreshKey, onOpenQuery }) {
  const [s, setS] = useState(null);
  const [err, setErr] = useState('');
  useEffect(() => { api('/api/admin/system').then(d => { setS(d); setErr(''); }).catch(e => setErr(e.message)); }, [api, refreshKey]);
  if (err) return <div className="adm-error"><AlertTriangle size={16} />{err}</div>;
  if (!s) return <div className="adm-loading"><div className="spinner" />Loading...</div>;
  const ph = s.pipeline_health;
  return (
    <div className="adm-stack">
      <div className="adm-stats">
        <Stat label="Server uptime" value={fmtDuration(s.server.uptime_seconds)} sub={`since ${fmtTime(s.server.started_at)}`} tone="good" />
        <Stat label="Queries (last hour)" value={ph.queries_last_hour} />
        <Stat label="Pipeline errors (1h / 24h)" value={`${ph.errors_last_hour} / ${ph.errors_last_24h}`} tone={ph.errors_last_hour ? 'bad' : ''} />
        <Stat label="Database size" value={fmtBytes(s.database.size_bytes)} sub={`SQLite ${s.database.sqlite_version}`} />
      </div>
      {ph.last_error && (
        <Panel title="Most recent pipeline error">
          <div className="adm-error clickable" onClick={() => onOpenQuery(ph.last_error.id)}>
            <AlertTriangle size={16} />
            <div><strong>{fmtTime(ph.last_error.created_at)} · {ph.last_error.username}</strong><div>{ph.last_error.error_message}</div>
              <div className="muted">“{ph.last_error.prompt}” — click for details</div></div>
          </div>
        </Panel>
      )}
      <div className="adm-grid-2">
        <Panel title="Server">
          <div className="adm-kv single">
            <div><span>Python</span>{s.server.python}</div>
            <div><span>Platform</span>{s.server.platform}</div>
            <div><span>Process ID</span>{s.server.pid}</div>
            <div><span>Peak memory</span>{s.server.peak_memory_mb ? `${s.server.peak_memory_mb} MB` : 'n/a on this OS'}</div>
          </div>
        </Panel>
        <Panel title="Models loaded">
          <div className="adm-kv single">
            <div><span>Model 1</span>{s.models.model1}</div>
            <div><span>Topology predictor</span>{s.models.topology_predictor}</div>
            <div><span>Model 2</span>{s.models.model2}</div>
          </div>
        </Panel>
        <Panel title="Database">
          <div className="adm-kv single">
            <div><span>File</span><code>{s.database.path}</code></div>
            {Object.entries(s.database.tables).map(([t, c]) => <div key={t}><span>{t}</span>{fmtNum(c)} rows</div>)}
          </div>
          <div className="adm-actions">
            {['users', 'queries', 'logins', 'sessions', 'audit'].map(n => (
              <a key={n} className="adm-btn ghost small" href={`/api/admin/export/${n}.csv`}><Download size={12} />{n}.csv</a>
            ))}
          </div>
        </Panel>
        <Panel title="Packages & security settings">
          <div className="adm-kv single">
            {Object.entries(s.packages).map(([p, v]) => <div key={p}><span>{p}</span>{v || 'not found'}</div>)}
            <div><span>Session lifetime</span>{s.security_settings.session_lifetime_days} days</div>
            <div><span>Lockout</span>{s.security_settings.max_failed_attempts} failed attempts → {s.security_settings.lockout_minutes} min</div>
            <div><span>“Online” means</span>seen in the last {s.security_settings.online_window_seconds / 60} min</div>
            <div><span>Passwords</span>{s.security_settings.password_storage}</div>
          </div>
        </Panel>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Dashboard shell                                                     */
/* ------------------------------------------------------------------ */
const TABS = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'users', label: 'Users', icon: Users },
  { key: 'queries', label: 'Queries', icon: ListChecks },
  { key: 'logins', label: 'Login activity', icon: KeyRound },
  { key: 'sessions', label: 'Sessions', icon: MonitorSmartphone },
  { key: 'audit', label: 'Audit log', icon: ScrollText },
  { key: 'system', label: 'System', icon: Cpu }
];

export default function AdminDashboard({ user, onLogout, onOpenApp, onSessionExpired }) {
  const [tab, setTab] = useState(() => {
    try { return localStorage.getItem('predibal_admin_tab') || 'overview'; } catch { return 'overview'; }
  });
  const [refreshKey, setRefreshKey] = useState(0);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [lastRefresh, setLastRefresh] = useState(new Date());
  const [openUser, setOpenUser] = useState(null);
  const [openQuery, setOpenQuery] = useState(null);
  const expiredRef = useRef(onSessionExpired);
  expiredRef.current = onSessionExpired;

  useEffect(() => { try { localStorage.setItem('predibal_admin_tab', tab); } catch { /* ignore */ } }, [tab]);

  const api = useCallback(async (path, opts = {}) => {
    const res = await fetch(path, { ...opts, headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) } });
    if (res.status === 401) { expiredRef.current?.(); throw new Error('Session expired.'); }
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.success === false) throw new Error(data.error || `Request failed (HTTP ${res.status})`);
    return data;
  }, []);

  const refresh = useCallback(() => { setRefreshKey(k => k + 1); setLastRefresh(new Date()); }, []);

  useEffect(() => {
    if (!autoRefresh) return undefined;
    const t = setInterval(refresh, 15000);
    return () => clearInterval(t);
  }, [autoRefresh, refresh]);

  const tabProps = { api, refreshKey, onOpenUser: setOpenUser, onOpenQuery: setOpenQuery };

  return (
    <div className="adm-shell">
      <header className="app-header">
        <div className="header-brand" onClick={onOpenApp} title="Back to the main app">
          <div className="brand-icon"><Server size={20} color="#fff" /></div>
          <div style={{ display: 'flex', alignItems: 'center' }}>
            <span className="brand-title">Predibal AI</span>
            <span className="brand-badge adm-badge-admin">Admin Panel</span>
          </div>
        </div>
        <div className="header-actions">
          <label className="adm-check" title="Reload the current tab every 15 seconds">
            <input type="checkbox" checked={autoRefresh} onChange={(e) => setAutoRefresh(e.target.checked)} />Live (15s)
          </label>
          <button className="new-chat-btn" onClick={refresh} title={`Last refreshed ${lastRefresh.toLocaleTimeString()}`}><RefreshCw size={14} /><span>Refresh</span></button>
          <button className="new-chat-btn" onClick={onOpenApp}><ArrowLeft size={14} /><span>Open app</span></button>
          <div className="user-chip admin"><ShieldCheck size={14} /><span>{user.username}</span></div>
          <button className="new-chat-btn" onClick={onLogout}><LogOut size={14} /><span>Log out</span></button>
        </div>
      </header>

      <div className="adm-body">
        <nav className="adm-nav">
          {TABS.map(t => (
            <button key={t.key} className={tab === t.key ? 'active' : ''} onClick={() => setTab(t.key)}>
              <t.icon size={16} /><span>{t.label}</span>
            </button>
          ))}
        </nav>
        <main className="adm-main">
          <div className="adm-main-head">
            <h1>{TABS.find(t => t.key === tab)?.label}</h1>
            <span className="muted">Updated {lastRefresh.toLocaleTimeString()}</span>
          </div>
          {tab === 'overview' && <OverviewTab {...tabProps} />}
          {tab === 'users' && <UsersTab {...tabProps} />}
          {tab === 'queries' && <QueriesTab {...tabProps} />}
          {tab === 'logins' && <LoginsTab {...tabProps} />}
          {tab === 'sessions' && <SessionsTab {...tabProps} />}
          {tab === 'audit' && <AuditTab {...tabProps} />}
          {tab === 'system' && <SystemTab {...tabProps} />}
        </main>
      </div>

      {openUser && (
        <UserDetailModal
          key={openUser}
          userId={openUser}
          api={api}
          onClose={() => setOpenUser(null)}
          onChanged={refresh}
          onOpenQuery={(id) => setOpenQuery(id)}
        />
      )}
      {openQuery && (
        <QueryDetailModal
          key={`q${openQuery}`}
          queryId={openQuery}
          api={api}
          onClose={() => setOpenQuery(null)}
          onOpenUser={(id) => { setOpenQuery(null); setOpenUser(id); }}
        />
      )}
    </div>
  );
}
