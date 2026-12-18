"""
Predibal - admin monitoring API (every route requires the admin role).

  GET    /api/admin/overview                 KPIs, daily activity, distributions, latency, live feed
  GET    /api/admin/users                    all users with activity stats
  GET    /api/admin/users/<id>               one user: profile, stats, queries, logins, sessions, admin actions
  POST   /api/admin/users/<id>/status        {"status": "active" | "suspended"}
  POST   /api/admin/users/<id>/force-logout  end every session of that user
  POST   /api/admin/users/<id>/unlock        clear a failed-login lockout
  POST   /api/admin/users/<id>/reset-password {"new_password": "...", "confirm_password": "..."}
  DELETE /api/admin/users/<id>               {"confirm_username": "..."}
  GET    /api/admin/queries                  every pipeline query (filters + pagination)
  GET    /api/admin/queries/<id>             one query incl. the full pipeline response
  GET    /api/admin/logins                   signups / logins / failures / lockouts / logouts
  GET    /api/admin/sessions                 sessions (active or all)
  POST   /api/admin/sessions/<id>/revoke     end one session
  GET    /api/admin/audit                    log of every admin action
  GET    /api/admin/system                   server, database and model status
  GET    /api/admin/export/<table>.csv       CSV export (users, queries, logins, sessions, audit)
"""

import io
import os
import csv
import json
import sys
import platform
from datetime import datetime, timedelta, timezone

from flask import Blueprint, request, jsonify, Response
from werkzeug.security import generate_password_hash

from auth_db import (
    get_db, rows_to_dicts, admin_required, load_current_session, client_ip,
    utcnow, ts, parse_ts, validate_password, revoke_user_sessions,
    DB_PATH, SERVER_STARTED_AT, ONLINE_WINDOW_SECONDS, MAX_FAILED_ATTEMPTS, LOCKOUT_MINUTES, SESSION_TTL_DAYS,
)

admin_bp = Blueprint("admin", __name__, url_prefix="/api/admin")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _int_arg(name, default, lo=None, hi=None):
    try:
        v = int(request.args.get(name, default))
    except (TypeError, ValueError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def _tz_minutes():
    """Viewer's UTC offset in minutes (sent by the dashboard) so daily charts use local days."""
    return _int_arg("tz_offset_min", 0, -840, 840)


def _percentile(values, pct):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def _latency_stats(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return {"avg": None, "p50": None, "p95": None, "max": None, "count": 0}
    return {
        "avg": round(sum(vals) / len(vals), 2),
        "p50": _percentile(vals, 50),
        "p95": _percentile(vals, 95),
        "max": round(max(vals), 2),
        "count": len(vals),
    }


def _audit(db, action, target_id=None, target_username=None, detail=None):
    admin = load_current_session()["user"]
    db.execute(
        "INSERT INTO admin_audit (admin_id, admin_username, action, target_user_id, target_username, detail, ip, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (admin["id"], admin["username"], action, target_id, target_username, detail, client_ip(), ts()),
    )


def _get_target_user(db, user_id):
    """Fetch a user an admin action is aimed at. Admin accounts are protected from these actions."""
    row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        return None, (jsonify({"success": False, "error": "User not found."}), 404)
    if row["role"] == "admin":
        return None, (jsonify({"success": False, "error": "Admin accounts are protected from this action."}), 403)
    return row, None


def _daily_series(db, table, where_sql, params, tz_min, days=14, split_col=None):
    """Counts per local day for the last `days` days (optionally split by a column)."""
    now = utcnow()
    local_today = (now + timedelta(minutes=tz_min)).date()
    day_list = [(local_today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
    first = datetime.fromisoformat(day_list[0]).replace(tzinfo=timezone.utc) - timedelta(minutes=tz_min)
    modifier = f"{tz_min:+d} minutes"
    group_cols = "d" + (f", {split_col}" if split_col else "")
    select_split = f", {split_col} AS k" if split_col else ""
    sql = (f"SELECT date(created_at, ?) AS d{select_split}, COUNT(*) AS c FROM {table} "
           f"WHERE created_at >= ? {('AND ' + where_sql) if where_sql else ''} GROUP BY {group_cols}")
    rows = db.execute(sql, (modifier, ts(first), *params)).fetchall()
    out = {d: ({} if split_col else 0) for d in day_list}
    for r in rows:
        if r["d"] not in out:
            continue
        if split_col:
            out[r["d"]][r["k"] or "unknown"] = r["c"]
        else:
            out[r["d"]] = r["c"]
    return [{"day": d, **(v if split_col else {"count": v})} for d, v in out.items()]


def _distribution(db, col, limit=12):
    rows = db.execute(
        f"SELECT {col} AS k, COUNT(*) AS c FROM queries WHERE {col} IS NOT NULL GROUP BY {col} "
        f"ORDER BY c DESC LIMIT ?", (limit,)
    ).fetchall()
    return [{"label": str(r["k"]), "count": r["c"]} for r in rows]


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
@admin_bp.get("/overview")
@admin_required
def overview():
    db = get_db()
    now = utcnow()
    nowts = ts(now)
    d1 = ts(now - timedelta(days=1))
    d7 = ts(now - timedelta(days=7))
    online_cut = ts(now - timedelta(seconds=ONLINE_WINDOW_SECONDS))
    tz_min = _tz_minutes()

    def one(sql, *params):
        return db.execute(sql, params).fetchone()[0] or 0

    users = {
        "total": one("SELECT COUNT(*) FROM users"),
        "regular": one("SELECT COUNT(*) FROM users WHERE role = 'user'"),
        "admins": one("SELECT COUNT(*) FROM users WHERE role = 'admin'"),
        "suspended": one("SELECT COUNT(*) FROM users WHERE status = 'suspended'"),
        "locked": one("SELECT COUNT(*) FROM users WHERE locked_until > ?", nowts),
        "new_24h": one("SELECT COUNT(*) FROM users WHERE role = 'user' AND created_at >= ?", d1),
        "new_7d": one("SELECT COUNT(*) FROM users WHERE role = 'user' AND created_at >= ?", d7),
        "online_now": one("SELECT COUNT(DISTINCT user_id) FROM sessions WHERE revoked_at IS NULL "
                          "AND expires_at > ? AND last_seen_at >= ?", nowts, online_cut),
        "active_7d": one("SELECT COUNT(DISTINCT user_id) FROM queries WHERE created_at >= ? "
                         "AND user_id IS NOT NULL", d7),
    }
    sessions = {
        "active": one("SELECT COUNT(*) FROM sessions WHERE revoked_at IS NULL AND expires_at > ?", nowts),
    }

    status_all = {r["status"]: r["c"] for r in db.execute(
        "SELECT status, COUNT(*) AS c FROM queries GROUP BY status")}
    status_24h = {r["status"]: r["c"] for r in db.execute(
        "SELECT status, COUNT(*) AS c FROM queries WHERE created_at >= ? GROUP BY status", (d1,))}
    total_q = sum(status_all.values())
    queries = {
        "total": total_q,
        "last_24h": sum(status_24h.values()),
        "by_status": status_all,
        "by_status_24h": status_24h,
        "success_rate": round(100.0 * status_all.get("success", 0) / total_q, 1) if total_q else None,
        "error_rate": round(100.0 * status_all.get("error", 0) / total_q, 1) if total_q else None,
        "avg_per_active_user": round(total_q / max(1, one("SELECT COUNT(DISTINCT user_id) FROM queries "
                                                          "WHERE user_id IS NOT NULL")), 1) if total_q else 0,
    }

    lat_rows = db.execute(
        "SELECT model1_ms, topology_ms, model2_ms, total_ms, server_ms FROM queries "
        "WHERE status IN ('success', 'infeasible') ORDER BY id DESC LIMIT 2000").fetchall()
    latency = {col: _latency_stats([r[col] for r in lat_rows])
               for col in ("model1_ms", "topology_ms", "model2_ms", "total_ms", "server_ms")}

    security = {
        "logins_24h": one("SELECT COUNT(*) FROM login_events WHERE event = 'login_success' AND created_at >= ?", d1),
        "failed_logins_24h": one("SELECT COUNT(*) FROM login_events WHERE event = 'login_failed' "
                                 "AND created_at >= ?", d1),
        "lockouts_24h": one("SELECT COUNT(*) FROM login_events WHERE event = 'account_locked' "
                            "AND created_at >= ?", d1),
        "blocked_24h": one("SELECT COUNT(*) FROM login_events WHERE event = 'login_blocked' "
                           "AND created_at >= ?", d1),
        "unknown_username_24h": one("SELECT COUNT(*) FROM login_events WHERE event = 'login_failed' "
                                    "AND user_id IS NULL AND created_at >= ?", d1),
    }

    daily = {
        "queries": _daily_series(db, "queries", "", (), tz_min, split_col="status"),
        "signups": _daily_series(db, "users", "role = 'user'", (), tz_min),
        "logins": _daily_series(db, "login_events", "event = 'login_success'", (), tz_min),
        "failed_logins": _daily_series(db, "login_events", "event = 'login_failed'", (), tz_min),
    }

    distributions = {
        "task": _distribution(db, "task"),
        "topology": _distribution(db, "topology"),
        "algorithm": _distribution(db, "algorithm"),
        "n_nodes": sorted(_distribution(db, "n_nodes", limit=25), key=lambda x: int(x["label"])),
        "planning_status": _distribution(db, "planning_status"),
    }

    top_users = rows_to_dicts(db.execute(
        "SELECT user_id, username, COUNT(*) AS queries, "
        "SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS success, "
        "SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS errors, "
        "MAX(created_at) AS last_query_at FROM queries WHERE user_id IS NOT NULL "
        "GROUP BY user_id ORDER BY queries DESC LIMIT 8").fetchall())

    feed = []
    for r in db.execute("SELECT id, username, prompt, status, task, n_nodes, created_at FROM queries "
                        "ORDER BY id DESC LIMIT 25"):
        feed.append({"type": "query", "time": r["created_at"], "username": r["username"], "status": r["status"],
                     "text": r["prompt"], "ref_id": r["id"],
                     "meta": f"{r['task'] or '-'} | {r['n_nodes'] if r['n_nodes'] is not None else '-'} node(s)"})
    for r in db.execute("SELECT id, username, event, detail, ip, created_at FROM login_events "
                        "ORDER BY id DESC LIMIT 25"):
        feed.append({"type": "auth", "time": r["created_at"], "username": r["username"], "status": r["event"],
                     "text": r["detail"] or r["event"].replace("_", " "), "ref_id": r["id"], "meta": r["ip"]})
    for r in db.execute("SELECT id, admin_username, action, target_username, detail, created_at FROM admin_audit "
                        "ORDER BY id DESC LIMIT 25"):
        feed.append({"type": "admin", "time": r["created_at"], "username": r["admin_username"],
                     "status": r["action"], "ref_id": r["id"],
                     "text": f"{r['action'].replace('_', ' ')} -> {r['target_username'] or '-'}",
                     "meta": r["detail"]})
    feed.sort(key=lambda e: (e["time"] or "", e["ref_id"]), reverse=True)

    return jsonify({
        "success": True,
        "generated_at": nowts,
        "users": users,
        "sessions": sessions,
        "queries": queries,
        "latency": latency,
        "security": security,
        "daily": daily,
        "distributions": distributions,
        "top_users": top_users,
        "activity": feed[:30],
    })


# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #
USER_STATS_SQL = """
    (SELECT COUNT(*) FROM queries q WHERE q.user_id = u.id)                              AS query_count,
    (SELECT COUNT(*) FROM queries q WHERE q.user_id = u.id AND q.status = 'success')     AS success_count,
    (SELECT COUNT(*) FROM queries q WHERE q.user_id = u.id AND q.status = 'infeasible')  AS infeasible_count,
    (SELECT COUNT(*) FROM queries q WHERE q.user_id = u.id AND q.status = 'error')       AS error_count,
    (SELECT MAX(q.created_at) FROM queries q WHERE q.user_id = u.id)                     AS last_query_at,
    (SELECT COUNT(*) FROM sessions s WHERE s.user_id = u.id AND s.revoked_at IS NULL
                                       AND s.expires_at > :now)                         AS active_sessions,
    (SELECT MAX(s.last_seen_at) FROM sessions s WHERE s.user_id = u.id AND s.revoked_at IS NULL
                                       AND s.expires_at > :now)                         AS session_last_seen,
    (SELECT COUNT(*) FROM login_events e WHERE e.user_id = u.id AND e.event = 'login_success') AS login_count,
    (SELECT COUNT(*) FROM login_events e WHERE e.user_id = u.id AND e.event = 'login_failed')  AS failed_login_count
"""
USER_COLS = ("u.id, u.username, u.role, u.status, u.created_at, u.last_login_at, u.last_seen_at, "
             "u.failed_attempts, u.locked_until, u.password_changed_at, u.signup_ip, u.signup_user_agent")


def _decorate_user(d, now, online_cut):
    d["online"] = bool(d.get("session_last_seen") and d["session_last_seen"] >= online_cut)
    lu = parse_ts(d.get("locked_until"))
    d["locked"] = bool(lu and lu > now)
    q = d.get("query_count") or 0
    d["success_rate"] = round(100.0 * (d.get("success_count") or 0) / q, 1) if q else None
    return d


@admin_bp.get("/users")
@admin_required
def list_users():
    db = get_db()
    now = utcnow()
    search = (request.args.get("search") or "").strip()
    role = request.args.get("role") or ""
    status = request.args.get("status") or ""
    sql = (f"SELECT {USER_COLS}, {USER_STATS_SQL} FROM users u WHERE 1 = 1 "
           + ("AND u.username LIKE :search " if search else "")
           + ("AND u.role = :role " if role else "")
           + ("AND u.status = :status " if status else "")
           + "ORDER BY u.role = 'admin' DESC, u.created_at DESC")
    rows = db.execute(sql, {"now": ts(now), "search": f"%{search}%", "role": role, "status": status}).fetchall()
    online_cut = ts(now - timedelta(seconds=ONLINE_WINDOW_SECONDS))
    users = [_decorate_user(dict(r), now, online_cut) for r in rows]
    return jsonify({"success": True, "users": users, "count": len(users)})


@admin_bp.get("/users/<int:user_id>")
@admin_required
def user_detail(user_id):
    db = get_db()
    now = utcnow()
    row = db.execute(f"SELECT {USER_COLS}, {USER_STATS_SQL} FROM users u WHERE u.id = :id",
                     {"now": ts(now), "id": user_id}).fetchone()
    if row is None:
        return jsonify({"success": False, "error": "User not found."}), 404
    user = _decorate_user(dict(row), now, ts(now - timedelta(seconds=ONLINE_WINDOW_SECONDS)))

    queries = rows_to_dicts(db.execute(
        "SELECT id, prompt, status, error_message, task, n_nodes, planning_status, topology, algorithm, "
        "total_ms, created_at FROM queries WHERE user_id = ? ORDER BY id DESC LIMIT 200", (user_id,)).fetchall())
    logins = rows_to_dicts(db.execute(
        "SELECT id, event, detail, ip, user_agent, created_at FROM login_events WHERE user_id = ? "
        "ORDER BY id DESC LIMIT 200", (user_id,)).fetchall())
    sessions = rows_to_dicts(db.execute(
        "SELECT id, created_at, last_seen_at, expires_at, ip, user_agent, revoked_at, revoke_reason "
        "FROM sessions WHERE user_id = ? ORDER BY id DESC LIMIT 100", (user_id,)).fetchall())
    for s in sessions:
        s["state"] = _session_state(s, now)
    actions = rows_to_dicts(db.execute(
        "SELECT id, admin_username, action, detail, created_at FROM admin_audit WHERE target_user_id = ? "
        "ORDER BY id DESC LIMIT 100", (user_id,)).fetchall())
    tasks = rows_to_dicts(db.execute(
        "SELECT task AS label, COUNT(*) AS count FROM queries WHERE user_id = ? AND task IS NOT NULL "
        "GROUP BY task ORDER BY count DESC", (user_id,)).fetchall())
    lat = _latency_stats([r["total_ms"] for r in db.execute(
        "SELECT total_ms FROM queries WHERE user_id = ? AND status IN ('success', 'infeasible')", (user_id,))])

    return jsonify({"success": True, "user": user, "queries": queries, "logins": logins, "sessions": sessions,
                    "admin_actions": actions, "task_breakdown": tasks, "latency": lat})


@admin_bp.post("/users/<int:user_id>/status")
@admin_required
def set_user_status(user_id):
    db = get_db()
    target, err = _get_target_user(db, user_id)
    if err:
        return err
    new_status = ((request.get_json(force=True, silent=True) or {}).get("status") or "").strip()
    if new_status not in ("active", "suspended"):
        return jsonify({"success": False, "error": "status must be 'active' or 'suspended'."}), 400
    db.execute("UPDATE users SET status = ? WHERE id = ?", (new_status, user_id))
    ended = 0
    if new_status == "suspended":
        ended = revoke_user_sessions(db, user_id, "suspended_by_admin")
    _audit(db, "suspend_user" if new_status == "suspended" else "reactivate_user", user_id, target["username"],
           f"{ended} session(s) ended" if new_status == "suspended" else None)
    db.commit()
    return jsonify({"success": True, "status": new_status, "sessions_ended": ended})


@admin_bp.post("/users/<int:user_id>/force-logout")
@admin_required
def force_logout(user_id):
    db = get_db()
    target, err = _get_target_user(db, user_id)
    if err:
        return err
    ended = revoke_user_sessions(db, user_id, "forced_logout_by_admin")
    _audit(db, "force_logout", user_id, target["username"], f"{ended} session(s) ended")
    db.commit()
    return jsonify({"success": True, "sessions_ended": ended})


@admin_bp.post("/users/<int:user_id>/unlock")
@admin_required
def unlock_user(user_id):
    db = get_db()
    target, err = _get_target_user(db, user_id)
    if err:
        return err
    db.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", (user_id,))
    _audit(db, "unlock_user", user_id, target["username"], None)
    db.commit()
    return jsonify({"success": True})


@admin_bp.post("/users/<int:user_id>/reset-password")
@admin_required
def reset_password(user_id):
    db = get_db()
    target, err = _get_target_user(db, user_id)
    if err:
        return err
    body = request.get_json(force=True, silent=True) or {}
    new_pw = body.get("new_password") or ""
    problem = validate_password(new_pw)
    if not problem and new_pw != (body.get("confirm_password") or ""):
        problem = "Passwords do not match."
    if problem:
        return jsonify({"success": False, "error": problem}), 400
    db.execute("UPDATE users SET password_hash = ?, password_changed_at = ?, failed_attempts = 0, "
               "locked_until = NULL WHERE id = ?", (generate_password_hash(new_pw), ts(), user_id))
    ended = revoke_user_sessions(db, user_id, "password_reset_by_admin")
    _audit(db, "reset_password", user_id, target["username"], f"{ended} session(s) ended")
    db.commit()
    return jsonify({"success": True, "sessions_ended": ended})


@admin_bp.delete("/users/<int:user_id>")
@admin_required
def delete_user(user_id):
    db = get_db()
    target, err = _get_target_user(db, user_id)
    if err:
        return err
    confirm = ((request.get_json(force=True, silent=True) or {}).get("confirm_username") or "").strip()
    if confirm.lower() != target["username"].lower():
        return jsonify({"success": False, "error": "Type the username exactly to confirm deletion."}), 400
    q = db.execute("SELECT COUNT(*) FROM queries WHERE user_id = ?", (user_id,)).fetchone()[0]
    # Sessions are removed by ON DELETE CASCADE; queries and login history are kept
    # (their username column still shows who it was) so the history is not lost.
    db.execute("DELETE FROM users WHERE id = ?", (user_id,))
    _audit(db, "delete_user", user_id, target["username"], f"Account deleted; {q} historical query record(s) kept")
    db.commit()
    return jsonify({"success": True})


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #
@admin_bp.get("/queries")
@admin_required
def list_queries():
    db = get_db()
    limit = _int_arg("limit", 50, 1, 200)
    offset = _int_arg("offset", 0, 0)
    where, params = [], {}
    search = (request.args.get("search") or "").strip()
    if search:
        where.append("(prompt LIKE :search OR username LIKE :search OR error_message LIKE :search)")
        params["search"] = f"%{search}%"
    for col in ("status", "task", "topology", "algorithm"):
        v = (request.args.get(col) or "").strip()
        if v:
            where.append(f"{col} = :{col}")
            params[col] = v
    if request.args.get("user_id"):
        where.append("user_id = :user_id")
        params["user_id"] = _int_arg("user_id", 0)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    total = db.execute(f"SELECT COUNT(*) FROM queries {where_sql}", params).fetchone()[0]
    rows = db.execute(
        f"SELECT id, user_id, username, prompt, status, http_status, error_message, task, n_nodes, planning_status, "
        f"node_type_counts, topology, algorithm, model1_ms, topology_ms, model2_ms, total_ms, server_ms, ip, "
        f"created_at FROM queries {where_sql} ORDER BY id DESC LIMIT :limit OFFSET :offset",
        {**params, "limit": limit, "offset": offset}).fetchall()

    def distinct(col):
        return [r[0] for r in db.execute(f"SELECT DISTINCT {col} FROM queries WHERE {col} IS NOT NULL "
                                         f"ORDER BY {col}")]

    return jsonify({"success": True, "total": total, "limit": limit, "offset": offset,
                    "queries": rows_to_dicts(rows),
                    "filters": {"status": distinct("status"), "task": distinct("task"),
                                "topology": distinct("topology"), "algorithm": distinct("algorithm")}})


@admin_bp.get("/queries/<int:query_id>")
@admin_required
def query_detail(query_id):
    row = get_db().execute("SELECT * FROM queries WHERE id = ?", (query_id,)).fetchone()
    if row is None:
        return jsonify({"success": False, "error": "Query not found."}), 404
    q = dict(row)
    try:
        q["response"] = json.loads(q.pop("response_json") or "null")
    except ValueError:
        q["response"] = None
    try:
        q["node_type_counts"] = json.loads(q["node_type_counts"]) if q["node_type_counts"] else None
    except ValueError:
        pass
    return jsonify({"success": True, "query": q})


# --------------------------------------------------------------------------- #
# Logins, sessions, audit
# --------------------------------------------------------------------------- #
@admin_bp.get("/logins")
@admin_required
def list_logins():
    db = get_db()
    limit = _int_arg("limit", 50, 1, 200)
    offset = _int_arg("offset", 0, 0)
    where, params = [], {}
    event = (request.args.get("event") or "").strip()
    if event:
        where.append("event = :event")
        params["event"] = event
    search = (request.args.get("search") or "").strip()
    if search:
        where.append("(username LIKE :search OR ip LIKE :search OR detail LIKE :search)")
        params["search"] = f"%{search}%"
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    total = db.execute(f"SELECT COUNT(*) FROM login_events {where_sql}", params).fetchone()[0]
    rows = db.execute(f"SELECT * FROM login_events {where_sql} ORDER BY id DESC LIMIT :limit OFFSET :offset",
                      {**params, "limit": limit, "offset": offset}).fetchall()
    events = [r[0] for r in db.execute("SELECT DISTINCT event FROM login_events ORDER BY event")]
    return jsonify({"success": True, "total": total, "limit": limit, "offset": offset,
                    "events": rows_to_dicts(rows), "event_types": events})


def _session_state(s, now):
    if s.get("revoked_at"):
        return "revoked"
    if parse_ts(s["expires_at"]) <= now:
        return "expired"
    if s["last_seen_at"] >= ts(now - timedelta(seconds=ONLINE_WINDOW_SECONDS)):
        return "online"
    return "active"


@admin_bp.get("/sessions")
@admin_required
def list_sessions():
    db = get_db()
    now = utcnow()
    active_only = request.args.get("active_only", "1") == "1"
    where = "WHERE s.revoked_at IS NULL AND s.expires_at > ?" if active_only else ""
    params = (ts(now),) if active_only else ()
    rows = rows_to_dicts(db.execute(
        f"SELECT s.id, s.user_id, u.username, u.role, s.created_at, s.last_seen_at, s.expires_at, s.ip, "
        f"s.user_agent, s.revoked_at, s.revoke_reason FROM sessions s JOIN users u ON u.id = s.user_id {where} "
        f"ORDER BY s.last_seen_at DESC LIMIT 500", params).fetchall())
    me = load_current_session()["session_id"]
    for s in rows:
        s["state"] = _session_state(s, now)
        s["is_current"] = s["id"] == me
    return jsonify({"success": True, "sessions": rows})


@admin_bp.post("/sessions/<int:session_id>/revoke")
@admin_required
def revoke_session(session_id):
    db = get_db()
    s = db.execute("SELECT s.*, u.username, u.role FROM sessions s JOIN users u ON u.id = s.user_id "
                   "WHERE s.id = ?", (session_id,)).fetchone()
    if s is None:
        return jsonify({"success": False, "error": "Session not found."}), 404
    if s["id"] == load_current_session()["session_id"]:
        return jsonify({"success": False, "error": "Use Log out to end your own current session."}), 400
    if s["revoked_at"]:
        return jsonify({"success": True, "already_revoked": True})
    db.execute("UPDATE sessions SET revoked_at = ?, revoke_reason = 'revoked_by_admin' WHERE id = ?",
               (ts(), session_id))
    _audit(db, "revoke_session", s["user_id"], s["username"], f"Session #{session_id} ({s['ip'] or 'unknown IP'})")
    db.commit()
    return jsonify({"success": True})


@admin_bp.get("/audit")
@admin_required
def list_audit():
    db = get_db()
    limit = _int_arg("limit", 50, 1, 200)
    offset = _int_arg("offset", 0, 0)
    total = db.execute("SELECT COUNT(*) FROM admin_audit").fetchone()[0]
    rows = db.execute("SELECT * FROM admin_audit ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return jsonify({"success": True, "total": total, "limit": limit, "offset": offset,
                    "entries": rows_to_dicts(rows)})


# --------------------------------------------------------------------------- #
# System
# --------------------------------------------------------------------------- #
def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


@admin_bp.get("/system")
@admin_required
def system_info():
    db = get_db()
    now = utcnow()
    h1 = ts(now - timedelta(hours=1))
    d1 = ts(now - timedelta(days=1))

    def size(p):
        try:
            return os.path.getsize(p)
        except OSError:
            return 0

    db_bytes = size(DB_PATH) + size(str(DB_PATH) + "-wal") + size(str(DB_PATH) + "-shm")
    tables = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("users", "sessions", "login_events", "queries", "admin_audit")}
    last_error = db.execute("SELECT id, username, prompt, error_message, created_at FROM queries "
                            "WHERE status = 'error' ORDER BY id DESC LIMIT 1").fetchone()
    errors_1h = db.execute("SELECT COUNT(*) FROM queries WHERE status = 'error' AND created_at >= ?",
                           (h1,)).fetchone()[0]
    queries_1h = db.execute("SELECT COUNT(*) FROM queries WHERE created_at >= ?", (h1,)).fetchone()[0]
    errors_24h = db.execute("SELECT COUNT(*) FROM queries WHERE status = 'error' AND created_at >= ?",
                            (d1,)).fetchone()[0]

    mem_mb = None
    try:
        import resource  # not available on Windows
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mem_mb = round(rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024, 1)
    except Exception:
        pass

    return jsonify({
        "success": True,
        "server": {
            "started_at": ts(SERVER_STARTED_AT),
            "uptime_seconds": int((now - SERVER_STARTED_AT).total_seconds()),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pid": os.getpid(),
            "peak_memory_mb": mem_mb,
        },
        "models": {
            "model1": "v2.48_FINAL (workload classifier + Pi cluster planner)",
            "topology_predictor": "v1.1_FINAL (ring / star / bus / mesh / hybrid)",
            "model2": "v2.4_TOPOLOGY_FINAL_RELEASE (load-balancer recommender + router code generator)",
        },
        "packages": {p: _pkg_version(p) for p in
                     ("flask", "flask-cors", "scikit-learn", "numpy", "pandas", "numba", "joblib")},
        "database": {
            "path": str(DB_PATH),
            "size_bytes": db_bytes,
            "tables": tables,
            "sqlite_version": db.execute("SELECT sqlite_version()").fetchone()[0],
        },
        "pipeline_health": {
            "queries_last_hour": queries_1h,
            "errors_last_hour": errors_1h,
            "errors_last_24h": errors_24h,
            "last_error": dict(last_error) if last_error else None,
        },
        "security_settings": {
            "session_lifetime_days": SESSION_TTL_DAYS,
            "max_failed_attempts": MAX_FAILED_ATTEMPTS,
            "lockout_minutes": LOCKOUT_MINUTES,
            "online_window_seconds": ONLINE_WINDOW_SECONDS,
            "password_storage": "scrypt hash (werkzeug) - plain-text passwords are never stored",
        },
    })


# --------------------------------------------------------------------------- #
# CSV export
# --------------------------------------------------------------------------- #
EXPORTS = {
    "users": ("SELECT id, username, role, status, created_at, last_login_at, last_seen_at, failed_attempts, "
              "locked_until, password_changed_at, signup_ip, signup_user_agent FROM users ORDER BY id"),
    "queries": ("SELECT id, user_id, username, created_at, status, http_status, prompt, task, n_nodes, "
                "planning_status, node_type_counts, topology, algorithm, model1_ms, topology_ms, model2_ms, "
                "total_ms, server_ms, error_message, ip, user_agent FROM queries ORDER BY id"),
    "logins": "SELECT * FROM login_events ORDER BY id",
    "sessions": ("SELECT s.id, s.user_id, u.username, s.created_at, s.last_seen_at, s.expires_at, s.ip, "
                 "s.user_agent, s.revoked_at, s.revoke_reason FROM sessions s LEFT JOIN users u "
                 "ON u.id = s.user_id ORDER BY s.id"),
    "audit": "SELECT * FROM admin_audit ORDER BY id",
}


@admin_bp.get("/export/<name>.csv")
@admin_required
def export_csv(name):
    if name not in EXPORTS:
        return jsonify({"success": False, "error": "Unknown export."}), 404
    db = get_db()
    cur = db.execute(EXPORTS[name])
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([c[0] for c in cur.description])
    count = 0
    for r in cur:
        writer.writerow(list(r))
        count += 1
    _audit(db, "export_csv", None, None, f"{name}.csv ({count} rows)")
    db.commit()
    stamp = utcnow().strftime("%Y%m%d_%H%M%S")
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="predibal_{name}_{stamp}.csv"'})
