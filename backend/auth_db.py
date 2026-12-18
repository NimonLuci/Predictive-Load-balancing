"""
Predibal - local SQLite database, authentication and activity logging.

Everything is stored in a single SQLite file (backend/data/predibal.db by default,
override with the PREDIBAL_DB_PATH environment variable).

Tables
------
users          accounts (username + scrypt password hash, role, status, lockout state)
sessions       login sessions (only a SHA-256 hash of the session token is stored)
login_events   signups, logins (successful and failed), lockouts, logouts
queries        every pipeline request a user makes, with outcome, timings and full response
admin_audit    every action the admin takes (suspend, force logout, delete, ...)

Passwords are never stored in plain text - nobody, including the admin, can read them.
"""

import os
import re
import json
import time
import sqlite3
import secrets
import hashlib
import functools
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import Blueprint, request, jsonify, g, current_app
from werkzeug.security import generate_password_hash, check_password_hash

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("PREDIBAL_DB_PATH", str(BASE_DIR / "data" / "predibal.db")))

SESSION_COOKIE = "predibal_session"
SESSION_TTL_DAYS = 7
COOKIE_SECURE = os.environ.get("PREDIBAL_COOKIE_SECURE", "0") == "1"   # set to 1 when served over HTTPS
TOUCH_INTERVAL_SECONDS = 30          # how often "last seen" is refreshed
ONLINE_WINDOW_SECONDS = 300          # a user counts as "online" if seen in the last 5 minutes
MAX_FAILED_ATTEMPTS = 5              # consecutive wrong passwords before lockout
LOCKOUT_MINUTES = 15

# The admin account. It is created on first start-up if it does not exist.
ADMIN_USERNAME = os.environ.get("PREDIBAL_ADMIN_USERNAME", "Nimon")
ADMIN_PASSWORD = os.environ.get("PREDIBAL_ADMIN_PASSWORD", "NimonLucifer2.0")
# Set PREDIBAL_RESET_ADMIN_PASSWORD=1 for one start-up to force the admin password
# back to ADMIN_PASSWORD (recovery path if it is ever changed and forgotten).
RESET_ADMIN_PASSWORD = os.environ.get("PREDIBAL_RESET_ADMIN_PASSWORD", "0") == "1"

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
PASSWORD_MAX_LEN = 128
PASSWORD_RULES = [
    ("length",  "At least 8 characters",                   lambda p: len(p) >= 8),
    ("upper",   "At least one uppercase letter (A-Z)",     lambda p: re.search(r"[A-Z]", p) is not None),
    ("lower",   "At least one lowercase letter (a-z)",     lambda p: re.search(r"[a-z]", p) is not None),
    ("digit",   "At least one number (0-9)",               lambda p: re.search(r"[0-9]", p) is not None),
    ("special", "At least one special character (!@#$%.&* etc.)",
                lambda p: re.search(r"[^A-Za-z0-9\s]", p) is not None),
]

SERVER_STARTED_AT = datetime.now(timezone.utc)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    username            TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash       TEXT NOT NULL,
    role                TEXT NOT NULL DEFAULT 'user'   CHECK (role IN ('user', 'admin')),
    status              TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'suspended')),
    created_at          TEXT NOT NULL,
    last_login_at       TEXT,
    last_seen_at        TEXT,
    failed_attempts     INTEGER NOT NULL DEFAULT 0,
    locked_until        TEXT,
    password_changed_at TEXT,
    signup_ip           TEXT,
    signup_user_agent   TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash     TEXT NOT NULL UNIQUE,
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at     TEXT NOT NULL,
    last_seen_at   TEXT NOT NULL,
    expires_at     TEXT NOT NULL,
    ip             TEXT,
    user_agent     TEXT,
    revoked_at     TEXT,
    revoke_reason  TEXT
);

CREATE TABLE IF NOT EXISTS login_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER REFERENCES users(id) ON DELETE SET NULL,
    username    TEXT,
    event       TEXT NOT NULL,
    detail      TEXT,
    ip          TEXT,
    user_agent  TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS queries (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER REFERENCES users(id) ON DELETE SET NULL,
    username          TEXT,
    session_id        INTEGER,
    prompt            TEXT NOT NULL,
    status            TEXT NOT NULL,
    http_status       INTEGER,
    error_message     TEXT,
    task              TEXT,
    n_nodes           INTEGER,
    planning_status   TEXT,
    node_type_counts  TEXT,
    topology          TEXT,
    algorithm         TEXT,
    model1_ms         REAL,
    topology_ms       REAL,
    model2_ms         REAL,
    total_ms          REAL,
    server_ms         REAL,
    response_json     TEXT,
    ip                TEXT,
    user_agent        TEXT,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admin_audit (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    admin_id         INTEGER REFERENCES users(id) ON DELETE SET NULL,
    admin_username   TEXT,
    action           TEXT NOT NULL,
    target_user_id   INTEGER,
    target_username  TEXT,
    detail           TEXT,
    ip               TEXT,
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_user      ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_login_events_time  ON login_events(created_at);
CREATE INDEX IF NOT EXISTS idx_login_events_user  ON login_events(user_id);
CREATE INDEX IF NOT EXISTS idx_queries_time       ON queries(created_at);
CREATE INDEX IF NOT EXISTS idx_queries_user       ON queries(user_id);
CREATE INDEX IF NOT EXISTS idx_queries_status     ON queries(status);
CREATE INDEX IF NOT EXISTS idx_audit_time         ON admin_audit(created_at);
"""


# --------------------------------------------------------------------------- #
# Time helpers (all timestamps are stored in UTC as 'YYYY-MM-DD HH:MM:SS')
# --------------------------------------------------------------------------- #
def utcnow():
    return datetime.now(timezone.utc)


def ts(dt=None):
    return (dt or utcnow()).strftime("%Y-%m-%d %H:%M:%S")


def parse_ts(value):
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Database connection
# --------------------------------------------------------------------------- #
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def get_db():
    if "_predibal_db" not in g:
        g._predibal_db = connect()
    return g._predibal_db


def close_db(_exc=None):
    db = g.pop("_predibal_db", None)
    if db is not None:
        db.close()


def rows_to_dicts(rows):
    return [dict(r) for r in rows]


def init_db():
    conn = connect()
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def seed_admin():
    conn = connect()
    now = ts()
    row = conn.execute("SELECT id, role FROM users WHERE username = ?", (ADMIN_USERNAME,)).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, status, created_at, password_changed_at) "
            "VALUES (?, ?, 'admin', 'active', ?, ?)",
            (ADMIN_USERNAME, generate_password_hash(ADMIN_PASSWORD), now, now),
        )
        print(f"[Predibal Auth] Created admin account '{ADMIN_USERNAME}'.")
    else:
        if row["role"] != "admin":
            conn.execute("UPDATE users SET role = 'admin', status = 'active' WHERE id = ?", (row["id"],))
        if RESET_ADMIN_PASSWORD:
            conn.execute(
                "UPDATE users SET password_hash = ?, password_changed_at = ?, failed_attempts = 0, "
                "locked_until = NULL, status = 'active' WHERE id = ?",
                (generate_password_hash(ADMIN_PASSWORD), now, row["id"]),
            )
            print(f"[Predibal Auth] Admin password for '{ADMIN_USERNAME}' reset from configuration.")
    conn.commit()
    conn.close()


def init_app(app):
    """Create tables, seed the admin account and register the /api/auth routes."""
    init_db()
    seed_admin()
    app.teardown_appcontext(close_db)
    app.register_blueprint(auth_bp)
    print(f"[Predibal Auth] SQLite database ready at {DB_PATH}")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_username(username):
    if not username:
        return "Username is required."
    if not USERNAME_RE.match(username):
        return "Username must be 3-32 characters: letters, numbers, '_', '.' or '-' only."
    return None


def password_rule_failures(password):
    return [label for _key, label, check in PASSWORD_RULES if not check(password or "")]


def validate_password(password):
    if not password:
        return "Password is required."
    if len(password) > PASSWORD_MAX_LEN:
        return f"Password must be at most {PASSWORD_MAX_LEN} characters."
    failures = password_rule_failures(password)
    if failures:
        return "Password does not meet the rules: " + "; ".join(failures) + "."
    return None


# --------------------------------------------------------------------------- #
# Request / session helpers
# --------------------------------------------------------------------------- #
def client_ip():
    fwd = request.headers.get("X-Forwarded-For", "")
    return (fwd.split(",")[0].strip() if fwd else request.remote_addr) or ""


def client_ua():
    return (request.headers.get("User-Agent") or "")[:300]


def hash_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def public_user(row):
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "status": row["status"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def create_session(db, user_id):
    token = secrets.token_urlsafe(32)
    now = utcnow()
    db.execute(
        "INSERT INTO sessions (token_hash, user_id, created_at, last_seen_at, expires_at, ip, user_agent) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (hash_token(token), user_id, ts(now), ts(now), ts(now + timedelta(days=SESSION_TTL_DAYS)),
         client_ip(), client_ua()),
    )
    return token


def set_session_cookie(resp, token):
    resp.set_cookie(SESSION_COOKIE, token, max_age=SESSION_TTL_DAYS * 86400,
                    httponly=True, samesite="Lax", secure=COOKIE_SECURE, path="/")
    return resp


def clear_session_cookie(resp):
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


def revoke_user_sessions(db, user_id, reason):
    cur = db.execute(
        "UPDATE sessions SET revoked_at = ?, revoke_reason = ? WHERE user_id = ? AND revoked_at IS NULL",
        (ts(), reason, user_id),
    )
    return cur.rowcount


def log_event(db, event, user_id=None, username=None, detail=None):
    db.execute(
        "INSERT INTO login_events (user_id, username, event, detail, ip, user_agent, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (user_id, username, event, detail, client_ip(), client_ua(), ts()),
    )


def load_current_session():
    """Return {'session_id', 'user'} for the request's cookie, or None."""
    if "_predibal_auth" in g:
        return g._predibal_auth
    g._predibal_auth = None
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    db = get_db()
    row = db.execute(
        "SELECT s.id AS session_id, s.last_seen_at AS session_last_seen, s.expires_at AS session_expires_at, u.* "
        "FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = ? AND s.revoked_at IS NULL",
        (hash_token(token),),
    ).fetchone()
    if row is None:
        return None
    now = utcnow()
    if parse_ts(row["session_expires_at"]) <= now:
        return None
    if row["status"] != "active":
        db.execute("UPDATE sessions SET revoked_at = ?, revoke_reason = 'account_suspended' WHERE id = ?",
                   (ts(now), row["session_id"]))
        db.commit()
        return None
    last_seen = parse_ts(row["session_last_seen"])
    if last_seen is None or (now - last_seen).total_seconds() >= TOUCH_INTERVAL_SECONDS:
        db.execute("UPDATE sessions SET last_seen_at = ? WHERE id = ?", (ts(now), row["session_id"]))
        db.execute("UPDATE users SET last_seen_at = ? WHERE id = ?", (ts(now), row["id"]))
        db.commit()
    g._predibal_auth = {"session_id": row["session_id"], "user": public_user(row)}
    return g._predibal_auth


def current_user():
    auth = load_current_session()
    return auth["user"] if auth else None


def login_required(view):
    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        if not load_current_session():
            return jsonify({"success": False, "error": "Please log in to continue.", "auth_required": True}), 401
        return view(*args, **kwargs)
    return wrapper


def admin_required(view):
    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        auth = load_current_session()
        if not auth:
            return jsonify({"success": False, "error": "Please log in to continue.", "auth_required": True}), 401
        if auth["user"]["role"] != "admin":
            return jsonify({"success": False, "error": "Admin access only."}), 403
        return view(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------- #
# Query logging (wraps /api/predict)
# --------------------------------------------------------------------------- #
def _dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def record_query(prompt, http_status, data, server_ms):
    auth = load_current_session()
    user = auth["user"] if auth else None
    data = data if isinstance(data, dict) else {}

    if http_status == 400:
        status = "rejected"
    elif not data.get("success"):
        status = "error"
    elif data.get("infeasible"):
        status = "infeasible"
    else:
        status = "success"

    m1 = data.get("model1") or {}
    counts = _dig(m1, "predicted_cluster", "node_type_counts") or {}
    if isinstance(counts, dict):
        counts = {k: v for k, v in counts.items() if v}
    durations = data.get("durations") or {}
    n_nodes = _dig(m1, "predicted_cluster", "n")

    db = get_db()
    db.execute(
        "INSERT INTO queries (user_id, username, session_id, prompt, status, http_status, error_message, task, "
        "n_nodes, planning_status, node_type_counts, topology, algorithm, model1_ms, topology_ms, model2_ms, "
        "total_ms, server_ms, response_json, ip, user_agent, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            user["id"] if user else None,
            user["username"] if user else None,
            auth["session_id"] if auth else None,
            prompt or "",
            status,
            http_status,
            data.get("error") if status in ("error", "rejected") else (data.get("reason") if status == "infeasible" else None),
            _dig(m1, "predicted_workload", "task"),
            int(n_nodes) if isinstance(n_nodes, (int, float)) else None,
            _dig(m1, "predicted_cluster", "planning_status"),
            json.dumps(counts) if counts else None,
            _dig(data, "topology", "selected_topology"),
            _dig(data, "model2", "algorithm"),
            durations.get("model1_ms"),
            durations.get("topology_ms"),
            durations.get("model2_ms"),
            durations.get("total_ms"),
            round(server_ms, 2),
            json.dumps(data, default=str),
            client_ip(),
            client_ua(),
            ts(),
        ),
    )
    db.commit()


def track_prediction(view):
    """Log every call to the wrapped pipeline endpoint without changing its response."""
    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        body = request.get_json(force=True, silent=True) or {}
        prompt = (body.get("prompt") or "").strip() if isinstance(body, dict) else ""
        resp = current_app.make_response(view(*args, **kwargs))
        try:
            record_query(prompt, resp.status_code, resp.get_json(silent=True),
                         (time.perf_counter() - t0) * 1000)
        except Exception:
            traceback.print_exc()
        return resp
    return wrapper


# --------------------------------------------------------------------------- #
# /api/auth routes
# --------------------------------------------------------------------------- #
auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@auth_bp.get("/password-rules")
def password_rules():
    return jsonify({"success": True, "rules": [{"key": k, "label": label} for k, label, _ in PASSWORD_RULES]})


@auth_bp.post("/signup")
def signup():
    body = request.get_json(force=True, silent=True) or {}
    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    confirm = body.get("confirm_password") or ""

    err = validate_username(username) or validate_password(password)
    if not err and password != confirm:
        err = "Passwords do not match."
    if err:
        return jsonify({"success": False, "error": err}), 400

    db = get_db()
    if db.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
        return jsonify({"success": False, "error": "That username is already taken."}), 409

    now = ts()
    cur = db.execute(
        "INSERT INTO users (username, password_hash, role, status, created_at, last_login_at, last_seen_at, "
        "password_changed_at, signup_ip, signup_user_agent) VALUES (?, ?, 'user', 'active', ?, ?, ?, ?, ?, ?)",
        (username, generate_password_hash(password), now, now, now, now, client_ip(), client_ua()),
    )
    user_id = cur.lastrowid
    log_event(db, "signup", user_id, username, "Account created")
    log_event(db, "login_success", user_id, username, "Automatic login after signup")
    token = create_session(db, user_id)
    db.commit()

    row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    resp = jsonify({"success": True, "user": public_user(row)})
    return set_session_cookie(resp, token), 201


@auth_bp.post("/login")
def login():
    body = request.get_json(force=True, silent=True) or {}
    username = (body.get("username") or "").strip()
    password = body.get("password") or ""
    generic = "Invalid username or password."

    if not username or not password:
        return jsonify({"success": False, "error": "Enter your username and password."}), 400

    db = get_db()
    row = db.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    now = utcnow()

    if row is None:
        log_event(db, "login_failed", None, username, "Unknown username")
        db.commit()
        return jsonify({"success": False, "error": generic}), 401

    locked_until = parse_ts(row["locked_until"])
    if locked_until and locked_until > now:
        minutes = max(1, int((locked_until - now).total_seconds() // 60) + 1)
        log_event(db, "login_blocked", row["id"], row["username"], "Attempt while account locked")
        db.commit()
        return jsonify({"success": False,
                        "error": f"Too many failed attempts. Account locked - try again in {minutes} minute(s)."}), 423

    if not check_password_hash(row["password_hash"], password):
        attempts = (row["failed_attempts"] or 0) + 1
        if attempts >= MAX_FAILED_ATTEMPTS:
            db.execute("UPDATE users SET failed_attempts = 0, locked_until = ? WHERE id = ?",
                       (ts(now + timedelta(minutes=LOCKOUT_MINUTES)), row["id"]))
            log_event(db, "login_failed", row["id"], row["username"], f"Wrong password (attempt {attempts})")
            log_event(db, "account_locked", row["id"], row["username"],
                      f"Locked for {LOCKOUT_MINUTES} min after {MAX_FAILED_ATTEMPTS} failed attempts")
            db.commit()
            return jsonify({"success": False,
                            "error": f"Too many failed attempts. Account locked for {LOCKOUT_MINUTES} minutes."}), 423
        db.execute("UPDATE users SET failed_attempts = ? WHERE id = ?", (attempts, row["id"]))
        log_event(db, "login_failed", row["id"], row["username"], f"Wrong password (attempt {attempts})")
        db.commit()
        return jsonify({"success": False, "error": generic}), 401

    if row["status"] != "active":
        log_event(db, "login_blocked", row["id"], row["username"], "Account suspended")
        db.commit()
        return jsonify({"success": False, "error": "This account has been suspended by the administrator."}), 403

    db.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL, last_login_at = ?, last_seen_at = ? "
               "WHERE id = ?", (ts(now), ts(now), row["id"]))
    token = create_session(db, row["id"])
    log_event(db, "login_success", row["id"], row["username"], None)
    db.commit()

    row = db.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
    return set_session_cookie(jsonify({"success": True, "user": public_user(row)}), token)


@auth_bp.post("/logout")
def logout():
    auth = load_current_session()
    if auth:
        db = get_db()
        db.execute("UPDATE sessions SET revoked_at = ?, revoke_reason = 'logout' WHERE id = ?",
                   (ts(), auth["session_id"]))
        log_event(db, "logout", auth["user"]["id"], auth["user"]["username"], None)
        db.commit()
    return clear_session_cookie(jsonify({"success": True}))


@auth_bp.get("/me")
def me():
    user = current_user()
    if not user:
        return jsonify({"success": False, "error": "Not logged in.", "auth_required": True}), 401
    return jsonify({"success": True, "user": user})
