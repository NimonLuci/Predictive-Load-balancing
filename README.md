# Predibal AI — Pi Cluster Sizing, Topology & Load-Balancer Agent

Three-stage pipeline (Model 1 → Topology Predictor → Model 2) with a React frontend,
user accounts and an admin monitoring panel backed by a local SQLite database.

## 1. Install (once)

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt  # scikit-learn MUST stay at 1.8.0 (the model was pickled with it)
```

## 2. Run

**Option A — one server (simplest).** `frontend/dist` is already built and included:

```bash
cd backend
python api_server.py
```
Open http://127.0.0.1:5000

**Option B — frontend dev mode** (live reload while editing the React code):

```bash
cd backend && python api_server.py          # terminal 1
cd frontend && npm install && npm run dev   # terminal 2  -> open http://localhost:5173
```
After editing the frontend, run `npm run build` to refresh `frontend/dist` for Option A.

## 3. Accounts

* **Sign up**: username + password + confirm password.
  Password rules: at least 8 characters, an uppercase letter, a lowercase letter, a number and a special character.
* **Log in**: username + password. 5 wrong passwords in a row lock the account for 15 minutes.
* **Admin**: created automatically on first start (username `Nimon`). After logging in, the admin lands on the
  Admin Panel and can switch to the normal app with "Open app".
  - The admin username/password live in `backend/auth_db.py` (`ADMIN_USERNAME`, `ADMIN_PASSWORD`) and can be
    overridden with the `PREDIBAL_ADMIN_USERNAME` / `PREDIBAL_ADMIN_PASSWORD` environment variables.
  - Forgot it? Start once with `PREDIBAL_RESET_ADMIN_PASSWORD=1` to force it back to the configured password.

## 4. Database

* File: `backend/data/predibal.db` (created automatically; delete it to start fresh). Override with `PREDIBAL_DB_PATH`.
* Tables: `users`, `sessions`, `login_events`, `queries`, `admin_audit`.
* Passwords are stored only as scrypt hashes — nobody (including the admin) can see them.
* Session tokens are stored only as SHA-256 hashes; the browser holds an HttpOnly cookie.

## 5. Files added for accounts / admin

| File | Purpose |
|---|---|
| `backend/auth_db.py` | SQLite schema, signup/login/logout, sessions, lockout, query logging |
| `backend/admin_api.py` | All `/api/admin/*` monitoring + management endpoints |
| `backend/api_server.py` | (edited) registers the above, `/api/predict` now requires login and is logged, serves `frontend/dist` |
| `frontend/src/Root.jsx` | Routing between login, signup, app and admin panel |
| `frontend/src/AuthPage.jsx`, `Auth.css` | Login and signup pages |
| `frontend/src/Toast.jsx`, `Toast.css` | Slide-down notification bar for login/signup errors |
| `frontend/src/AdminDashboard.jsx`, `Admin.css` | Admin panel |
| `frontend/src/App.jsx` | (edited) username chip, Admin Panel button, Log out, session-expiry handling |

## 6. Data & large files

* `backend/Model2_v2.4_TOPOLOGY_FINAL_RELEASE/lb_recommender_v2_4.joblib` (the trained Model 3 forests, ~118 MB)
  is tracked with **Git LFS**. Run `git lfs install` once, then a normal `git clone`/`git pull` fetches it.
* `model3_data/lb_all_runs_v2_4.csv` (~337 MB raw per-run simulation log used to build `lb_all_runs_v2_4.csv`'s
  training data) is **not** included in this repo. Regenerate it with:
  ```bash
  cd training_scripts
  python lb_dataset_sim_v2_4_topology.py
  ```
  `model3_data/situations_v2_4.json` and `model3_data/model_validation_report_v2_4.csv` (the evaluation
  summary derived from that log) are included.
