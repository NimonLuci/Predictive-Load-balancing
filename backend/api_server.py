#!/usr/bin/env python3
"""
Predibal API Server
Exposes an end-to-end inference API integrating:
  1. Model 1 (v2.48): Natural Language Workload Classifier & Pi Cluster Planner
  2. Topology Predictor (v1.1): Network Topology Simulator & Selector
  3. Model 2 (v2.4): Topology-Aware Load Balancer Recommender & Router Code Generator
"""

import sys
import time
import math
import json
import traceback
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Local SQLite database, login/signup and admin monitoring
from auth_db import init_app as init_auth, login_required, track_prediction
from admin_api import admin_bp


def sanitize_for_json(obj):
    """
    Recursively walk a nested structure (dict, list, or scalar) and replace any
    non-finite float values (Infinity, -Infinity, NaN) with None so that the
    result can be serialized to valid RFC-8259 JSON.

    Python's json.dumps (and Flask's jsonify) accept bare Infinity/NaN by
    default, but those literals are NOT valid JSON and will cause parse errors
    in browsers and any strict JSON parser.
    """
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    # numpy scalar types (np.float32, np.float64, np.int64 …) – convert first
    try:
        import numpy as np
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            return None if (math.isnan(v) or math.isinf(v)) else v
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return sanitize_for_json(obj.tolist())
        if isinstance(obj, np.bool_):
            return bool(obj)
    except ImportError:
        pass
    return obj

BASE_DIR = Path(__file__).resolve().parent
M1_DIR = BASE_DIR / "Model1_v2.48_FINAL"
TP_DIR = BASE_DIR / "TopologyPredictor_v1.1_FINAL"
M2_DIR = BASE_DIR / "Model2_v2.4_TOPOLOGY_FINAL_RELEASE"

# Add model directories to python path without modifying any files inside them
for path_entry in [str(M1_DIR), str(TP_DIR), str(M2_DIR)]:
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from model1_hybrid import Model1Hybrid
from topology_predictor import TopologyPredictor
import recommend_v2_4

app = Flask(__name__)
CORS(app)

# Database tables, admin account seed, /api/auth/* and /api/admin/* routes
init_auth(app)
app.register_blueprint(admin_bp)
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"

print("[Predibal Server] Loading Model 1 (v2.48)...")
M1_MODEL_PATH = M1_DIR / "model" / "model1_hybrid_v2_48.joblib"
model1 = Model1Hybrid.load(M1_MODEL_PATH)
print("[Predibal Server] Model 1 loaded successfully.")

print("[Predibal Server] Initializing Topology Predictor (v1.1)...")
# parallel=False executes simulations sequentially in-process, avoiding Windows multiprocessing spawn overhead
topology_predictor = TopologyPredictor(max_workers=5, parallel=False)
print("[Predibal Server] Topology Predictor initialized.")

SAMPLE_PROMPTS = [
    {
        "id": "mqtt_stream",
        "title": "MQTT Telemetry Ingestion",
        "category": "IoT & Streaming",
        "prompt": "Collect MQTT telemetry at around 5000 messages/sec with 10 KB payloads. Use as few Pis as practical. Traffic is bursty."
    },
    {
        "id": "transactional_db",
        "title": "Transactional Database",
        "category": "Storage & Database",
        "prompt": "Serve a small transactional database at roughly 180 requests each second, with about 40 KB moving per operation and 2 MB of working memory."
    },
    {
        "id": "image_classification",
        "title": "Vision Classifier",
        "category": "Computer Vision",
        "prompt": "Run a compact image classifier on 60 pictures a second, around 150 KB per image, with 3 MB of memory per inference."
    },
    {
        "id": "speech_tts",
        "title": "Speech Synthesis (TTS)",
        "category": "Audio & Speech",
        "prompt": "Generate natural spoken audio from incoming text for 80 requests per second, with 120 KB text payloads and 5 MB working memory per request."
    },
    {
        "id": "time_series",
        "title": "Time-Series Forecasting",
        "category": "Analytics & Forecasting",
        "prompt": "For a small personal workload, forecast the next day's water consumption from the past 30 days of hourly readings."
    },
    {
        "id": "ocr_service",
        "title": "Receipt OCR Endpoint",
        "category": "Document Processing",
        "prompt": "Run a tiny OCR endpoint for occasional photographed receipts, around 8 pages a second, with 120 KB images."
    }
]


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Predibal Load Balancing & Cluster Planning Agent",
        "version": "1.0.0",
        "modules": {
            "model1": "v2.48_FINAL",
            "topology_predictor": "v1.1_FINAL",
            "model2": "v2.4_TOPOLOGY_FINAL_RELEASE"
        }
    })


@app.route("/api/examples", methods=["GET"])
def get_examples():
    return jsonify({
        "success": True,
        "examples": SAMPLE_PROMPTS
    })


@app.route("/api/predict", methods=["POST"])
@login_required      # only logged-in users can run the pipeline
@track_prediction    # every request is saved to the queries table for the admin dashboard
def predict():
    try:
        body = request.get_json(force=True) or {}
        prompt = (body.get("prompt") or "").strip()

        if not prompt:
            return jsonify({
                "success": False,
                "error": "Please provide a valid workload task description in 'prompt'."
            }), 400

        t_total_start = time.perf_counter()

        # Step 1: Workload Recognition and Cluster Sizing (Model 1)
        t0 = time.perf_counter()
        m1_out = model1.predict(prompt)
        m1_duration = time.perf_counter() - t0
        print("[DEBUG] prompt=%r" % prompt)
        print("[DEBUG] n=%s status=%s workload=%s" % (
            m1_out.get("predicted_cluster", {}).get("n"),
            m1_out.get("predicted_cluster", {}).get("planning_status"),
            m1_out.get("predicted_workload")))

        # Step 2: Topology Selection and Simulation
        t1 = time.perf_counter()
        topo_out = topology_predictor.predict(m1_out)
        topo_duration = time.perf_counter() - t1

        # If no topology is feasible (n>=3), Model 2 cannot run. Return a normal
        # "infeasible" result instead of letting it raise HTTP 500.
        if topo_out.get("selected_topology") is None and \
                m1_out.get("predicted_cluster", {}).get("n", 0) >= 3:
            return jsonify(sanitize_for_json({
                "success": True,
                "infeasible": True,
                "reason": topo_out.get("selection_status"),
                "prompt": prompt,
                "model1": m1_out,
                "topology": topo_out,
            }))

        # Step 3: Load Balancing Recommendation and Code Generation (Model 2)
        t2 = time.perf_counter()
        m2_out = recommend_v2_4.recommend_from_pipeline(m1_out, topo_out, verbose=False)

        nodes = m1_out.get("predicted_cluster", {}).get("nodes", [])
        n_nodes = len(nodes)
        alg = m2_out.get("algorithm")
        params = m2_out.get("parameters", {})

        arch_description = ""
        router_code = ""

        if alg:
            arch_description = recommend_v2_4.describe_architecture(alg, params, nodes)
            lam_val = m1_out.get("load_balancer_input", {}).get("lam", 0)
            eff_caps = [n.get("effective_capacity", 0) for n in nodes]
            router_code = recommend_v2_4.generate_code(alg, params, n_nodes, eff_caps, lam_val)

        m2_duration = time.perf_counter() - t2
        total_duration = time.perf_counter() - t_total_start

        # Build the full response dict, then recursively sanitize every numeric
        # value so that Python's float('inf') / float('nan') — which the
        # topology simulator may legitimately produce for infeasible candidates
        # — are converted to JSON null before serialization.  This must happen
        # before jsonify() is called; jsonify/json.dumps would otherwise emit
        # bare `Infinity` literals which are NOT valid JSON (RFC 8259).
        payload = {
            "success": True,
            "prompt": prompt,
            "durations": {
                "model1_ms": round(m1_duration * 1000, 2),
                "topology_ms": round(topo_duration * 1000, 2),
                "model2_ms": round(m2_duration * 1000, 2),
                "total_ms": round(total_duration * 1000, 2),
            },
            "model1": m1_out,
            "topology": topo_out,
            "model2": {
                **m2_out,
                "description": arch_description,
                "code": router_code
            }
        }

        return jsonify(sanitize_for_json(payload))



    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    """Serve the built React app (frontend/dist) so one server can run everything.
    During development use `npm run dev` in frontend/ instead (it proxies /api here)."""
    if path.startswith("api/"):
        return jsonify({"success": False, "error": "Not found"}), 404
    if not (FRONTEND_DIST / "index.html").exists():
        return ("Frontend not built. Run `npm install && npm run build` in the frontend folder, "
                "or use `npm run dev` and open http://localhost:5173"), 404
    if path and (FRONTEND_DIST / path).is_file():
        return send_from_directory(FRONTEND_DIST, path)
    return send_from_directory(FRONTEND_DIST, "index.html")


if __name__ == "__main__":
    port = 5000
    print(f"[Predibal Server] Starting server on http://127.0.0.1:{port}...")
    app.run(host="127.0.0.1", port=port, debug=False)
