"""
Machine Learning-Based Predictive Maintenance System for Industrial IoT
Flask backend: serves the dashboard, exposes REST APIs, runs RandomForest
inference, and simulates a live sensor feed for the demo fleet.
"""
import os
import random
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

from database import db
from generate_data import degradation_curve, BASELINE, DRIFT, SENSORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

# ---------------------------------------------------------------- #
# Load trained models (fails loudly with a clear message if missing)
# ---------------------------------------------------------------- #
def load_models():
    try:
        clf = joblib.load(os.path.join(MODEL_DIR, "failure_classifier.pkl"))
        reg = joblib.load(os.path.join(MODEL_DIR, "rul_regressor.pkl"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
        return clf, reg, scaler, feature_cols
    except FileNotFoundError:
        return None, None, None, None


CLF, REG, SCALER, FEATURE_COLS = load_models()

# In-memory wear state per machine, so /api/simulate/tick can advance a
# realistic degradation trajectory without needing a background scheduler.
MACHINE_STATE = {}


def _init_machine_state():
    machines = db.get_all_machines()
    for m in machines:
        rnd = random.Random(m["id"] * 97 + 13)
        history = db.get_readings_history(m["id"], limit=200)
        life_span = rnd.randint(180, 260)
        cycle = min(len(history), life_span - 15)
        MACHINE_STATE[m["id"]] = {"cycle": max(cycle, 5), "life_span": life_span}


def risk_level_from_probability(p):
    if p >= 0.75:
        return "critical"
    if p >= 0.45:
        return "warning"
    if p >= 0.20:
        return "elevated"
    return "normal"


def status_from_risk(risk):
    return {"critical": "critical", "warning": "warning", "elevated": "warning", "normal": "operational"}[risk]


def build_features_for_machine(machine_id):
    """Pull recent history and compute rolling mean/std features, matching training."""
    history = db.get_readings_history(machine_id, limit=5)
    if not history:
        return None
    row = {}
    for sensor in SENSORS:
        values = [h[sensor] for h in history if h[sensor] is not None]
        if not values:
            return None
        row[sensor] = values[-1]
        row[f"{sensor}_roll_mean"] = float(np.mean(values))
        row[f"{sensor}_roll_std"] = float(np.std(values)) if len(values) > 1 else 0.0
    return row


def predict_for_machine(machine_id):
    if CLF is None:
        return None
    features = build_features_for_machine(machine_id)
    if features is None:
        return None
    x = np.array([[features[c] for c in FEATURE_COLS]])
    x_scaled = SCALER.transform(x)
    failure_proba = float(CLF.predict_proba(x_scaled)[0][1])
    rul = float(REG.predict(x_scaled)[0])
    risk = risk_level_from_probability(failure_proba)
    return {
        "failure_probability": round(failure_proba, 4),
        "rul_days": round(max(rul, 0), 1),
        "risk_level": risk,
    }


# ------------------------------------------------------------------ #
# Routes - pages
# ------------------------------------------------------------------ #
@app.route("/")
def index():
    return render_template("index.html", models_ready=(CLF is not None))


# ------------------------------------------------------------------ #
# Routes - API
# ------------------------------------------------------------------ #
@app.route("/api/machines")
def api_machines():
    machines = db.get_all_machines()
    result = []
    for m in machines:
        latest = db.get_latest_reading(m["id"])
        pred = db.get_latest_prediction(m["id"])
        result.append({**m, "latest_reading": latest, "latest_prediction": pred})
    return jsonify(result)


@app.route("/api/machine/<int:machine_id>/history")
def api_machine_history(machine_id):
    limit = int(request.args.get("limit", 60))
    history = db.get_readings_history(machine_id, limit=limit)
    return jsonify(history)


@app.route("/api/machine/<int:machine_id>/predict", methods=["POST", "GET"])
def api_machine_predict(machine_id):
    machine = db.get_machine(machine_id)
    if not machine:
        return jsonify({"error": "machine not found"}), 404

    result = predict_for_machine(machine_id)
    if result is None:
        return jsonify({"error": "models not trained yet or no sensor history"}), 400

    db.insert_prediction(machine_id, result["failure_probability"], result["rul_days"], result["risk_level"])
    new_status = status_from_risk(result["risk_level"])
    old_machine = db.get_machine(machine_id)
    db.update_machine_status(machine_id, new_status)

    if result["risk_level"] in ("critical", "warning") and old_machine["status"] != new_status:
        severity = "critical" if result["risk_level"] == "critical" else "warning"
        msg = (f"{machine['name']} flagged {severity.upper()}: "
               f"{result['failure_probability'] * 100:.1f}% failure probability, "
               f"~{result['rul_days']:.0f} cycles remaining useful life.")
        db.insert_alert(machine_id, msg, severity)

    return jsonify(result)


@app.route("/api/simulate/tick", methods=["POST"])
def api_simulate_tick():
    """Advances every machine by one time step, generates a new synthetic
    reading consistent with its wear trajectory, and re-runs inference."""
    if not MACHINE_STATE:
        _init_machine_state()

    machines = db.get_all_machines()
    updates = []
    for m in machines:
        state = MACHINE_STATE.setdefault(m["id"], {"cycle": 5, "life_span": 220})
        state["cycle"] = min(state["cycle"] + 1, state["life_span"])
        # 3% chance a machine gets serviced/reset if it's past 90% of life
        if state["cycle"] > state["life_span"] * 0.9 and random.random() < 0.03:
            state["cycle"] = random.randint(5, 15)
            db.insert_alert(m["id"], f"{m['name']} serviced and reset after maintenance.", "info")

        deg = degradation_curve(state["cycle"], state["life_span"])
        reading = {}
        for sensor, (mean, std) in BASELINE.items():
            value = mean + DRIFT[sensor] * deg + np.random.normal(0, std * 0.6)
            reading[sensor] = round(float(value), 2)
        db.insert_reading(m["id"], reading)

        result = predict_for_machine(m["id"])
        if result:
            db.insert_prediction(m["id"], result["failure_probability"], result["rul_days"], result["risk_level"])
            new_status = status_from_risk(result["risk_level"])
            if result["risk_level"] in ("critical", "warning") and m["status"] != new_status:
                severity = "critical" if result["risk_level"] == "critical" else "warning"
                msg = (f"{m['name']} flagged {severity.upper()}: "
                       f"{result['failure_probability'] * 100:.1f}% failure probability, "
                       f"~{result['rul_days']:.0f} cycles remaining useful life.")
                db.insert_alert(m["id"], msg, severity)
            db.update_machine_status(m["id"], new_status)
        updates.append({"machine_id": m["id"], "reading": reading, "prediction": result})

    return jsonify(updates)


@app.route("/api/alerts")
def api_alerts():
    limit = int(request.args.get("limit", 30))
    return jsonify(db.get_recent_alerts(limit))


@app.route("/api/alerts/<int:alert_id>/ack", methods=["POST"])
def api_ack_alert(alert_id):
    db.acknowledge_alert(alert_id)
    return jsonify({"ok": True})


@app.route("/api/stats")
def api_stats():
    return jsonify(db.get_stats())


if __name__ == "__main__":
    db.init_db()
    if not db.get_all_machines():
        from generate_data import seed_live_fleet
        seed_live_fleet()
    _init_machine_state()
    print("=" * 60)
    print(" Predictive Maintenance System - http://127.0.0.1:5000")
    print(" Models loaded:", "YES" if CLF is not None else "NO - run train_model.py")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
