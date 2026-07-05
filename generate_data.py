"""
Synthetic Industrial IoT sensor data generator.

Produces two things:
1. data/training_data.csv  -> run-to-failure trajectories for many virtual
   machines, used to train the RandomForest failure & RUL models.
2. Seeds the SQLite database with a fleet of "live" machines and an initial
   history of readings so the dashboard has data the moment it starts.
"""
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

from database import db

np.random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT_DIR, exist_ok=True)

SENSORS = ["temperature", "vibration", "pressure", "rotational_speed", "current", "humidity"]

# Baseline operating ranges (healthy machine)
BASELINE = {
    "temperature": (60, 5),        # mean, std  (deg C)
    "vibration": (2.0, 0.3),       # mm/s
    "pressure": (100, 4),          # psi
    "rotational_speed": (1500, 20),# rpm
    "current": (15, 1.0),          # amps
    "humidity": (45, 5),           # %
}

# How each sensor drifts as a unit approaches failure (per fraction of life used)
# positive => increases toward failure, negative => decreases toward failure
DRIFT = {
    "temperature": 25,
    "vibration": 6.0,
    "pressure": -18,
    "rotational_speed": -120,
    "current": 9,
    "humidity": 8,
}

MACHINE_TYPES = ["CNC Machine", "Conveyor Motor", "Hydraulic Press", "Industrial Pump",
                 "Robotic Arm", "Compressor Unit", "Turbine Generator", "Cooling Fan System"]
LOCATIONS = ["Plant A - Floor 1", "Plant A - Floor 2", "Plant B - Line 1",
             "Plant B - Line 2", "Plant C - Assembly", "Plant C - Packaging"]


def degradation_curve(cycle, max_cycle):
    """Non-linear degradation: slow at first, accelerates near end-of-life."""
    frac = cycle / max_cycle
    return frac ** 2.2  # accelerating curve


def generate_unit_trajectory(unit_id, max_cycle):
    rows = []
    for cycle in range(1, max_cycle + 1):
        deg = degradation_curve(cycle, max_cycle)
        row = {"unit_id": unit_id, "cycle": cycle, "max_cycle": max_cycle}
        for sensor, (mean, std) in BASELINE.items():
            value = mean + DRIFT[sensor] * deg + np.random.normal(0, std * 0.6)
            row[sensor] = round(value, 2)
        rul = max_cycle - cycle
        row["rul"] = rul
        row["failure_within_7"] = int(rul <= 7)
        rows.append(row)
    return rows


def build_training_dataset(n_units=80, min_life=100, max_life=280):
    all_rows = []
    for unit_id in range(1, n_units + 1):
        max_cycle = np.random.randint(min_life, max_life)
        all_rows.extend(generate_unit_trajectory(unit_id, max_cycle))
    df = pd.DataFrame(all_rows)
    path = os.path.join(OUT_DIR, "training_data.csv")
    df.to_csv(path, index=False)
    print(f"[generate_data] training_data.csv written -> {len(df)} rows, {n_units} units")
    return df


def seed_live_fleet(n_machines=8, history_points=60):
    machine_list = []
    for i in range(n_machines):
        machine_list.append({
            "name": f"{MACHINE_TYPES[i % len(MACHINE_TYPES)]} #{i + 1:02d}",
            "type": MACHINE_TYPES[i % len(MACHINE_TYPES)],
            "location": LOCATIONS[i % len(LOCATIONS)],
            "install_date": (datetime.utcnow() - timedelta(days=int(np.random.randint(180, 1500)))).strftime("%Y-%m-%d"),
        })
    db.init_db()
    db.seed_machines(machine_list)
    machines = db.get_all_machines()

    now = datetime.utcnow()
    for m in machines:
        # give each machine a random "wear level" so the fleet looks realistic
        wear = np.random.uniform(0.05, 0.85)
        life_span = np.random.randint(150, 260)
        current_cycle = int(wear * life_span)

        for step in range(history_points, 0, -1):
            cycle = max(1, current_cycle - step)
            deg = degradation_curve(cycle, life_span)
            reading = {}
            for sensor, (mean, std) in BASELINE.items():
                value = mean + DRIFT[sensor] * deg + np.random.normal(0, std * 0.6)
                reading[sensor] = round(float(value), 2)
            ts = (now - timedelta(minutes=step * 5)).isoformat()
            db.insert_reading(m["id"], reading, ts=ts)
    print(f"[generate_data] Seeded {n_machines} live machines with {history_points} readings each.")


if __name__ == "__main__":
    build_training_dataset()
    seed_live_fleet()
    print("[generate_data] Done.")
