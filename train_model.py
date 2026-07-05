"""
Trains two RandomForest models on the synthetic run-to-failure dataset:

1. RandomForestClassifier  -> probability of failure within the next 7 cycles
2. RandomForestRegressor   -> estimated Remaining Useful Life (RUL) in cycles

Feature engineering: raw sensor values + rolling mean/std (window=5) per unit,
which gives the model a sense of trend, not just a single snapshot.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, mean_absolute_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SENSORS = ["temperature", "vibration", "pressure", "rotational_speed", "current", "humidity"]


def engineer_features(df):
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    for sensor in SENSORS:
        grp = df.groupby("unit_id")[sensor]
        df[f"{sensor}_roll_mean"] = grp.transform(lambda s: s.rolling(5, min_periods=1).mean())
        df[f"{sensor}_roll_std"] = grp.transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0))
    return df


def get_feature_columns():
    cols = list(SENSORS)
    for s in SENSORS:
        cols.append(f"{s}_roll_mean")
        cols.append(f"{s}_roll_std")
    return cols


def main():
    print("[train_model] Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = engineer_features(df)
    feature_cols = get_feature_columns()

    X = df[feature_cols].values
    y_clf = df["failure_within_7"].values
    y_reg = df["rul"].clip(upper=150).values  # cap RUL to keep regressor stable

    X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test = train_test_split(
        X, y_clf, y_reg, test_size=0.2, random_state=42, stratify=y_clf
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("[train_model] Training failure classifier...")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=3,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_train_s, yclf_train)
    pred = clf.predict(X_test_s)
    proba = clf.predict_proba(X_test_s)[:, 1]
    print(f"  Accuracy: {accuracy_score(yclf_test, pred):.4f}")
    print(f"  ROC-AUC:  {roc_auc_score(yclf_test, proba):.4f}")

    print("[train_model] Training RUL regressor...")
    reg = RandomForestRegressor(
        n_estimators=300, max_depth=14, min_samples_leaf=3,
        random_state=42, n_jobs=-1
    )
    reg.fit(X_train_s, yreg_train)
    reg_pred = reg.predict(X_test_s)
    print(f"  MAE (cycles): {mean_absolute_error(yreg_test, reg_pred):.2f}")

    joblib.dump(clf, os.path.join(MODEL_DIR, "failure_classifier.pkl"))
    joblib.dump(reg, os.path.join(MODEL_DIR, "rul_regressor.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_columns.pkl"))

    importances = sorted(zip(feature_cols, clf.feature_importances_), key=lambda x: -x[1])
    print("[train_model] Top failure-signal features:")
    for name, imp in importances[:6]:
        print(f"   {name}: {imp:.3f}")

    print("[train_model] Models saved to /models")


if __name__ == "__main__":
    main()
