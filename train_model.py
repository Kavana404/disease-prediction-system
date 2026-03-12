# train_model.py - Train disease prediction model from dataset
import os
import re
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Output files (must match app.py)
MODEL_OUT = "disease_model.pkl"
ENC_OUT = "label_encoder.pkl"
SYMLIST_OUT = "symptoms_list.pkl"
DATASET_FILE = "disease_dataset.csv"
SEV_FILE = "Symptom-severity.csv"


def load_dataset():
    """Load disease_dataset.csv: columns Disease, Symptom_1, ..., Symptom_17."""
    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}. Run fetch_dataset.py first or place CSV here.")
    df = pd.read_csv(DATASET_FILE)
    df = df.dropna(how="all", axis=1)
    return df


def extract_symptom_list(df):
    """Convert Symptom_1..Symptom_N columns into a single list per row (strip and lowercase)."""
    sym_cols = [c for c in df.columns if c.startswith("Symptom_")]
    if not sym_cols:
        raise ValueError("No Symptom_* columns found in dataset.")

    def normalize_sym(s):
        s = str(s).strip().lower().replace(" ", "_")
        s = re.sub(r"_+", "_", s).strip("_")  # match Symptom-severity.csv names
        return s

    def row_to_list(row):
        out = []
        for c in sym_cols:
            v = row.get(c)
            if pd.notna(v) and str(v).strip():
                out.append(normalize_sym(v))
        return out

    df = df.copy()
    df["symptom_list"] = df.apply(row_to_list, axis=1)
    # Drop rows with no symptoms
    df = df[df["symptom_list"].apply(len) > 0].reset_index(drop=True)
    return df


def load_severity_map():
    """Load Symptom -> weight from Symptom-severity.csv."""
    if not os.path.exists(SEV_FILE):
        return {}
    sev = pd.read_csv(SEV_FILE)
    sev.columns = [c.strip() for c in sev.columns]
    sym_col = sev.columns[0]
    wt_col = sev.columns[1]
    sev[sym_col] = sev[sym_col].astype(str).str.strip().str.lower()
    sev[wt_col] = pd.to_numeric(sev[wt_col], errors="coerce").fillna(1.0)
    return dict(zip(sev[sym_col], sev[wt_col].astype(float)))


def build_feature_matrix(df, all_symptoms, severity_map):
    """Build X: one row per sample, columns = all_symptoms, values = severity weight or 0."""
    n = len(df)
    p = len(all_symptoms)
    X = np.zeros((n, p), dtype=float)
    sym_to_idx = {s: i for i, s in enumerate(all_symptoms)}
    for i, syms in enumerate(df["symptom_list"]):
        for s in syms:
            s_clean = re.sub(r"_+", "_", s.strip().lower().replace(" ", "_")).strip("_")
            if s_clean in sym_to_idx:
                X[i, sym_to_idx[s_clean]] = float(severity_map.get(s_clean, 1.0))
    return X


def main():
    df = load_dataset()
    df = extract_symptom_list(df)
    print("Rows after cleaning:", len(df))

    all_symptoms = sorted({s for lst in df["symptom_list"] for s in lst})
    print("Unique symptoms found:", len(all_symptoms))

    severity_map = load_severity_map()
    missing = [s for s in all_symptoms if s not in severity_map]
    if missing:
        print("WARNING: some symptoms missing in Symptom-severity.csv; default weight 1.0")
        print("Sample missing:", missing[:20])

    y_raw = (
        df["Disease"]
        .astype(str)
        .str.strip()
        .str.lower()
        .apply(lambda s: re.sub(r"[^a-z0-9 _-]", "", s))
    )
    y_raw = y_raw.str.strip()
    df = df[y_raw.str.len() > 0].reset_index(drop=True)
    y_raw = y_raw[y_raw.str.len() > 0].reset_index(drop=True)
    X = build_feature_matrix(df, all_symptoms, severity_map)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print("Number of classes:", len(le.classes_))

    class_counts = np.bincount(y)
    min_class_count = int(np.min(class_counts))

    if len(np.unique(y)) > 1:
        if min_class_count >= 2:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.18, random_state=42, stratify=y
            )
        else:
            print("WARNING: Some classes have < 2 samples. Splitting without stratify.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.18, random_state=42
            )

        # Balanced class weight helps when many diseases share common symptoms (e.g. fever)
        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
            max_depth=20,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Test accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))
    else:
        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
        )
        model.fit(X, y)
        print("Only one label — trained on full data.")

    pickle.dump(model, open(MODEL_OUT, "wb"))
    pickle.dump(le, open(ENC_OUT, "wb"))
    pickle.dump(all_symptoms, open(SYMLIST_OUT, "wb"))
    print("Saved:", MODEL_OUT, ENC_OUT, SYMLIST_OUT)


if __name__ == "__main__":
    main()
