# app.py
import os
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from rapidfuzz import process, fuzz
from operator import itemgetter

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "secret123")

# ---------- paths (work when deployed on Vercel) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "disease_model.pkl")
ENC_FILE = os.path.join(BASE_DIR, "label_encoder.pkl")
SYMLIST_FILE = os.path.join(BASE_DIR, "symptoms_list.pkl")
SEV_FILE = os.path.join(BASE_DIR, "Symptom-severity.csv")
# Vercel filesystem is read-only except /tmp; use /tmp for SQLite when on Vercel
DATABASE_PATH = os.path.join("/tmp", "database.db") if os.environ.get("VERCEL") == "1" else os.path.join(BASE_DIR, "database.db")

# Check files
for f in [MODEL_FILE, ENC_FILE, SYMLIST_FILE, SEV_FILE]:
    if not os.path.exists(f):
        raise FileNotFoundError(f"Required file missing: {f}. Run train_model.py first.")

# Load model + encoder + symptom list
with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)
with open(ENC_FILE, "rb") as f:
    label_encoder = pickle.load(f)
with open(SYMLIST_FILE, "rb") as f:
    all_symptoms = pickle.load(f)

# Load severity mapping
sev_df = pd.read_csv(SEV_FILE)
sev_df.columns = [c.strip() for c in sev_df.columns]
sym_col = sev_df.columns[0]
wt_col = sev_df.columns[1]
sev_df[sym_col] = sev_df[sym_col].astype(str).str.strip().str.lower()
sev_df[wt_col] = pd.to_numeric(sev_df[wt_col], errors="coerce").fillna(0.0)
severity_map = dict(zip(sev_df[sym_col], sev_df[wt_col].astype(float)))

# ---------- database init ----------
def init_db():
    conn = sqlite3.connect(DATABASE_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  first_name TEXT,
                  last_name TEXT,
                  dob TEXT,
                  gender TEXT,
                  email TEXT,
                  username TEXT UNIQUE, 
                  password TEXT)''')

    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, symptoms TEXT, prediction TEXT, risk TEXT, ts TEXT)''')
    conn.commit()
    conn.close()

init_db()

# ---------- helpers ----------
def get_db():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def _norm_symptom(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("-", "_").replace(" ", "_")
    # keep only [a-z0-9_], then remove underscores for stable matching
    s = "".join(ch for ch in s if (ch.isalnum() or ch == "_"))
    return s.replace("_", "")

# normalized symptom -> list of canonical symptoms
_SYM_NORM_TO_CANON = {}
for _s in all_symptoms:
    _k = _norm_symptom(_s)
    _SYM_NORM_TO_CANON.setdefault(_k, []).append(_s)

# Common vague/lay terms -> canonical symptom (so "fever" / "cold" work)
COMMON_VAGUE_MAP = {
    "fever": "mild_fever",
    "cold": "runny_nose",
    "sneezing": "continuous_sneezing",
    "stomach ache": "stomach_pain",
    "stomach pain": "stomach_pain",
    "belly pain": "abdominal_pain",
    "diarrhea": "diarrhoea",
    "runny nose": "runny_nose",
    "stuffy nose": "congestion",
    "high fever": "high_fever",
    "mild fever": "mild_fever",
    "skin rash": "skin_rash",
    "rash": "skin_rash",
    "itchy": "itching",
    "vomit": "vomiting",
    "tired": "fatigue",
    "weak": "weakness_in_limbs",
    "chest pain": "chest_pain",
    "back pain": "back_pain",
    "joint pain": "joint_pain",
    "head ache": "headache",
    "muscle pain": "muscle_pain",
    "neck pain": "neck_pain",
    "knee pain": "knee_pain",
}

def map_symptoms(raw_tokens):
    """
    Maps free-form user tokens to canonical model symptoms.
    Returns: (mapped_symptoms, rejected_tokens, mapping_debug)
    """
    mapped = []
    rejected = []
    mapping_debug = []

    for token in raw_tokens:
        token_raw = (token or "").strip()
        token_l = token_raw.lower()

        if not token_raw:
            continue

        # 0) common vague terms (e.g. "fever", "cold")
        if token_l in COMMON_VAGUE_MAP and COMMON_VAGUE_MAP[token_l] in all_symptoms:
            canonical = COMMON_VAGUE_MAP[token_l]
            mapped.append(canonical)
            mapping_debug.append((token_raw, canonical, 99))
            continue

        # 1) exact match (most reliable)
        if token_l in all_symptoms:
            mapped.append(token_l)
            mapping_debug.append((token_raw, token_l, 100))
            continue

        # 2) normalized exact match (e.g. "high fever" -> "high_fever")
        nk = _norm_symptom(token_raw)
        cands = _SYM_NORM_TO_CANON.get(nk, [])
        if len(cands) == 1:
            mapped.append(cands[0])
            mapping_debug.append((token_raw, cands[0], 98))
            continue
        if len(cands) > 1:
            # rare: disambiguate with a strict similarity check
            best = process.extractOne(token_l, cands, scorer=fuzz.token_sort_ratio)
            if best and best[1] >= 92:
                mapped.append(best[0])
                mapping_debug.append((token_raw, best[0], best[1]))
                continue

        # 3) fuzzy match so "fever" can match "mild_fever" etc.
        best = process.extractOne(token_l, all_symptoms, scorer=fuzz.token_sort_ratio)
        if best and best[1] >= 72:
            mapped.append(best[0])
            mapping_debug.append((token_raw, best[0], best[1]))
            continue

        rejected.append(token_raw)
        mapping_debug.append((token_raw, None, 0))

    # de-dupe while preserving order
    mapped_dedup = []
    seen = set()
    for s in mapped:
        if s not in seen:
            seen.add(s)
            mapped_dedup.append(s)

    return mapped_dedup, rejected, mapping_debug

def is_valid_symptoms(input_tokens):
    for token in input_tokens:
        token = token.strip().lower()
        if token in all_symptoms:
            return True
        match = process.extractOne(token, all_symptoms, scorer=fuzz.token_sort_ratio)
        if match and match[1] >= 50:
            return True
    return False

# ---------- routes ----------
@app.route("/")
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        first_name = request.form.get("first_name","").strip()
        last_name  = request.form.get("last_name","").strip()
        dob        = request.form.get("dob","").strip()
        gender     = request.form.get("gender","").strip()
        email      = request.form.get("email","").strip()
        username   = request.form.get("username","").strip()
        password   = request.form.get("password","").strip()

        if not username or not password:
            flash("Enter username and password", "warning")
            return render_template("register.html")

        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO users (first_name, last_name, dob, gender, email, username, password) VALUES (?,?,?,?,?,?,?)",
                (first_name, last_name, dob, gender, email, username, password)
            )
            conn.commit()
            conn.close()
            flash("Registration successful — please log in", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            conn.close()
            flash("Username already exists", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        user = request.form.get("username","").strip()
        pwd = request.form.get("password","").strip()
        conn = get_db()
        row = conn.execute("SELECT id FROM users WHERE username=? AND password=?", (user, pwd)).fetchone()
        conn.close()
        if row:
            session['user_id'] = row['id']
            session['username'] = user
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid credentials", "danger")
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    conn = get_db()
    count_row = conn.execute("SELECT COUNT(*) AS total FROM history WHERE username=?", (session.get('username'),)).fetchone()
    conn.close()
    total_predictions = count_row["total"] if count_row else 0

    return render_template("dashboard.html", user=session.get('username'), total_predictions=total_predictions)

@app.route("/profile")
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    conn = get_db()
    user_row = conn.execute("""
        SELECT id, first_name, last_name, dob, gender, email, username 
        FROM users 
        WHERE id=?
    """, (session['user_id'],)).fetchone()
    conn.close()

    if not user_row:
        flash("User not found", "danger")
        return redirect(url_for('dashboard'))

    return render_template("profile.html", user=user_row)

@app.route("/predict", methods=["GET","POST"])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    result = None
    risk = None
    tip = None
    confidence = None
    top_preds = []
    mapping_debug = []

    if request.method == "POST":
        typed = request.form.get("symptoms", "").strip()
        if not typed:
            flash("Please enter at least one symptom (e.g. fever, cough, cold).", "warning")
            return render_template("predict.html", symptoms_value=typed)

        raw_tokens = [t.strip() for t in typed.replace(";", ",").replace("\n", ",").split(",") if t.strip()]
        mapped_symptoms, rejected, mapping_debug = map_symptoms(raw_tokens)

        if rejected:
            flash("Some words were not recognized: " + ", ".join(rejected[:5]) + ("" if len(rejected) <= 5 else " ..."), "warning")

        if len(mapped_symptoms) < 1:
            flash("Please enter at least one symptom the system can recognize (e.g. fever, cough, headache).", "danger")
            return render_template("predict.html", symptoms_value=typed)

        X_vec = [0.0] * len(all_symptoms)
        for sym in mapped_symptoms:
            idx = all_symptoms.index(sym)
            X_vec[idx] = float(severity_map.get(sym, 1.0))

        X = np.array(X_vec).reshape(1,-1)

        try:
            probs = model.predict_proba(X)[0]
            cls_prob_pairs = list(zip(range(len(probs)), probs))
            cls_prob_pairs.sort(key=itemgetter(1), reverse=True)
            # Show top 5 when we'll show "possible conditions", else top 3
            n_top = 5
            top_k = cls_prob_pairs[:n_top]
            top_preds = []
            for idx, p in top_k:
                label = label_encoder.inverse_transform([idx])[0]
                top_preds.append({"disease": label, "confidence": round(float(p*100),2)})
            best_idx = top_k[0][0]
            result = label_encoder.inverse_transform([best_idx])[0]
            confidence = round(float(max(probs)*100),2)
        except Exception:
            pred_idx = model.predict(X)[0]
            result = label_encoder.inverse_transform([pred_idx])[0]
            confidence = None
            top_preds = [{"disease": result, "confidence": None}]

        # Always show the predicted disease (even for 1 symptom). Optionally hint to add more for accuracy.
        low_confidence = False  # always show prediction; kept for template compatibility
        single_symptom_insufficient = False
        if len(mapped_symptoms) < 3 and confidence is not None and confidence < 40:
            flash(
                "For better accuracy, add more symptoms when you can.",
                "warning"
            )

        if confidence is not None:
            if confidence >= 75: risk="High Risk"
            elif confidence >=45: risk="Medium Risk"
            else: risk="Low Risk"
        else:
            total = sum(X_vec)
            if total > 7: risk="High Risk"
            elif total > 3: risk="Medium Risk"
            else: risk="Low Risk"

        tip = {
            "Low Risk": "Maintain a balanced diet and monitor symptoms.",
            "Medium Risk": "Stay hydrated and consult a doctor if symptoms persist.",
            "High Risk": "Seek medical attention as soon as possible."
        }[risk]

        ts = datetime.now().strftime("%d %b %Y, %I:%M %p")

        conn = get_db()
        cleaned_symptoms_str = ", ".join(mapped_symptoms)
        conn.execute("INSERT INTO history (username, symptoms, prediction, risk, ts) VALUES (?,?,?,?,?)",
                     (session.get('username'), cleaned_symptoms_str, result, risk, ts))
        conn.commit()
        conn.close()

        return render_template("result.html",
                               prediction=result,
                               risk=risk,
                               tip=tip,
                               confidence=confidence,
                               low_confidence=low_confidence,
                               single_symptom_insufficient=single_symptom_insufficient,
                               symptoms=cleaned_symptoms_str,
                               top_preds=top_preds,
                               mapping_debug=mapping_debug)

    return render_template("predict.html", symptoms_value="")

@app.route("/history")
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    conn = get_db()
    rows = conn.execute("SELECT symptoms, prediction, risk, ts FROM history WHERE username=? ORDER BY id DESC",
                         (session.get('username'),)).fetchall()
    conn.close()
    return render_template("history.html", user=session.get('username'), history=rows)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))


# ---------- chatbot ----------
CHATBOT_RESPONSES = {
    "greeting": [
        "Hello! I'm the Life Guard AI assistant. How can I help you today?",
        "Hi there! Ask me about how to use the app, symptoms, or health tips.",
    ],
    "how_to_use": (
        "To get a disease prediction: 1) Go to **Predict Disease** from the dashboard. "
        "2) Enter one or more symptoms in the box (e.g. fever, cough, headache). "
        "3) Click **Predict**. You'll see the predicted condition, confidence, risk level, and advice. "
        "Adding more symptoms usually improves accuracy."
    ),
    "symptoms": (
        "You can type symptoms in plain language, e.g. fever, cold, cough, headache, stomach pain, rash, fatigue. "
        "The system recognizes common terms and maps them to the model. For best results, enter at least 2–3 symptoms."
    ),
    "disclaimer": (
        "Life Guard AI is for informational use only. It does not replace a doctor. "
        "Always consult a healthcare professional for diagnosis and treatment. "
        "If you have an emergency, seek medical help immediately."
    ),
    "thanks": [
        "You're welcome! Stay healthy.",
        "Glad I could help. Take care!",
    ],
    "bye": [
        "Goodbye! Take care of your health.",
        "Bye! Stay safe.",
    ],
    "default": (
        "I can help with: how to use the app, what symptoms to enter, and general health disclaimers. "
        "Try asking 'How do I use the prediction?' or 'What symptoms can I enter?'"
    ),
}

def get_chatbot_reply(user_message):
    """Return a reply string based on user message (simple keyword matching)."""
    msg = (user_message or "").strip().lower()
    if not msg:
        return "Please type a message."
    if any(w in msg for w in ("hi", "hello", "hey", "good morning", "good afternoon")):
        return CHATBOT_RESPONSES["greeting"][0]
    if any(w in msg for w in ("how to use", "how do i", "use the app", "predict", "prediction", "work")):
        return CHATBOT_RESPONSES["how_to_use"]
    if any(w in msg for w in ("symptom", "enter", "what can i type", "fever", "headache")):
        return CHATBOT_RESPONSES["symptoms"]
    if any(w in msg for w in ("doctor", "replace", "accurate", "disclaimer", "medical advice", "emergency")):
        return CHATBOT_RESPONSES["disclaimer"]
    if any(w in msg for w in ("thank", "thanks")):
        return CHATBOT_RESPONSES["thanks"][0]
    if any(w in msg for w in ("bye", "goodbye")):
        return CHATBOT_RESPONSES["bye"][0]
    return CHATBOT_RESPONSES["default"]


@app.route("/chat")
def chat_page():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("chat.html", user=session.get("username"))


@app.route("/api/chat", methods=["POST"])
def chat_api():
    """Accept JSON { \"message\": \"...\" } and return { \"reply\": \"...\" }."""
    if "user_id" not in session:
        return jsonify({"reply": "Please log in to use the chat."}), 401
    data = request.get_json() or {}
    user_message = data.get("message", "").strip()
    reply = get_chatbot_reply(user_message)
    return jsonify({"reply": reply})


# ---------- main ----------
if __name__ == "__main__":
    app.run(debug=True)
