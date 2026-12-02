import os
import io
import csv
import uuid
import sqlite3
import logging
import threading
from datetime import datetime
from functools import wraps

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, flash, g, send_file
)
from werkzeug.security import generate_password_hash, check_password_hash


# =========================================================
# PATHS
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "plantguard.db")
MODEL_PATH = os.path.join(BASE_DIR, "trained_model.keras")
METADATA_FILE = os.path.join(BASE_DIR, "PlantGuard_Metadata_Complete.xlsx")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "dataset_embeddings.npz")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================================================
# FLASK
# =========================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# DEMO MODE FLAG
DEMO_MODE = True

@app.context_processor
def inject_demo_mode():
    return dict(demo_mode=DEMO_MODE)

_secret = os.environ.get("SECRET_KEY")
if not _secret:
    logger.warning("SECRET_KEY env var not set - using an insecure development key.")
    _secret = "dev-only-change-me"
app.secret_key = _secret

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


# =========================================================
# CONFIG (must match Train_plant_disease.ipynb)
# =========================================================
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
TARGET_SIZE = (128, 128)          # notebook: image_size=(128, 128)
LOW_CONFIDENCE = 0.60             # below this the UI can warn the user

# Alphabetical folder order = label order used by image_dataset_from_directory
CLASS_NAMES = [
    'Cinammon_RoughBark',
    'Cinammon_StripeCanker',
    'Cinammon__healthy_leaves',
    'Cinammon__leaf_spot_disease',
    'Coffee__Healthy',
    'Coffee__Leaf_rust',
    'Coffee__Miner',
    'Coffee__Phoma',
    'Tea_Healthy',
    'Tea_algal_spot',
    'Tea_gray_blight',
    'Tea_red_leaf_spot'
]


# =========================================================
# TENSORFLOW + MODEL
# =========================================================
tf = None
model = None
predict_lock = threading.Lock()

try:
    import tensorflow as tf
    logger.info("TensorFlow imported successfully.")
except ImportError:
    logger.warning("TensorFlow not installed - prediction disabled.")

if tf is not None:
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            output_shape = model.output_shape
            if isinstance(output_shape, list):
                raise RuntimeError("Model has multiple outputs; expected one.")
            if output_shape[-1] != len(CLASS_NAMES):
                logger.error(
                    "MODEL CLASS MISMATCH: model outputs %s classes, CLASS_NAMES has %s.",
                    output_shape[-1], len(CLASS_NAMES),
                )
                model = None
            else:
                logger.info("Disease model loaded successfully.")
        except Exception as e:
            logger.exception("Model loading failed: %s", e)
            model = None
    else:
        logger.warning("trained_model.keras not found - prediction unavailable.")


# =========================================================
# OPTIONAL LEAF VALIDATION (needs dataset_embeddings.npz)
# =========================================================
leaf_embedder = None
dataset_emb = None
dataset_emb_norm = None
mobilenet_preprocess = None

if tf is not None and os.path.exists(EMBEDDINGS_PATH):
    try:
        from keras.applications.mobilenet_v2 import (
            MobileNetV2, preprocess_input as mobilenet_preprocess
        )
        leaf_base = MobileNetV2(
            weights="imagenet", include_top=False, pooling="avg",
            input_shape=(224, 224, 3),
        )
        data = np.load(EMBEDDINGS_PATH, allow_pickle=False)
        dataset_emb = np.asarray(data["emb"], dtype=np.float32)
        if dataset_emb.ndim != 2 or dataset_emb.shape[1] != 1280:
            raise ValueError("Embeddings do not match MobileNetV2 (expected N x 1280).")
        dataset_emb_norm = np.linalg.norm(dataset_emb, axis=1)
        leaf_embedder = leaf_base
        logger.info("Leaf validation loaded.")
    except Exception as e:
        logger.exception("Leaf validation unavailable: %s", e)
        leaf_embedder = dataset_emb = dataset_emb_norm = None
else:
    logger.info("Leaf validation disabled (no embeddings file).")


# =========================================================
# OPTIONAL PDF / QR
# =========================================================
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib import colors
    from reportlab.lib.utils import ImageReader, simpleSplit
except ImportError:
    canvas = colors = ImageReader = simpleSplit = None
    logger.warning("ReportLab not installed - PDF export disabled.")

try:
    import qrcode
except ImportError:
    qrcode = None


# =========================================================
# DATABASE
# =========================================================
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, timeout=30)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def ensure_tables_and_columns():
    db = get_db()

    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            image_path TEXT,
            predicted_class TEXT,
            confidence REAL,
            severity TEXT,
            soil TEXT,
            weather TEXT,
            solution TEXT,
            tips TEXT,
            dosage TEXT,
            biochemical TEXT,
            agronomic TEXT,
            preventive TEXT,
            spray_interval TEXT,
            chemicals TEXT,
            organic TEXT,
            metadata_source TEXT,
            plant_name TEXT,
            predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            tags TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    existing = {r["name"] for r in db.execute("PRAGMA table_info(predictions)").fetchall()}
    required = {
        "user_id": "INTEGER", "image_path": "TEXT", "predicted_class": "TEXT",
        "confidence": "REAL", "severity": "TEXT", "soil": "TEXT", "weather": "TEXT",
        "solution": "TEXT", "tips": "TEXT", "dosage": "TEXT", "biochemical": "TEXT",
        "agronomic": "TEXT", "preventive": "TEXT", "spray_interval": "TEXT",
        "chemicals": "TEXT", "organic": "TEXT", "metadata_source": "TEXT",
        "plant_name": "TEXT", "predicted_at": "TIMESTAMP", "tags": "TEXT",
    }
    for column, dtype in required.items():
        if column not in existing:
            db.execute(f"ALTER TABLE predictions ADD COLUMN {column} {dtype}")

    # Older databases may lack created_at on users.
    user_cols = {r["name"] for r in db.execute("PRAGMA table_info(users)").fetchall()}
    if "created_at" not in user_cols:
        db.execute("ALTER TABLE users ADD COLUMN created_at TIMESTAMP")

    db.commit()
    logger.info("Database initialized successfully.")


def resolve_image_path(stored_path):
    """Always map a stored path to this machine's upload folder."""
    filename = os.path.basename((stored_path or "").replace("\\", "/"))
    return os.path.join(UPLOAD_FOLDER, filename) if filename else ""


def fix_db_image_paths():
    db = get_db()
    for row in db.execute("SELECT id, image_path FROM predictions").fetchall():
        old = row["image_path"]
        if not old:
            continue
        new = resolve_image_path(old)
        if new and old != new:
            db.execute("UPDATE predictions SET image_path=? WHERE id=?", (new, row["id"]))
    db.commit()


# =========================================================
# METADATA
# =========================================================
def clean_value(value):
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def norm(value):
    """Case/whitespace-insensitive key for matching."""
    return " ".join(clean_value(value).lower().split())


def _prepare(df):
    if df.empty:
        return df
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].copy()
    for col in ("Disease", "Soil", "Weather"):
        df["_" + col] = df[col].map(norm) if col in df.columns else ""
    return df


metadata_generic_df = pd.DataFrame()
metadata_full_df = pd.DataFrame()

try:
    if os.path.exists(METADATA_FILE):
        metadata_generic_df = _prepare(pd.read_excel(METADATA_FILE, sheet_name="Generic_Metadata"))
        metadata_full_df = _prepare(pd.read_excel(METADATA_FILE, sheet_name="Full_Metadata_Combinations"))
        logger.info("Excel metadata loaded successfully.")
    else:
        logger.warning("Metadata Excel file not found.")
except Exception as e:
    logger.exception("Metadata loading failed: %s", e)


def lookup_metadata(disease, soil="", weather=""):
    d, s, w = norm(disease), norm(soil), norm(weather)

    fallback = {
        "severity": "Unknown", "solution": "No data available.", "dosage": "",
        "biochemical": "", "agronomic": "", "preventive": "", "spray_interval": "",
        "tips": "", "chemicals": "", "organic": "", "metadata_source": "fallback",
    }

    def make_result(row, source):
        return {
            "severity": clean_value(row.get("Severity")),
            "solution": clean_value(row.get("Precise Solutions")),
            "dosage": clean_value(row.get("Dosage")),
            "biochemical": clean_value(row.get("Biochemical Treatment")),
            "agronomic": clean_value(row.get("Agronomic Tips")),
            "preventive": clean_value(row.get("Preventive Measures")),
            "spray_interval": clean_value(row.get("Spray Interval")),
            "tips": clean_value(row.get("Agronomic Tips")),
            "chemicals": clean_value(row.get("Biochemical Treatment")),
            "organic": "",
            "metadata_source": source,
        }

    if s and w and not metadata_full_df.empty and "_Disease" in metadata_full_df:
        match = metadata_full_df[
            (metadata_full_df["_Disease"] == d)
            & (metadata_full_df["_Soil"] == s)
            & (metadata_full_df["_Weather"] == w)
        ]
        if not match.empty:
            return make_result(match.iloc[0], "matched")

    if not metadata_generic_df.empty and "_Disease" in metadata_generic_df:
        match = metadata_generic_df[metadata_generic_df["_Disease"] == d]
        if not match.empty:
            return make_result(match.iloc[0], "generic")

    return fallback


# =========================================================
# IMAGE / PREDICTION HELPERS
# =========================================================
def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess(file_path):
    # The model was trained on raw 0-255 pixels (no Rescaling layer), so do NOT normalise.
    with Image.open(file_path) as img:
        img = img.convert("RGB").resize(TARGET_SIZE)
        arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict_image(file_path):
    if model is None:
        raise RuntimeError("Disease model is unavailable.")

    x = preprocess(file_path)
    with predict_lock:
        preds = np.asarray(model.predict(x, verbose=0))

    if preds.ndim != 2 or preds.shape[0] != 1 or preds.shape[1] != len(CLASS_NAMES):
        raise RuntimeError("Model output does not match CLASS_NAMES.")

    probs = preds[0]
    index = int(np.argmax(probs))
    return index, float(probs[index]), probs


def plant_from_class(disease):
    name = disease.lower()
    if "coffee" in name:
        return "Coffee"
    if "tea" in name:
        return "Tea"
    if "cinammon" in name or "cinnamon" in name:
        return "Cinnamon"
    return "Unknown"


def is_valid_leaf_image(image_path, threshold=0.55):
    if leaf_embedder is None or dataset_emb is None or dataset_emb_norm is None:
        return True
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB").resize((224, 224))
            arr = np.asarray(img, dtype=np.float32)
        arr = np.expand_dims(mobilenet_preprocess(arr), axis=0)

        with predict_lock:
            vector = leaf_embedder.predict(arr, verbose=0)[0]

        sims = np.dot(dataset_emb, vector) / (dataset_emb_norm * np.linalg.norm(vector) + 1e-12)
        best = float(np.max(sims))
        logger.info("Leaf similarity: %.4f", best)
        return best >= threshold
    except Exception as e:
        logger.exception("Leaf validation failed: %s", e)
        return True  # optional check - never reject because it errored


def image_url_for(stored_path):
    filename = os.path.basename((stored_path or "").replace("\\", "/"))
    return url_for("static", filename="uploads/" + filename) if filename else ""


def remove_image(stored_path):
    path = resolve_image_path(stored_path)
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            logger.warning("Could not delete image: %s", path)


# =========================================================
# AUTH
# =========================================================
def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Please log in again."}), 401
            return redirect(url_for("login"))
        return function(*args, **kwargs)
    return wrapper


# =========================================================
# PAGES
# =========================================================
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about2")
def about2():
    return render_template("about2.html")


@app.route("/about")
def about():
    return redirect(url_for("about2"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = get_db().execute(
            "SELECT id, password FROM users WHERE email=?", (email,)
        ).fetchone()

        if user and check_password_hash(user["password"], password):
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("index"))

        flash("Invalid email or password.")

    return render_template("login.html")


# SECURITY NOTE: this lets anyone who knows an email reset that account's
# password. Fine for a local demo; before deploying, replace with an emailed,
# expiring reset token.
@app.route("/forgot", methods=["GET", "POST"])
def forgot():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not email or not password or not confirm:
            flash("Please fill in all fields.", "error")
            return render_template("forgot.html")
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("forgot.html")
        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("forgot.html")

        db = get_db()
        user = db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        if user is None:
            flash("No account found with this email address.", "error")
            return render_template("forgot.html")

        db.execute(
            "UPDATE users SET password=? WHERE id=?",
            (generate_password_hash(password), user["id"]),
        )
        db.commit()

        flash("Password reset successfully. Please sign in.", "success")
        return redirect(url_for("login"))

    return render_template("forgot.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or "@" not in email or len(password) < 6:
            flash("Enter valid details. Password must contain at least 6 characters.")
            return render_template("register.html")

        db = get_db()
        try:
            db.execute(
                "INSERT INTO users(name, email, password) VALUES (?, ?, ?)",
                (name, email, generate_password_hash(password)),
            )
            db.commit()
            flash("Account created successfully.")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            db.rollback()
            flash("Email already registered.")

    return render_template("register.html")


@app.route("/index")
@login_required
def index():
    return render_template("index.html")


@app.route("/result")
@login_required
def result_page():
    return render_template("result.html")


@app.route("/history")
@login_required
def history_page():
    try:
        user_id = session.get("user_id")
        rows = get_db().execute(
            "SELECT * FROM predictions WHERE user_id=? ORDER BY predicted_at DESC, id DESC",
            (user_id,),
        ).fetchall()

        history = []
        for row in rows:
            item = dict(row)
            item["image_url"] = image_url_for(item.get("image_path"))
            history.append(item)

        logger.info("Retrieved %d history records for user_id=%s", len(history), user_id)
        return render_template("history.html", history=history)
    except Exception as e:
        logger.exception("Error loading history page for user_id=%s: %s", session.get("user_id"), e)
        flash("Could not load prediction history. Please try again.", "error")
        return render_template("history.html", history=[])


@app.route("/view/<int:id>")
@login_required
def view(id):
    row = get_db().execute(
        "SELECT * FROM predictions WHERE id=? AND user_id=?",
        (id, session["user_id"]),
    ).fetchone()

    if row is None:
        flash("Prediction not found.")
        return redirect(url_for("history_page"))

    prediction = dict(row)
    prediction["image_url"] = image_url_for(prediction.get("image_path"))
    return render_template("view_result.html", prediction=prediction)


# =========================================================
# PREDICTION API
# =========================================================
@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    image_file = request.files.get("image")

    if not image_file or not image_file.filename:
        return jsonify({"error": "Please select an image."}), 400

    if not allowed(image_file.filename):
        return jsonify({"error": "Only PNG, JPG, JPEG and WEBP images are allowed."}), 400

    if model is None:
        return jsonify({
            "error": "Disease model is unavailable. Check TensorFlow and trained_model.keras."
        }), 503

    soil = request.form.get("soil", "").strip()
    weather = request.form.get("weather", "").strip()
    user_plant = request.form.get("plant", "").strip()

    extension = image_file.filename.rsplit(".", 1)[1].lower()
    filename = uuid.uuid4().hex + "." + extension
    image_path = os.path.join(UPLOAD_FOLDER, filename)

    try:
        image_file.save(image_path)

        # Confirm it is a real image.
        with Image.open(image_path) as check_image:
            check_image.verify()

        if not is_valid_leaf_image(image_path):
            remove_image(image_path)
            return jsonify({"error": "Please upload a clear plant leaf image."}), 400

        index, confidence, probabilities = predict_image(image_path)
        disease = CLASS_NAMES[index]
        plant_name = user_plant or plant_from_class(disease)
        metadata = lookup_metadata(disease, soil, weather)

        db = get_db()
        cursor = db.execute(
            """
            INSERT INTO predictions (
                user_id, image_path, predicted_class, confidence, severity,
                soil, weather, solution, tips, dosage, biochemical, agronomic,
                preventive, spray_interval, chemicals, organic, metadata_source,
                plant_name, tags
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session["user_id"], image_path, disease, confidence,
                metadata["severity"], soil, weather, metadata["solution"],
                metadata["tips"], metadata["dosage"], metadata["biochemical"],
                metadata["agronomic"], metadata["preventive"],
                metadata["spray_interval"], metadata["chemicals"],
                metadata["organic"], metadata["metadata_source"], plant_name, "",
            ),
        )
        db.commit()

        return jsonify({
            "success": True,
            "id": cursor.lastrowid,
            "predicted_class": disease,
            "confidence": confidence,
            "low_confidence": confidence < LOW_CONFIDENCE,
            "image_url": url_for("static", filename="uploads/" + filename),
            "severity": metadata["severity"],
            "soil": soil,
            "weather": weather,
            "solution": metadata["solution"],
            "tips": metadata["tips"],
            "dosage": metadata["dosage"],
            "biochemical": metadata["biochemical"],
            "agronomic": metadata["agronomic"],
            "preventive": metadata["preventive"],
            "spray_interval": metadata["spray_interval"],
            "chemicals": metadata["chemicals"],
            "organic": metadata["organic"],
            "metadata_source": metadata["metadata_source"],
            "plant_name": plant_name,
            "tags": "",
            "probabilities": {
                CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))
            },
        })

    except UnidentifiedImageError:
        remove_image(image_path)
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    except Exception as e:
        logger.exception("Prediction error: %s", e)
        remove_image(image_path)
        return jsonify({"error": "Prediction failed. Please try another image."}), 500


# =========================================================
# TAGS / DELETE
# =========================================================
@app.route("/add_tags/<int:id>", methods=["POST"])
@login_required
def add_tags(id):
    parts = []
    for tag in request.form.get("tags", "").replace(",", " ").split():
        tag = tag.strip().lstrip("#")
        safe = "".join(ch for ch in tag if ch.isalnum() or ch in ("-", "_"))
        if safe and safe not in parts:
            parts.append(safe)
    tags_to_store = ",".join(parts)

    db = get_db()
    row = db.execute(
        "SELECT id FROM predictions WHERE id=? AND user_id=?", (id, session["user_id"])
    ).fetchone()
    if row is None:
        return jsonify({"error": "Prediction not found."}), 404

    db.execute(
        "UPDATE predictions SET tags=? WHERE id=? AND user_id=?",
        (tags_to_store, id, session["user_id"]),
    )
    db.commit()
    return jsonify({"success": True, "tags": tags_to_store})


# GET is kept so existing <a href> buttons in your templates keep working.
@app.route("/delete_prediction/<int:id>", methods=["GET", "POST"])
@login_required
def delete_prediction(id):
    db = get_db()
    row = db.execute(
        "SELECT image_path FROM predictions WHERE id=? AND user_id=?",
        (id, session["user_id"]),
    ).fetchone()

    if row:
        db.execute("DELETE FROM predictions WHERE id=? AND user_id=?", (id, session["user_id"]))
        db.commit()
        remove_image(row["image_path"])

    return redirect(url_for("history_page"))


@app.route("/delete_all_history", methods=["GET", "POST"])
@login_required
def delete_all_history():
    db = get_db()
    rows = db.execute(
        "SELECT image_path FROM predictions WHERE user_id=?", (session["user_id"],)
    ).fetchall()

    db.execute("DELETE FROM predictions WHERE user_id=?", (session["user_id"],))
    db.commit()

    for row in rows:
        remove_image(row["image_path"])

    return redirect(url_for("history_page"))


# =========================================================
# EXPORTS
# =========================================================
@app.route("/export_csv")
@login_required
def export_csv():
    rows = get_db().execute(
        "SELECT * FROM predictions WHERE user_id=? ORDER BY predicted_at DESC",
        (session["user_id"],),
    ).fetchall()

    output = io.StringIO()
    writer = csv.writer(output)

    if rows:
        headers = rows[0].keys()
        writer.writerow(headers)
        for row in rows:
            writer.writerow([row[c] for c in headers])
    else:
        writer.writerow(["No prediction history found"])

    memory_file = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    return send_file(
        memory_file, mimetype="text/csv", as_attachment=True,
        download_name="PlantGuard_History.csv",
    )


@app.route("/export_pdf/<int:id>")
@login_required
def export_pdf(id):
    if canvas is None:
        return jsonify({"error": "Install reportlab to export PDF."}), 503

    row = get_db().execute(
        "SELECT * FROM predictions WHERE id=? AND user_id=?", (id, session["user_id"])
    ).fetchone()

    if row is None:
        flash("Prediction not found.")
        return redirect(url_for("history_page"))

    record = dict(row)
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    GREEN_DARK = colors.HexColor("#0b3d2e")
    GREEN = colors.HexColor("#166d4f")
    text_width = width - 100

    def footer():
        pdf.setFont("Helvetica", 9)
        pdf.setFillColor(colors.grey)
        pdf.drawString(40, 25, "Generated by PlantGuard AI")

    def new_page():
        footer()
        pdf.showPage()
        return height - 50

    # Header (first page)
    pdf.setFillColor(GREEN_DARK)
    pdf.rect(0, height - 85, width, 85, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(40, height - 48, "PlantGuard AI - Disease Report")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(40, height - 68, f"Report ID: {id}")
    pdf.drawString(180, height - 68, datetime.now().strftime("%Y-%m-%d %H:%M"))

    y = height - 120

    # Leaf image
    image_path = resolve_image_path(record.get("image_path"))
    if image_path and os.path.exists(image_path):
        try:
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                im.thumbnail((420, 300))
                img_buf = io.BytesIO()
                im.save(img_buf, format="PNG")
            img_buf.seek(0)
            pdf.drawImage(
                ImageReader(img_buf), 40, y - 160, width=210, height=150,
                preserveAspectRatio=True, anchor="sw",
            )
            y -= 180
        except Exception as e:
            logger.warning("PDF image error: %s", e)

    fields = [
        ("Disease", record.get("predicted_class")),
        ("Plant", record.get("plant_name")),
        ("Severity", record.get("severity")),
        ("Confidence", f"{(record.get('confidence') or 0) * 100:.2f}%"),
        ("Soil", record.get("soil")),
        ("Weather", record.get("weather")),
        ("Date", str(record.get("predicted_at"))),
        ("Tags", record.get("tags")),
    ]

    for label, value in fields:
        if y < 60:
            y = new_page()
        pdf.setFillColor(GREEN_DARK)
        pdf.setFont("Helvetica-Bold", 10)
        pdf.drawString(40, y, f"{label}:")
        pdf.setFillColor(colors.black)
        pdf.setFont("Helvetica", 10)
        pdf.drawString(145, y, str(value or "Not available")[:85])
        y -= 17

    y -= 8

    sections = [
        ("Solution", record.get("solution")),
        ("Agronomic Tips", record.get("agronomic") or record.get("tips")),
        ("Chemicals", record.get("chemicals") or record.get("biochemical")),
        ("Dosage", record.get("dosage")),
        ("Preventive Measures", record.get("preventive")),
        ("Spray Interval", record.get("spray_interval")),
        ("Organic Alternatives", record.get("organic")),
    ]

    for title, content in sections:
        if not content:
            continue

        if y < 90:
            y = new_page()

        pdf.setFont("Helvetica-Bold", 12)
        pdf.setFillColor(GREEN)
        pdf.drawString(40, y, title)
        y -= 17

        for paragraph in str(content).splitlines():
            # Wrap long lines instead of cutting them off.
            for line in simpleSplit(paragraph, "Helvetica", 10, text_width) or [""]:
                if y < 55:
                    y = new_page()
                pdf.setFont("Helvetica", 10)   # re-apply after any page break
                pdf.setFillColor(colors.black)
                pdf.drawString(50, y, line)
                y -= 14
        y -= 10

    footer()
    pdf.save()
    buffer.seek(0)

    return send_file(
        buffer, mimetype="application/pdf", as_attachment=True,
        download_name=f"PlantGuard_Report_{id}.pdf",
    )


@app.route("/qr/<int:id>")
@login_required
def qr_code(id):
    if qrcode is None:
        return jsonify({"error": "Install qrcode[pil] to generate QR codes."}), 503

    row = get_db().execute(
        "SELECT id FROM predictions WHERE id=? AND user_id=?", (id, session["user_id"])
    ).fetchone()
    if row is None:
        return jsonify({"error": "Prediction not found."}), 404

    qr_image = qrcode.make(url_for("view", id=id, _external=True))
    buffer = io.BytesIO()
    qr_image.save(buffer, kind="PNG")
    buffer.seek(0)
    return send_file(buffer, mimetype="image/png")


# =========================================================
# ERRORS
# =========================================================
@app.errorhandler(404)
def page_not_found(error):
    return render_template("error.html", error="Page not found."), 404


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Image size must be less than 10 MB."}), 413


@app.errorhandler(500)
def server_error(error):
    logger.exception("Unhandled error: %s", error)
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error."}), 500
    return render_template("error.html", error="Something went wrong."), 500


# =========================================================
# STARTUP
# =========================================================
with app.app_context():
    ensure_tables_and_columns()
    fix_db_image_paths()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)