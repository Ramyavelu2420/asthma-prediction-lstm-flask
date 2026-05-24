import os
import sqlite3
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from tensorflow.keras.models import load_model

# =========================================================
# PATH SETTINGS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "asthma_lstm.h5"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

DATABASE_PATH = BASE_DIR / "users.db"

SECRET_KEY = "super-secret-key"

# =========================================================
# FLASK APP
# =========================================================

app = Flask(
    __name__,
    static_folder="static",
    template_folder="templates"
)

app.config["SECRET_KEY"] = SECRET_KEY
app.config["DATABASE"] = str(DATABASE_PATH)

# =========================================================
# GLOBAL VARIABLES
# =========================================================

model = None
scaler = None
feature_columns: List[str] = []

# =========================================================
# DATABASE FUNCTIONS
# =========================================================

def get_db_connection():
    conn = sqlite3.connect(app.config["DATABASE"])
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()

# =========================================================
# LOAD MODEL FILES
# =========================================================

def load_resources():
    global model, scaler, feature_columns

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found")

    if not SCALER_PATH.exists():
        raise FileNotFoundError("Scaler file not found")

    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError("Feature columns file not found")

    model = load_model(str(MODEL_PATH))

    scaler = joblib.load(str(SCALER_PATH))

    feature_columns = joblib.load(str(FEATURE_COLUMNS_PATH))

# =========================================================
# INPUT PREPROCESSING
# =========================================================

def prepare_input(form_data):

    raw_data = {}

    # Collect form data
    for key, value in form_data.items():

        if key.startswith("feature_"):

            feature_name = key.replace("feature_", "")

            raw_data[feature_name] = value.strip()

    # Create dataframe
    df = pd.DataFrame([raw_data])

    # Convert yes/no values
    for column in df.columns:

        value = str(df[column].iloc[0]).strip().lower()

        if value in ["yes", "y", "true", "1"]:
            df[column] = 1

        elif value in ["no", "n", "false", "0"]:
            df[column] = 0

        else:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # One-hot encoding if needed
    categorical_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if categorical_cols:

        df = pd.get_dummies(
            df,
            columns=categorical_cols,
            drop_first=True
        )

    # Add missing columns
    for column in feature_columns:

        if column not in df.columns:
            df[column] = 0

    # Reorder columns
    df = df[feature_columns]

    # Scale input
    scaled = scaler.transform(df)

    # Convert to LSTM shape
    reshaped = scaled.reshape(
        (scaled.shape[0], 1, scaled.shape[1])
    )

    return reshaped

# =========================================================
# LOGIN CHECK
# =========================================================

def user_is_logged_in():
    return session.get("user_id") is not None

# =========================================================
# STARTUP FUNCTION
# =========================================================

def startup():

    init_db()

    load_resources()

# =========================================================
# ROUTES
# =========================================================

@app.route("/")
def index():

    return render_template(
        "index.html",
        logged_in=user_is_logged_in()
    )

# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        ).strip()

        if not username or not password:

            flash(
                "Username and password required",
                "error"
            )

            return redirect(url_for("register"))

        conn = get_db_connection()

        try:

            conn.execute(
                """
                INSERT INTO users
                (username, password_hash)
                VALUES (?, ?)
                """,
                (
                    username,
                    generate_password_hash(password)
                )
            )

            conn.commit()

            flash(
                "Registration successful",
                "success"
            )

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash(
                "Username already exists",
                "error"
            )

            return redirect(url_for("register"))

        finally:

            conn.close()

    return render_template("register.html")

# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        ).strip()

        conn = get_db_connection()

        user = conn.execute(
            """
            SELECT * FROM users
            WHERE username = ?
            """,
            (username,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(
            user["password_hash"],
            password
        ):

            session["user_id"] = user["id"]
            session["username"] = username

            flash(
                "Login successful",
                "success"
            )

            return redirect(url_for("predict"))

        flash(
            "Invalid username or password",
            "error"
        )

        return redirect(url_for("login"))

    return render_template("login.html")

# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    flash(
        "Logged out successfully",
        "info"
    )

    return redirect(url_for("index"))

# =========================================================
# PREDICTION
# =========================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    global model, scaler, feature_columns

    if not user_is_logged_in():

        return redirect(url_for("login"))

    if request.method == "POST":

        try:

            X = prepare_input(request.form)

            prediction = model.predict(X)

            probability = float(prediction[0][0])

            if probability >= 0.5:
                result = "Positive for Asthma Risk"
            else:
                result = "Negative for Asthma Risk"

            return render_template(
                "result.html",
                result=result,
                probability=round(probability * 100, 2),
                logged_in=user_is_logged_in()
            )

        except Exception as e:

            flash(
                f"Prediction Error: {e}",
                "error"
            )

            return redirect(url_for("predict"))

    return render_template(
        "predict.html",
        feature_columns=feature_columns,
        logged_in=user_is_logged_in()
    )

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    startup()

    app.run(
        debug=True
    )