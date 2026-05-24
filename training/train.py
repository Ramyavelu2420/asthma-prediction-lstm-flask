import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

import joblib
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ======================================================
# PATH SETTINGS
# ======================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "asthma_disease_data.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "asthma_lstm.h5"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.pkl"

TARGET_COLUMN = "Diagnosis"

# ======================================================
# LOAD DATASET
# ======================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset Loaded Successfully")
    print("Dataset Shape:", df.shape)

    return df

# ======================================================
# CLEAN DATA
# ======================================================

def clean_data(df):

    df = df.copy()

    # Remove unwanted columns
    drop_columns = []

    if "PatientID" in df.columns:
        drop_columns.append("PatientID")

    if "DoctorInCharge" in df.columns:
        drop_columns.append("DoctorInCharge")

    if drop_columns:
        df = df.drop(columns=drop_columns)

    # Fill missing values
    for column in df.columns:

        if df[column].dtype == object:

            df[column] = (
                df[column]
                .astype(str)
                .str.strip()
            )

            df[column] = df[column].replace(
                ["", "nan", "None"],
                np.nan
            )

            mode_value = (
                df[column].mode()[0]
                if not df[column].mode().empty
                else "0"
            )

            df[column] = df[column].fillna(mode_value)

        else:

            df[column] = df[column].fillna(
                df[column].median()
            )

    return df

# ======================================================
# PREPARE FEATURES
# ======================================================

def prepare_features(df):

    # Target
    y = df[TARGET_COLUMN].astype(int)

    # Features
    X = df.drop(columns=[TARGET_COLUMN])

    # Convert categorical columns
    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    if categorical_columns:

        X = pd.get_dummies(
            X,
            columns=categorical_columns,
            drop_first=True
        )

    # Save feature names
    feature_columns = X.columns.tolist()

    # Scaling
    scaler = MinMaxScaler()

    X_scaled = scaler.fit_transform(X)

    # Convert to LSTM shape
    X_lstm = X_scaled.reshape(
        X_scaled.shape[0],
        1,
        X_scaled.shape[1]
    )

    return X_lstm, y.values, scaler, feature_columns

# ======================================================
# BUILD MODEL
# ======================================================

def build_model(input_shape):

    model = Sequential()

    model.add(
        LSTM(
            64,
            input_shape=input_shape,
            return_sequences=False
        )
    )

    model.add(Dropout(0.3))

    model.add(Dense(32, activation="relu"))

    model.add(Dropout(0.2))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

# ======================================================
# TRAIN MODEL
# ======================================================

def train():

    tf.keras.backend.clear_session()

    # Load dataset
    df = load_dataset()

    # Clean data
    df = clean_data(df)

    # Prepare features
    X_lstm, y, scaler, feature_columns = prepare_features(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_lstm,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Samples:", X_train.shape[0])
    print("Testing Samples:", X_test.shape[0])

    # Build model
    model = build_model(
        (X_train.shape[1], X_train.shape[2])
    )

    # Early stopping
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Train
    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=2
    )

    # Save model
    model.save(MODEL_PATH)

    # Save scaler
    joblib.dump(scaler, SCALER_PATH)

    # Save feature columns
    joblib.dump(
        feature_columns,
        FEATURE_COLUMNS_PATH
    )

    print("\nModel Saved Successfully")

    # ==================================================
    # EVALUATION
    # ==================================================

    y_pred = (
        model.predict(X_test) >= 0.5
    ).astype(int).flatten()

    print("\n==============================")
    print("MODEL EVALUATION")
    print("==============================")

    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy Score:")
    print(accuracy)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    return history

# ======================================================
# MAIN
# ======================================================

if __name__ == "__main__":

    train()