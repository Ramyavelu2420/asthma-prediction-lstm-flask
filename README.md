# Asthma Disease Prediction using Deep Learning (LSTM)

This project is a complete end-to-end machine learning application for asthma disease prediction.
It includes data loading, preprocessing, LSTM model training, evaluation, and a Flask web application for user authentication and prediction.

## Project Structure

- `data/` - Place your Kaggle asthma dataset CSV here as `asthma.csv`.
- `models/` - Saved model, scaler, and feature metadata.
- `training/train.py` - Training script for preprocessing, model training, evaluation, and saving artifacts.
- `app.py` - Flask backend for user registration, login, and prediction.
- `templates/` - HTML templates for the web app.
- `static/css/style.css` - Basic CSS styling.

## Setup

1. Create a virtual environment and activate it:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Download the Kaggle asthma dataset and place it at:

```text
data/asthma.csv
```

4. Train the model:

```powershell
python training\train.py
```

5. Run the Flask app:

```powershell
python app.py
```

6. Open your browser at:

```text
http://127.0.0.1:5000
```

## Notes

- The training script saves the trained model to `models/asthma_lstm.h5`.
- The scaler is saved to `models/scaler.pkl`.
- The model uses the dataset feature columns to preprocess user input consistently.
- Authentication is stored in `users.db` using SQLite.
