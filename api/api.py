from flask import Flask, request, jsonify
import pandas as pd
import traceback
from src.preprocessing import load_csv, split_features_target, train_test_preprocess, build_preprocessor
from src.training import train_and_evaluate_models
import joblib
import os

app = Flask(__name__)

# Very small example: /train will read uploaded CSV and train (synchronously)
@app.route("/train", methods=["POST"])
def train():
    """
    Expects JSON with:
    {
      "path": optional local path,
      "target": "target_column_name",
      "n_estimators": 50,
      "test_size": 0.2
    }
    """
    try:
        data = request.json
        if not data:
            return jsonify({"error": "Provide JSON body"}), 400
        target = data.get("target")
        path = data.get("path")
        n_estimators = int(data.get("n_estimators", 100))
        test_size = float(data.get("test_size", 0.2))
        do_tune = bool(data.get("do_tune", False))
        if not path:
            return jsonify({"error": "path to CSV required"}), 400
        df = pd.read_csv(path)
        results = train_and_evaluate_models(df, target, problem_type=None, test_size=test_size, n_estimators=n_estimators, n_bootstraps=10, do_tune=do_tune)
        return jsonify({"status": "ok", "results": results}), 200
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict using an uploaded model artifact - expects JSON:
    {
      "model_path": "models/best.pkl",
      "data": <list-of-dicts> or path
    }
    """
    try:
        payload = request.json
        model_path = payload.get("model_path")
        data = payload.get("data")
        if model_path is None or data is None:
            return jsonify({"error": "model_path and data required"}), 400
        model = joblib.load(model_path)
        df = pd.DataFrame(data)
        preds = model.predict(df)
        return jsonify({"predictions": preds.tolist()}), 200
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
