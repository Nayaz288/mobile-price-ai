import os
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "knn_model.pkl")

try:
    model = joblib.load(MODEL_PATH)
    print("[OK] Model loaded successfully.")
except Exception as e:
    print(f"[ERROR] Could not load model: {e}")
    model = None

PRICE_RANGE_LABELS = {
    0: "Very Low (Budget)",
    1: "Low (Mid-Range)",
    2: "Medium (Upper Mid)",
    3: "High (Flagship)"
}

# Exact feature order used during model training
# DB column  →  feature name
#  battery       battery_power
#  bluetooth     blue
#  clock_speed   clock_speed
#  dual_sim      dual_sim
#  front_camera  fc
#  four_g        four_g
#  storage       int_memory
#  mobile_depth  m_dep
#  mobile_wt     mobile_wt
#  n_cores       n_cores
#  camera        pc
#  px_height     px_height
#  px_width      px_width
#  ram_mb        ram
#  sc_h          sc_h
#  sc_w          sc_w
#  talk_time     talk_time
#  three_g       three_g
#  touch_screen  touch_screen
#  wifi          wifi
FEATURE_ORDER = [
    'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc',
    'four_g', 'int_memory', 'm_dep', 'mobile_wt', 'n_cores',
    'pc', 'px_height', 'px_width', 'ram', 'sc_h', 'sc_w',
    'talk_time', 'three_g', 'touch_screen', 'wifi'
]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON data provided"}), 400

    missing = [f for f in FEATURE_ORDER if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        features = np.array([[float(data[f]) for f in FEATURE_ORDER]])
        predicted_class = int(model.predict(features)[0])

        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)
            confidence = round(float(np.max(proba)) * 100, 2)

        return jsonify({
            "price_range_class": predicted_class,
            "price_range": PRICE_RANGE_LABELS.get(predicted_class, f"Category {predicted_class}"),
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
