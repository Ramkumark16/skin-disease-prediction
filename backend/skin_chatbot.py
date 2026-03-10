from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import make_pipeline
import numpy as np
from PIL import Image
import io
import random
import os
from tensorflow.keras.models import load_model

import pickle

app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), 'static'),
    template_folder=os.path.join(os.path.dirname(__file__), 'templates')
)
CORS(app)


# Load the real model
model_path = os.path.join(os.path.dirname(__file__), "skin_condition_model.h5")
image_model = load_model(model_path)

encoder_path = os.path.join(os.path.dirname(__file__), "label_encoder.pkl")
with open(encoder_path, "rb") as f:

    label_encoder = pickle.load(f)
condition_advice = {
    "melanoma": {
        "severity": "high",
        "advice": "Seek immediate medical consultation. Avoid sun exposure.",
        "see_doctor": True
    },
    "nevus": {
        "severity": "low",
        "advice": "Generally harmless. Monitor for any changes in size or color.",
        "see_doctor": False
    },
    "seborrheic keratosis": {
        "severity": "low",
        "advice": "Usually benign. Cosmetic removal can be done if needed.",
        "see_doctor": False
    }
}
@app.route("/")
def index():
    return render_template("index.html")
@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(app.static_folder, filename)


@app.route("/upload", methods=["POST"])
def upload():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    image = Image.open(io.BytesIO(file.read())).resize((64, 64)).convert('RGB')
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    prediction = image_model.predict(img_array)
    class_index = np.argmax(prediction)
    predicted_condition = label_encoder.inverse_transform([class_index])[0]

    advice = condition_advice.get(predicted_condition, {
        "severity": "unknown",
        "advice": "No advice available",
        "see_doctor": False
    })

    return jsonify({
        "predicted_condition": predicted_condition,
        "severity": advice.get("severity", "unknown"),
        "advice": advice.get("advice", "No advice available"),
        "see_doctor": advice.get("see_doctor", False)
    })

if __name__ == '__main__':
    app.run(debug=True)
