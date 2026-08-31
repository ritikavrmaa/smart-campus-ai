
from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import os

app = Flask(__name__)
CORS(app)

print("Loading AI person detection model...")

# Lightweight YOLO model
model = YOLO("yolov8n.pt")

print("Model loaded successfully")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Smart Campus AI Head Count Service is running"
    })


@app.route("/count-people", methods=["POST"])
def count_people():
    try:
        if "image" not in request.files:
            return jsonify({
                "message": "No image received"
            }), 400

        image_file = request.files["image"]

        image = Image.open(
            image_file.stream
        ).convert("RGB")

        # Detect only people (class 0)
        # Smaller image size to reduce Render memory usage
        results = model.predict(
            source=image,
            classes=[0],
            conf=0.35,
            imgsz=320,
            device="cpu",
            verbose=False
        )

        boxes = results[0].boxes

        if boxes is None:
            person_count = 0
            confidence_values = []
        else:
            person_count = len(boxes)

            confidence_values = [
                round(float(value), 2)
                for value in boxes.conf
            ]

        return jsonify({
            "message": "People detected successfully",
            "count": person_count,
            "confidence": confidence_values
        })

    except Exception as error:
        print("Detection Error:", error)

        return jsonify({
            "message": "Person detection failed",
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001))
    )

