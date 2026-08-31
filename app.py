from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import os
import gc

app = Flask(__name__)
CORS(app)

print("Loading AI person detection model...")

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

        # Resize image before YOLO
        image.thumbnail((640, 640))

        results = model.predict(
            source=image,
            classes=[0],
            conf=0.35,
            imgsz=320,
            device="cpu",
            verbose=False,
            max_det=30,
            stream=False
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

        # Release image/results memory
        del results
        del image
        gc.collect()

        return jsonify({
            "message": "People detected successfully",
            "count": person_count,
            "confidence": confidence_values
        })

    except Exception as error:
        print("Detection Error:", error)
        gc.collect()

        return jsonify({
            "message": "Person detection failed",
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001))
    )