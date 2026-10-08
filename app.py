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


import base64
import io

@app.route("/count-people", methods=["POST"])
def count_people():
    try:
        image = None
        if "image" in request.files:
            image_file = request.files["image"]
            image = Image.open(image_file.stream).convert("RGB")
        elif request.is_json and ("image" in request.json or "image_base64" in request.json):
            raw_b64 = request.json.get("image_base64") or request.json.get("image")
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            image_bytes = base64.b64decode(raw_b64)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        elif request.form and "image_base64" in request.form:
            raw_b64 = request.form.get("image_base64")
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            image_bytes = base64.b64decode(raw_b64)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        else:
            return jsonify({
                "success": False,
                "message": "No image received. Send multipart file 'image' or JSON with 'image_base64'"
            }), 400

        # Resize image before YOLO
        image.thumbnail((1280, 1280))

        results = model.predict(
            source=image,
            classes=[0],
            conf=float(request.args.get("conf", 0.35)),
            imgsz=320,
            device="cpu",
            verbose=False,
            max_det=300,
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
            "success": True,
            "message": "People detected successfully",
            "count": person_count,
            "confidence": confidence_values
        })

    except Exception as error:
        print("Detection Error:", error)
        gc.collect()

        return jsonify({
            "success": False,
            "message": "Person detection failed",
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001))
    )