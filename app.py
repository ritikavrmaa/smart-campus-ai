from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageOps
import os
import gc
import base64
import io

app = Flask(__name__)
CORS(app)

print("Loading AI person detection model...")
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    local_weights = os.path.join(BASE_DIR, "yolov8n.pt")
    model = YOLO(local_weights if os.path.exists(local_weights) else "yolov8n.pt")
    model_loaded = True
    print("Model loaded successfully")
except Exception as e:
    model_loaded = False
    model_error = str(e)
    print("Failed to load model:", e)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service": "Smart Campus AI Head Count Service",
        "status": "online",
        "model": "YOLOv8n",
        "endpoints": ["/count-people", "/health"]
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy" if model_loaded else "unhealthy",
        "model_loaded": model_loaded,
        "model_name": "YOLOv8n",
        "target_class": "person (class 0)",
        "max_detections": 300,
        "default_confidence": 0.35
    })


@app.route("/count-people", methods=["POST"])
def count_people():
    if not model_loaded:
        return jsonify({
            "success": False,
            "message": "AI model is not loaded",
            "error": "Model initialization failed"
        }), 503

    try:
        image = None
        try:
            # 1. Multipart file upload
            if "image" in request.files:
                image_file = request.files["image"]
                image = ImageOps.exif_transpose(Image.open(image_file.stream)).convert("RGB")
            # 2. JSON Base64 upload
            elif request.is_json and ("image" in request.json or "image_base64" in request.json):
                raw_b64 = request.json.get("image_base64") or request.json.get("image")
                if not raw_b64:
                    return jsonify({"success": False, "message": "Empty image data"}), 400
                if "," in raw_b64:
                    raw_b64 = raw_b64.split(",", 1)[1]
                image_bytes = base64.b64decode(raw_b64)
                image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
            # 3. URL encoded form Base64
            elif request.form and ("image_base64" in request.form or "image" in request.form):
                raw_b64 = request.form.get("image_base64") or request.form.get("image")
                if not raw_b64:
                    return jsonify({"success": False, "message": "Empty image data"}), 400
                if "," in raw_b64:
                    raw_b64 = raw_b64.split(",", 1)[1]
                image_bytes = base64.b64decode(raw_b64)
                image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
            else:
                return jsonify({
                    "success": False,
                    "message": "No image received. Send multipart file 'image' or JSON with 'image_base64'"
                }), 400
        except Exception as img_err:
            return jsonify({
                "success": False,
                "message": "Invalid or corrupted image file",
                "error": str(img_err)
            }), 400

        # Optimization: Resize high-res camera photos for responsive CPU & low-RAM inference
        image.thumbnail((960, 960))

        conf_threshold = float(request.args.get("conf", 0.35))
        if request.is_json and request.json.get("conf"):
            conf_threshold = float(request.json.get("conf"))

        # YOLO inference filtering strictly class 0 (person)
        results = model.predict(
            source=image,
            classes=[0],
            conf=conf_threshold,
            imgsz=320,
            device="cpu",
            verbose=False,
            max_det=300,
            stream=False
        )

        boxes = results[0].boxes
        person_count = 0
        confidence_values = []
        detections = []

        # Create annotated image with green bounding boxes
        annotated_image = image.copy()
        draw = ImageDraw.Draw(annotated_image)

        if boxes is not None and len(boxes) > 0:
            person_count = len(boxes)
            for idx, box in enumerate(boxes):
                conf = round(float(box.conf[0]), 2)
                confidence_values.append(conf)
                coords = [round(float(c), 1) for c in box.xyxy[0].tolist()]
                detections.append({
                    "id": idx + 1,
                    "box": coords,
                    "confidence": conf,
                    "label": f"Person {idx + 1} ({int(conf * 100)}%)"
                })
                # Draw box
                draw.rectangle(coords, outline="#00FF66", width=3)

        # Convert annotated image to Base64
        buf = io.BytesIO()
        annotated_image.save(buf, format="JPEG", quality=80)
        annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        # Memory cleanup
        del results
        del annotated_image
        del image
        gc.collect()

        return jsonify({
            "success": True,
            "message": f"{person_count} person(s) detected successfully",
            "count": person_count,
            "confidence": confidence_values,
            "detections": detections,
            "annotated_image": annotated_b64
        })

    except Exception as error:
        print("Detection Error:", error)
        gc.collect()

        return jsonify({
            "success": False,
            "message": "Person detection failed: " + str(error),
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001))
    )