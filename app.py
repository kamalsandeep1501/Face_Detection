from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import base64
import cv2
import numpy as np

app = Flask(__name__)

# Load your trained model
model = YOLO("runs/detect/train2/weights/best.pt")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["image"]

    # Decode image
    image_data = base64.b64decode(data.split(",")[1])
    np_arr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Run YOLO prediction
    results = model(img)

    # Plot bounding boxes (without confidence)
    annotated_frame = results[0].plot(conf=False)

    # Encode image back to base64
    _, buffer = cv2.imencode('.jpg', annotated_frame)
    encoded_image = base64.b64encode(buffer).decode('utf-8')

    # Extract label
    labels = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        labels.append(label.upper())

    if not labels:
        return jsonify({
            "result": "NO FACE DETECTED",
            "image": None
        })

    return jsonify({
        "result": labels[0],
        "image": f"data:image/jpeg;base64,{encoded_image}"
    })
if __name__ == "__main__":
    app.run(debug=True)