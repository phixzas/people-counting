import streamlit as st
from PIL import Image, ImageDraw
import requests
from io import BytesIO
import numpy as np
import os

st.title("Live People Counter 👥 - No cv2 version")

@st.cache_resource
def load_model():
    import onnxruntime as ort
    # Download model if not there
    if not os.path.exists("yolov8n.onnx"):
        st.info("Downloading YOLO model first time... please wait 30s")
        url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.onnx"
        r = requests.get(url)
        open("yolov8n.onnx", "wb").write(r.content)
    return ort.InferenceSession("yolov8n.onnx", providers=["CPUExecutionProvider"])

session = load_model()

ip_address = st.text_input("Enter IP Webcam Address:", value="192.168.100.134:8080")
URL = f"http://{ip_address}/shot.jpg"
run = st.checkbox("Start Camera")

def run_yolo(pil_img):
    # Preprocess
    img = pil_img.convert("RGB").resize((640, 640))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    arr = np.expand_dims(arr, axis=0)
    # Inference
    outputs = session.run(None, {session.get_inputs()[0].name: arr})
    pred = outputs[0][0]  # shape (84, 8400)
    pred = pred.T  # (8400, 84)
    boxes = []
    for det in pred:
        conf = np.max(det[4:])
        cls = np.argmax(det[4:])
        if cls == 0 and conf > 0.5:  # class 0 = person
            cx, cy, w, h = det[0:4]
            # Scale back to original image size
            orig_w, orig_h = pil_img.size
            x1 = int((cx - w/2) / 640 * orig_w)
            y1 = int((cy - h/2) / 640 * orig_h)
            x2 = int((cx + w/2) / 640 * orig_w)
            y2 = int((cy + h/2) / 640 * orig_h)
            boxes.append((x1, y1, x2, y2, float(conf)))
    return boxes

if run:
    try:
        response = requests.get(URL, timeout=5)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        boxes = run_yolo(img)
        draw = ImageDraw.Draw(img)
        for (x1, y1, x2, y2, conf) in boxes:
            draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
            draw.text((x1, y1), f"person {conf:.2f}", fill="red")
        st.image(img, caption=f"People: {len(boxes)}")
        st.success(f"Connected! Found {len(boxes)} people")
    except Exception as e:
        st.error(f"Cannot connect to {URL}. Make sure IP Webcam app is ON. Error: {e}")
else:
    st.info("Enter IP above, then tick Start Camera")