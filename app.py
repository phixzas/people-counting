import streamlit as st
from PIL import Image, ImageDraw
import requests
from io import BytesIO
import numpy as np
import os

st.title("Live People Counter 👥 - No cv2 version")

MODEL_PATH = "yolov8n.onnx"

# Try these in order until one works
MODEL_URLS = [
    "https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n.onnx?download=true",
    "https://huggingface.co/Souparna28/lowpower-vehicle-yolov8n/resolve/main/yolov8n.onnx?download=true",
    "https://huggingface.co/Xuban/yolo_weights_database/resolve/main/yolov8n.onnx?download=true",
]

@st.cache_resource
def load_model():
    import onnxruntime as ort

    # If file is missing OR too small, it is corrupted - delete it
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) < 1000000:
        os.remove(MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        st.info("Downloading YOLO model first time... please wait 30s")
        downloaded = False
        headers = {"User-Agent": "Mozilla/5.0"}
        for url in MODEL_URLS:
            try:
                r = requests.get(url, headers=headers, timeout=60, allow_redirects=True)
                r.raise_for_status()
                # GitHub sometimes returns HTML error page instead of model
                if len(r.content) < 1000000:
                    continue
                with open(MODEL_PATH, "wb") as f:
                    f.write(r.content)
                downloaded = True
                break
            except Exception as e:
                print(f"Failed {url}: {e}")
                continue

        if not downloaded:
            st.error("Could not download model. Please reboot the app and try again.")
            st.stop()

    return ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

session = load_model()

ip_address = st.text_input("Enter IP Webcam Address:", value="192.168.100.134:8080")
URL = f"http://{ip_address}/shot.jpg"
run = st.checkbox("Start Camera")

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def run_yolo(pil_img):
    img = pil_img.convert("RGB").resize((640, 640))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    arr = np.expand_dims(arr, axis=0)

    outputs = session.run(None, {session.get_inputs()[0].name: arr})
    pred = outputs[0][0]  # (84, 8400)
    pred = pred.T  # (8400, 84)

    orig_w, orig_h = pil_img.size
    candidates = []
    for det in pred:
        conf = np.max(det[4:])
        cls = np.argmax(det[4:])
        if cls == 0 and conf > 0.5:
            cx, cy, w, h = det[0:4]
            x1 = int((cx - w / 2) / 640 * orig_w)
            y1 = int((cy - h / 2) / 640 * orig_h)
            x2 = int((cx + w / 2) / 640 * orig_w)
            y2 = int((cy + h / 2) / 640 * orig_h)
            candidates.append((x1, y1, x2, y2, float(conf)))

    # NMS - remove duplicate boxes
    candidates = sorted(candidates, key=lambda x: x[4], reverse=True)
    boxes = []
    for cand in candidates:
        keep = True
        for kept in boxes:
            if iou(cand, kept) > 0.45:
                keep = False
                break
        if keep:
            boxes.append(cand)
    return boxes

if run:
    try:
        response = requests.get(URL, timeout=5)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert("RGB")
        boxes = run_yolo(img)
        draw = ImageDraw.Draw(img)
        for (x1, y1, x2, y2, conf) in boxes:
            draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
            draw.text((x1, max(0, y1 - 12)), f"person {conf:.2f}", fill="red")
        st.image(img, caption=f"People: {len(boxes)}")
        st.success(f"Connected! Found {len(boxes)} people")
    except Exception as e:
        st.error(f"Cannot connect to {URL}. Make sure IP Webcam app is ON. Error: {e}")
else:
    st.info("Enter IP above, then tick Start Camera")