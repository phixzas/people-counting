import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw
import requests
from io import BytesIO

st.title("Live People Counter 👥")

ip_address = st.text_input("Enter IP Webcam Address:", value="192.168.100.134:8080")
URL = f"http://{ip_address}/shot.jpg"
st.write(f"Connecting to: {URL}")

run = st.checkbox("Start Camera")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()
FRAME_WINDOW = st.image([])
COUNT_TEXT = st.empty()

if run:
    try:
        response = requests.get(URL, timeout=5)
        img = Image.open(BytesIO(response.content))
        results = model(img, verbose=False)
        count = 0
        draw = ImageDraw.Draw(img)
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == 0:
                    count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
        draw.text((20, 20), f"PEOPLE: {count}", fill="red")
        COUNT_TEXT.markdown(f"### 👥 People: **{count}**")
        FRAME_WINDOW.image(img)
        st.success(f"Connected! Found {count} people in snapshot")
    except Exception as e:
        st.error(f"Cannot connect to {URL}. Check IP Webcam is ON. Error: {e}")