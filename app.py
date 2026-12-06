import cv2
import streamlit as st
from ultralytics import YOLO

st.title("Live People Counter 👥")
st.write("Enter your phone camera IP below")

# --- THIS IS THE NEW SECTION YOU ASKED FOR ---
ip_address = st.text_input("Enter IP Webcam Address:", value="192.168.100.134:8080")
URL = f"http://{ip_address}/video"
st.write(f"Connecting to: {URL}")
# ---------------------------------------------

run = st.checkbox("Start Camera")

model = YOLO("yolov8n.pt")
FRAME_WINDOW = st.image([])
COUNT_TEXT = st.empty()

if run:
    cap = cv2.VideoCapture(URL)
    if not cap.isOpened():
        st.error(f"Cannot connect to {URL}. Check IP Webcam is ON and IP is correct!")
    else:
        st.success("Connected! Counting...")
        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Lost connection. Check phone.")
                break

            results = model(frame, verbose=False)
            count = 0
            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 0:
                        count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(frame, f"PEOPLE: {count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            COUNT_TEXT.markdown(f"### 👥 People: **{count}**")
            FRAME_WINDOW.image(frame)
        cap.release()
else:
    st.info("Enter IP above, then tick Start Camera")