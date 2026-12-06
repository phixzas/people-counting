import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("http://192.168.1.181:8080/video")

LINE_X = 320
prev_x = {}
count_in = 0
count_out = 0
counted_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 360))
    results = model.track(frame, persist=True, classes=[0], verbose=False)
    cv2.line(frame, (LINE_X, 0), (LINE_X, 360), (0, 255, 0), 3)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            cx = int((x1+x2)/2)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255,0,0), 2)
            cv2.putText(frame, f"ID {track_id}", (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            if track_id in prev_x and track_id not in counted_ids:
                if prev_x[track_id] < LINE_X and cx >= LINE_X:
                    count_in += 1
                    counted_ids.add(track_id)
                elif prev_x[track_id] > LINE_X and cx <= LINE_X:
                    count_out += 1
                    counted_ids.add(track_id)
            prev_x[track_id] = cx

    cv2.putText(frame, f"IN: {count_in}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f"OUT: {count_out}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.imshow("LIVE - Press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"FINAL - IN: {count_in}, OUT: {count_out}")
