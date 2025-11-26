import cv2
from ultralytics import YOLO
import time

# Load YOLOv8 model (nano = fastest, small = balanced, medium = best)
model = YOLO("yolov8l.pt")  # best balance of speed + accuracy

# Open webcam
cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Fullscreen window
cv2.namedWindow("YOLOv8 Object Detection", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("YOLOv8 Object Detection",
                     cv2.WND_PROP_FULLSCREEN,
                     cv2.WINDOW_FULLSCREEN)

prev_time = 0

print("🎯 Press Q to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO inference
    results = model(frame, stream=True, conf=0.4)

    object_count = 0
    person_count = 0

    for r in results:
        boxes = r.boxes

        for box in boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            object_count += 1

            if label == "person":
                color = (0, 255, 0)
                person_count += 1
            else:
                color = (255, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label.upper()} {round(conf,2)}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2)

    # FPS calculation
    current_time = time.time()
    fps = int(1 / (current_time - prev_time + 0.001))
    prev_time = current_time

    # UI Panel
    cv2.rectangle(frame, (0, 0), (350, 110), (0, 0, 0), -1)

    cv2.putText(frame, f"FPS: {fps}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(frame, f"Persons: {person_count}",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.putText(frame, f"Objects: {object_count}",
                (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    # Show output
    cv2.imshow("YOLOv8 Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
