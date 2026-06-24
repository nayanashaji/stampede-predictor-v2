from ultralytics import YOLO
import cv2
import time

# Load pretrained YOLO model
model = YOLO("yolov8s.pt")

# Open webcam
cap = cv2.VideoCapture("videos/crowd.mp4")

cv2.namedWindow(
    "Stampede System - Detection",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Stampede System - Detection",
    1280,
    720
)

prev_time = time.time()

frame_count = 0

while True:

    frame_count += 1

    if frame_count % 2 != 0:
        continue

    ret, frame = cap.read()

    if not ret:
        break

    results = model(
        frame,
        conf=0.25,
        imgsz=640,
        verbose=False
        )

    people_count = 0

    for result in results:

        boxes = result.boxes

        for box in boxes:

            class_id = int(box.cls[0])

            if class_id == 0:

                people_count += 1

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                print(
                    f"Center: ({center_x}, {center_y})"
                )

                confidence = float(box.conf[0])

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (center_x, center_y),
                    5,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    f"Person {confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

    cv2.putText(
        frame,
        f"People Count: {people_count}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    display_frame = cv2.resize(
        frame,
        (1280, 720)
    )

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        display_frame,
        f"FPS: {fps:.1f}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow(
        "Stampede System - Detection",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()