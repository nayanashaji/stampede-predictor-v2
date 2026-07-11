import cv2
import time
from detection.detector import PersonDetector
from analytics.density import DensityAnalyzer
from config import (
    GRID_ROWS,
    GRID_COLS
)
from visualization.overlay import Overlay
from analytics.risk import RiskAnalyzer


detector = PersonDetector()

density = DensityAnalyzer(
    rows=GRID_ROWS,
    cols=GRID_COLS
)

overlay = Overlay()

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

previous_density_grid = None

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % 2 != 0:
        continue

    frame = cv2.resize(
        frame,
        (960, 540)
    )

    height, width = frame.shape[:2]

    detections = detector.detect(frame)

    density_grid = density.calculate(
        detections,
        width,
        height
    )

    people_count = len(detections)

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    frame = overlay.draw(
        frame,
        detections,
        density_grid,
        people_count,
        fps
    )

    risk = RiskAnalyzer()

    risk_grid = risk.calculate(
        density_grid
    )

    display_frame = cv2.resize(
        frame,
        (1280, 720)
    )

    previous_density_grid = [
        row.copy()
        for row in density_grid
    ]

    cv2.imshow(
        "Stampede System - Detection",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()