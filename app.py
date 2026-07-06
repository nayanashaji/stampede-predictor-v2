from detection.detector import PersonDetector
from analytics.density import DensityAnalyzer
from config import (
    GRID_ROWS,
    GRID_COLS
)
import cv2
import time


detector = PersonDetector()

density = DensityAnalyzer(
    rows=GRID_ROWS,
    cols=GRID_COLS
)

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

    results = detector.detect(frame)

    density_grid = density.calculate(
        detections,
        width,
        height
    )

    people_count = len(detections)

    cell_width = width // density.cols
    cell_height = height // density.rows

    for detection in detections:

        cv2.rectangle(
            frame,
            (detection.x1, detection.y1),
            (detection.x2, detection.y2),
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (detection.center_x, detection.center_y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            f"Person {detection.confidence:.2f}",
            (detection.x1, detection.y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    for i in range(1, density.cols):

        cv2.line(
            frame,
            (i * cell_width, 0),
            (i * cell_width, height),
            (255, 255, 0),
            2
        )

    for i in range(1, density.rows):

        cv2.line(
            frame,
            (0, i * cell_height),
            (width, i * cell_height),
            (255, 255, 0),
            2
        )

    for row in range(density.rows):

        for col in range(density.cols):

            text = str(density_grid[row][col])

            x = col * cell_width + cell_width // 2 - 10
            y = row * cell_height + cell_height // 2

            cv2.putText(
                frame,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 255),
                2
            )

    risk_grid = []

    for row in density_grid:

        risk_row = []

        for count in row:

            if count <= 1:
                risk = "LOW"

            elif count <= 3:
                risk = "MEDIUM"

            else:
                risk = "HIGH"

            risk_row.append(risk)

        risk_grid.append(risk_row)

    print()

    for row in risk_grid:
        print(row)

    if previous_density_grid is not None:

        print("\nDensity Change")

        for row in range(density.rows):

            for col in range(density.cols):

                change = (
                    density_grid[row][col]
                    -
                    previous_density_grid[row][col]
                )

                if change > 1:
                    trend = "RISING"

                elif change < 0:
                    trend = "DECREASING"

                else:
                    trend = "STABLE"

                print(
                    f"Cell ({row},{col}) -> {trend}"
                )

    cv2.putText(
        frame,
        f"People Count: {people_count}",
        (20, 40),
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