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

GRID_ROWS = 3
GRID_COLS = 3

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

    density_grid = [
        [0 for _ in range(GRID_COLS)]
        for _ in range(GRID_ROWS)
    ]

    cell_width = width // GRID_COLS
    cell_height = height // GRID_ROWS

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

                # print(
                #     f"Center: ({center_x}, {center_y})"
                # )

                cell_x = int(
                    center_x / width * GRID_COLS
                )

                cell_y = int(
                    center_y / height * GRID_ROWS
                )

                cell_x = min(cell_x, GRID_COLS - 1)
                cell_y = min(cell_y, GRID_ROWS - 1)

                density_grid[cell_y][cell_x] += 1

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

    for i in range(1, GRID_COLS):

        cv2.line(
            frame,
            (i * cell_width, 0),
            (i * cell_width, height),
            (255, 255, 0),
            2
        )

    for i in range(1, GRID_ROWS):

        cv2.line(
            frame,
            (0, i * cell_height),
            (width, i * cell_height),
            (255, 255, 0),
            2
        )

    for row in range(GRID_ROWS):

        for col in range(GRID_COLS):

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

        for row in range(GRID_ROWS):

            for col in range(GRID_COLS):

                change = (
                    density_grid[row][col]
                    -
                    previous_density_grid[row][col]
                )

                print(
                    f"Cell ({row},{col}) : {change:+}"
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