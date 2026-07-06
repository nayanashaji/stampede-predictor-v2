from ultralytics import YOLO
from core.detection import Detection
from config import (
    YOLO_MODEL,
    YOLO_CONFIDENCE,
    YOLO_IMAGE_SIZE
)


class PersonDetector:

    def __init__(self):

        self.model = YOLO(
            YOLO_MODEL
        )
    def detect(self, frame):

        yolo_results = self.model(
            frame,
            conf=YOLO_CONFIDENCE,
            imgsz=YOLO_IMAGE_SIZE,
            verbose=False
        )

        detections = []

        for result in yolo_results:

            for box in result.boxes:

                if int(box.cls[0]) != 0:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                confidence = float(box.conf[0])

                detection = Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,

                    center_x=center_x,
                    center_y=center_y,

                    confidence=confidence
                )

                detections.append(
                    detection
                )

        return detections