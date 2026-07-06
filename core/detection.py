from dataclasses import dataclass

@dataclass
class Detection:

    x1: int
    y1: int
    x2: int
    y2: int

    center_x: int
    center_y: int

    confidence: float

    track_id: int | None = None