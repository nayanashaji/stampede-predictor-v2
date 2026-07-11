import cv2
import time
from config import (
    GRID_LINE_COLOR, 
    CENTER_POINT_COLOR, 
    PERSON_BOX_COLOR, 
    DENSITY_TEXT_COLOR
)

class Overlay:

    def draw(
        self,
        frame,
        detections,
        density_grid,
        people_count,
        fps
    ):

        frame = self.draw_boxes(
            frame,
            detections
        )

        frame = self.draw_centers(
            frame,
            detections
        )

        frame = self.draw_grid(
            frame,
            density_grid
        )

        frame = self.draw_density(
            frame,
            density_grid
        )

        frame = self.draw_statistics(
            frame,
            people_count,
            fps
        )

        return frame


    def draw_boxes(
        self,
        frame,
        detections
    ):

        for detection in detections:

            cv2.rectangle(
                frame,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                PERSON_BOX_COLOR,
                2
            )

            
            cv2.putText(
                frame,
                f"Person {detection.confidence:.2f}",
                (detection.x1, detection.y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                PERSON_BOX_COLOR,
                2
            )

        return frame


    def draw_centers(
        self,
        frame,
        detections
    ):
        for detection in detections:
            cv2.circle(
                frame,
                (detection.center_x, detection.center_y),
                5,
                CENTER_POINT_COLOR,
                -1
            )
        return frame

    def get_grid_dimensions(
        self,
        frame,
        density_grid
    ):
        height, width = frame.shape[:2]

        rows = len(density_grid)
        cols = len(density_grid[0])

        cell_width = width // cols
        cell_height = height // rows

        return (
            height,
            width,
            rows,
            cols,
            cell_width,
            cell_height
        )

    def draw_grid(
        self,
        frame,
        density_grid
    ):
        height, width, rows, cols, cell_width, cell_height = self.get_grid_dimensions(
            frame,
            density_grid
        )

        for i in range(1, cols):

            cv2.line(
                frame,
                (i * cell_width, 0),
                (i * cell_width, height),
                GRID_LINE_COLOR,
                2
            )

        for i in range(1, rows):

            cv2.line(
                frame,
                (0, i * cell_height),
                (width, i * cell_height),
                GRID_LINE_COLOR ,
                2
            )

        return frame


    def draw_density(
        self,
        frame,
        density_grid
    ):
        height, width, rows, cols, cell_width, cell_height = self.get_grid_dimensions(
            frame,
            density_grid
        )

        
        for row in range(rows):

            for col in range(cols):

                text = str(density_grid[row][col])

                x = col * cell_width + cell_width // 2 - 10
                y = row * cell_height + cell_height // 2

                cv2.putText(
                    frame,
                    text,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    DENSITY_TEXT_COLOR,
                    2
                )

        return frame

    def draw_statistics(
        self,
        frame,
        people_count,
        fps
    ):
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

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        return frame