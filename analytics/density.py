class DensityAnalyzer:

    def __init__(self, rows=3, cols=3):

        self.rows = rows
        self.cols = cols

    def create_grid(self):

        return [
            [0 for _ in range(self.cols)]
            for _ in range(self.rows)
        ]

    def calculate(
        self,
        detections,
        width,
        height
    ):
        density_grid = self.create_grid()

        for detection in detections:

            cell_x = int(
                detection.center_x / width * self.cols
            )

            cell_y = int(
                detection.center_y / height * self.rows
            )

            cell_x = min(cell_x, self.cols - 1)
            cell_y = min(cell_y, self.rows - 1)

            density_grid[cell_y][cell_x] += 1

        return density_grid