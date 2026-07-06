from enum import Enum
from config import (
    LOW_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD
)

class RiskLevel(Enum):

    LOW = 1

    MEDIUM = 2

    HIGH = 3

class RiskAnalyzer:

    def calculate(
        self,
        density_grid
    ):
        risk_grid = []

        for row_index, row in enumerate(density_grid):

            risk_row = []

            for col_index, count in enumerate(row):

                if count <= LOW_RISK_THRESHOLD:
                    risk = RiskLevel.LOW

                elif count <= MEDIUM_RISK_THRESHOLD:
                    risk = RiskLevel.MEDIUM

                else:
                    risk = RiskLevel.HIGH

                risk_row.append(risk)

            risk_grid.append(risk_row)


        return risk_grid