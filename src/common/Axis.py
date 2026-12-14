"""The top of a chart's axis, worked out once for every screen that draws the chart."""
import math
from typing import Sequence


def nice_ceil(value: float, steps: Sequence[float] = (1, 2, 5, 10)) -> float:
    """The next round figure at or over `value`: one of `steps` times a power of ten."""
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    normalized = value / magnitude
    return next(step for step in steps if normalized <= step) * magnitude
