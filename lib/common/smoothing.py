"""
lib/common/smoothing.py

Smoothing for the on-screen readouts:

    Ema            exponential moving average for smoothed readouts

All fixed values come from constants.py.
"""

import constants as C


class Ema:
    """
    Exponential moving average, used to smooth the displayed fps and inference
    time so the numbers are readable. alpha is the weight of the newest sample.
    """

    def __init__(self, alpha: float = C.EMA_ALPHA):
        self.alpha = alpha
        self.value = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value
