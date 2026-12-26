"""Compare consecutive frames against the intended stride-three sample."""

from collections import deque
import cv2


class History:
    def __init__(self):
        self.frames = deque(maxlen=3)

    def measure(self, gray):
        result = {}
        for lag in (1, 3):
            prev = self.frames[-lag] if len(self.frames) >= lag else None
            if prev is not None and gray is not None and prev.shape == gray.shape:
                result[f"mad_{lag}"] = cv2.absdiff(prev, gray).mean()
        self.frames.append(gray)
        return result
