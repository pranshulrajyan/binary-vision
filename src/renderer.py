import cv2
import numpy as np


def frame_to_binary(frame, width=100, threshold=128):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    height, original_width = gray.shape

    aspect_ratio = height / original_width

    new_height = max(1, int(width * aspect_ratio * 0.5))

    resized = cv2.resize(gray, (width, new_height))

    binary = np.where(resized >= threshold, "1", "0")

    return "\n".join("".join(row) for row in binary)