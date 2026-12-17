import cv2
import time
import statistics

from vision import VisionEngine
from renderer import render_frame


ITERATIONS = 50

vision = VisionEngine()

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

try:
    if not camera.isOpened():
        raise RuntimeError("Could not access camera")

    success, frame = camera.read()

    if not success:
        raise RuntimeError("Could not capture frame")

finally:
    camera.release()

frame = cv2.resize(frame, (640, 480))


def benchmark(name, function):

    # Warm-up
    for _ in range(5):
        function()

    timings = []

    for _ in range(ITERATIONS):
        start = time.perf_counter()

        function()

        elapsed = time.perf_counter() - start
        timings.append(elapsed)

    mean = statistics.mean(timings)
    median = statistics.median(timings)

    print(
        f"{name:32} | "
        f"{1 / mean:7.2f} FPS | "
        f"{mean * 1000:7.2f} ms avg | "
        f"{median * 1000:7.2f} ms median"
    )


def segmentation_and_rendering():

    mask = vision.segment_person(frame)

    return render_frame(
        frame,
        width=180,
        mask=mask
    )


def full_pipeline():

    tracked = vision.track_face(frame)

    mask = vision.segment_person(tracked)

    return render_frame(
        tracked,
        width=180,
        mask=mask
    )


print("BINARY VISION — AI BENCHMARK")
print("-" * 90)

benchmark(
    "Human segmentation",
    lambda: vision.segment_person(frame)
)

benchmark(
    "Face detection and zoom",
    lambda: vision.track_face(frame)
)

benchmark(
    "Segmentation + rendering",
    segmentation_and_rendering
)

benchmark(
    "Full AI + rendering pipeline",
    full_pipeline
)