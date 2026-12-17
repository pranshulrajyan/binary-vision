import time
import numpy as np

from renderer import render_frame


MODES = {
    1: "Binary",
    2: "ASCII",
    3: "Matrix",
    4: "Edge Detection",
    5: "Thermal",
    6: "RGB Binary"
}

frame = np.random.default_rng(42).integers(
    0, 256,
    size=(480, 640, 3),
    dtype=np.uint8
)

ITERATIONS = 50

print("BINARY VISION — PERFORMANCE BENCHMARK")
print("-" * 65)

for width in [100, 180, 300]:

    print(f"\nResolution: {width} columns")

    for mode, name in MODES.items():

        # Warm-up
        for _ in range(5):
            render_frame(frame, width=width, mode=mode)

        start = time.perf_counter()

        for _ in range(ITERATIONS):
            render_frame(frame, width=width, mode=mode)

        elapsed = time.perf_counter() - start

        fps = ITERATIONS / elapsed
        latency = elapsed / ITERATIONS * 1000

        print(
            f"{name:18} | "
            f"{fps:7.2f} FPS | "
            f"{latency:7.2f} ms/frame"
        )