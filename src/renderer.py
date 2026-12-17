import cv2
import numpy as np
import time

ASCII_CHARS = " .:-=+*#%@"

CLAHE = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


def colored_char(char, r, g, b):
    return f"\033[38;2;{r};{g};{b}m{char}"


def render_frame(
    frame,
    width=180,
    mode=1,
    threshold=128,
    mask=None
):

    height, original_width = frame.shape[:2]

    new_height = max(
        1, int(width * height / original_width * 0.5)
    )

    resized = cv2.resize(
        frame,
        (width, new_height),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = CLAHE.apply(gray)

    gray = cv2.resize(
        gray,
        (width, new_height),
        interpolation=cv2.INTER_AREA
    )

    if mode == 4:
        edges = cv2.Canny(gray, 60, 150)

    if mode == 5:
        thermal = cv2.applyColorMap(
            gray, cv2.COLORMAP_INFERNO
        )

    if mode == 3:
        tick = int(time.monotonic() * 8)
        rng = np.random.default_rng(tick)
        digits = rng.integers(0, 2, size=gray.shape)

    # Resize segmentation mask
    if mask is not None:
        mask = cv2.resize(
            mask,
            (width, new_height),
            interpolation=cv2.INTER_NEAREST
        )

    rows = []

    for y in range(new_height):
        characters = []

        for x in range(width):

            # Skip background pixels
            if mask is not None and mask[y, x] == 0:
                characters.append(" ")
                continue

            brightness = int(gray[y, x])
            char = "1" if brightness >= threshold else "0"

            # Mode 1: Binary
            if mode == 1:
                green = max(5, int(
                    255 * (brightness / 255) ** 1.3
                ))

                output = colored_char(char, 0, green, 0)

            # Mode 2: ASCII
            elif mode == 2:
                index = brightness * (len(ASCII_CHARS) - 1) // 255
                output = ASCII_CHARS[index]

            # Mode 3: Matrix
            elif mode == 3:
                char = str(digits[y, x])
                trail = (tick - y + x * 7) % 20
                green = int(brightness * (1 - trail / 25))

                output = colored_char(char, 0, green, 20)

            # Mode 4: Edge detection
            elif mode == 4:
                output = (
                    colored_char("1", 0, 255, 100)
                    if edges[y, x] > 0
                    else " "
                )

            # Mode 5: Thermal-style
            elif mode == 5:
                b, g, r = map(int, thermal[y, x])
                output = colored_char(char, r, g, b)

            # Mode 6: RGB Binary
            elif mode == 6:
                b, g, r = map(int, resized[y, x])
                output = colored_char(char, r, g, b)

            else:
                output = char

            characters.append(output)

        rows.append("".join(characters))

    return "\n".join(rows) + "\033[0m"