import cv2
import sys
import shutil
from renderer import frame_to_binary


def main():
    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

    if not camera.isOpened():
        raise RuntimeError("Could not access webcam")

    print("\033[2J\033[?25l", end="")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            columns, rows = shutil.get_terminal_size()
            height, width = frame.shape[:2]

            render_width = min(
                100,
                columns - 1,
                int((rows - 1) * 2 * width / height)
            )

            binary_art = frame_to_binary(
                frame,
                width=max(1, render_width)
            )

            sys.stdout.write(
                "\033[H\033[32m"
                + binary_art
                + "\033[J\033[0m"
            )

            sys.stdout.flush()

    except KeyboardInterrupt:
        pass

    finally:
        camera.release()
        print("\033[0m\033[?25h")


if __name__ == "__main__":
    main()