import cv2
import sys
import shutil
import termios
import tty
import select
import os

from renderer import render_frame
from vision import VisionEngine


MODES = {
    1: "Binary",
    2: "ASCII",
    3: "Matrix",
    4: "Edge Detection",
    5: "Thermal",
    6: "RGB Binary"
}


def main():

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not access webcam")

    mode = 1
    resolution = 180
    threshold = 128

    running = True
    background_removal = False
    face_tracking = False

    try:
        vision = VisionEngine()

        tty.setcbreak(fd)

        # Alternate screen and hide cursor
        sys.stdout.write("\033[?1049h\033[?25l")
        sys.stdout.flush()

        while running:

            # Read keyboard input without blocking
            if select.select([sys.stdin], [], [], 0)[0]:

                keys = os.read(fd, 32).decode(
                    errors="ignore"
                )

                for key in keys:

                    # Switch rendering modes
                    if key in "123456":
                        mode = int(key)

                    # Adjust resolution
                    elif key in "+=":
                        resolution = min(300, resolution + 10)

                    elif key == "-":
                        resolution = max(40, resolution - 10)

                    # Adjust threshold
                    elif key == "]":
                        threshold = min(255, threshold + 5)

                    elif key == "[":
                        threshold = max(0, threshold - 5)

                    # Toggle background removal
                    elif key.lower() == "b":
                        background_removal = not background_removal

                    # Toggle face tracking
                    elif key.lower() == "f":
                        face_tracking = not face_tracking

                    # Quit
                    elif key.lower() == "q":
                        running = False

            if not running:
                break

            # Capture webcam frame
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            # Automatic face tracking and zoom
            if face_tracking:
                frame = vision.track_face(frame)

            # AI background segmentation
            mask = None

            if background_removal:
                mask = vision.segment_person(frame)

            # Calculate terminal dimensions
            columns, rows = shutil.get_terminal_size()

            height, width = frame.shape[:2]

            render_width = max(1, min(
                resolution,
                columns - 1,
                int((rows - 2) * 2 * width / height)
            ))

            # Generate rendered output
            art = render_frame(
                frame,
                width=render_width,
                mode=mode,
                threshold=threshold,
                mask=mask
            )

            # Feature status
            bg_status = "ON" if background_removal else "OFF"
            face_status = "ON" if face_tracking else "OFF"

            # Application header
            header = (
                f"BINARY VISION | {MODES[mode]} | "
                f"Width: {render_width} | "
                f"Threshold: {threshold} | "
                f"BG: {bg_status} | "
                f"Face: {face_status} | Q: Quit"
            )

            # Display output
            sys.stdout.write(
                "\033[H\033[0m"
                + header[:columns - 1]
                + "\033[K\n"
                + art
                + "\033[J"
            )

            sys.stdout.flush()

    except KeyboardInterrupt:
        pass

    finally:

        camera.release()

        termios.tcsetattr(
            fd,
            termios.TCSADRAIN,
            old_settings
        )

        sys.stdout.write(
            "\033[0m\033[?25h\033[?1049l"
        )

        sys.stdout.flush()


if __name__ == "__main__":
    main()