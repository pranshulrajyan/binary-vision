import cv2
import numpy as np
from pathlib import Path


class VisionEngine:

    def __init__(self):

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "human_segmentation.onnx"
        )

        self.model = cv2.dnn.readNetFromONNX(
            str(model_path)
        )

        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

    def segment_person(self, frame):

        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1 / 127.5,
            size=(192, 192),
            mean=(127.5, 127.5, 127.5),
            swapRB=True
        )

        self.model.setInput(blob)
        prediction = self.model.forward()[0]

        scores = cv2.resize(
            prediction.transpose(1, 2, 0),
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        mask = np.argmax(scores, axis=2).astype(
            np.uint8
        )

        return mask * 255

    def track_face(self, frame):

        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) == 0:
            return frame

        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        height, width = frame.shape[:2]

        center_x = x + w // 2
        center_y = y + h // 2

        crop_width = min(width, w * 3)

        crop_height = int(
            crop_width * height / width
        )

        left = max(
            0, min(
                center_x - crop_width // 2,
                width - crop_width
            )
        )

        top = max(
            0, min(
                center_y - crop_height // 2,
                height - crop_height
            )
        )

        cropped = frame[
            top:top + crop_height,
            left:left + crop_width
        ]

        return cv2.resize(
            cropped, (width, height)
        )