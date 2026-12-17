import cv2
import numpy as np

from pathlib import Path
from threading import Lock
from flask import Flask, request, Response

from renderer import render_frame
from vision import VisionEngine


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

vision = VisionEngine()
render_lock = Lock()

WEB_DIR = Path(__file__).resolve().parent / "web"


@app.get("/")
def index():
    return (WEB_DIR / "index.html").read_text()


@app.post("/render")
def render():

    mode = request.args.get("mode", 1, type=int)
    width = request.args.get("width", 180, type=int)
    threshold = request.args.get("threshold", 128, type=int)

    background = request.args.get("background") == "true"
    face = request.args.get("face") == "true"

    mode = max(1, min(6, mode))
    width = max(40, min(300, width))
    threshold = max(0, min(255, threshold))

    data = np.frombuffer(request.get_data(), dtype=np.uint8)

    if data.size == 0:
        return "Empty image", 400

    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if frame is None:
        return "Invalid image", 400

    frame = cv2.flip(frame, 1)

    with render_lock:

        if face:
            frame = vision.track_face(frame)

        mask = None

        if background:
            mask = vision.segment_person(frame)

        art = render_frame(
            frame,
            width=width,
            mode=mode,
            threshold=threshold,
            mask=mask
        )

    return Response(art, mimetype="text/plain")


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )