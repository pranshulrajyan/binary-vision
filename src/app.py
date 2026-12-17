import cv2
import numpy as np
from io import BytesIO
from pathlib import Path
from threading import Lock
from flask import Flask, request, Response, send_file
from PIL import Image, UnidentifiedImageError
from renderer import render_frame
from vision import VisionEngine

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024
vision = VisionEngine()
render_lock = Lock()
WEB_DIR = Path(__file__).resolve().parent / 'web'

@app.get('/')
def index():
    return send_file(WEB_DIR / 'index.html')

@app.post('/render')
def render():
    mode = max(1, min(6, request.args.get('mode', 1, type=int)))
    width = max(40, min(300, request.args.get('width', 180, type=int)))
    threshold = max(0, min(255, request.args.get('threshold', 128, type=int)))
    background = request.args.get('background') == 'true'
    face = request.args.get('face') == 'true'
    mirror = request.args.get('mirror', 'true') == 'true'
    data = request.get_data()
    if not data or len(data) > 2 * 1024 * 1024:
        return 'Empty or oversized image', 400
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return 'Invalid image', 400
    if mirror:
        frame = cv2.flip(frame, 1)
    with render_lock:
        if face:
            frame = vision.track_face(frame)
        mask = vision.segment_person(frame) if background else None
        art = render_frame(frame, width=width, mode=mode, threshold=threshold, mask=mask)
    return Response(art, mimetype='text/plain')

@app.post('/gif')
def export_gif():
    uploads = request.files.getlist('frames')
    if not 2 <= len(uploads) <= 24:
        return 'GIF needs 2–24 frames', 400
    frames = []
    try:
        for upload in uploads:
            with Image.open(upload.stream) as image:
                if image.width > 640 or image.height > 640:
                    return 'Frame too large', 400
                frames.append(image.convert('RGB').quantize(colors=128))
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return 'Invalid GIF frame', 400
    if any(frame.size != frames[0].size for frame in frames):
        return 'Frame sizes must match', 400
    buffer = BytesIO()
    frames[0].save(buffer, format='GIF', save_all=True, append_images=frames[1:], duration=125, loop=0, disposal=2)
    buffer.seek(0)
    return send_file(buffer, mimetype='image/gif', as_attachment=True, download_name='binary-vision.gif')

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
