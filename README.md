# Binary Vision

**Live computer vision, rendered one character at a time.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![Tests](https://img.shields.io/badge/unit%20tests-7%2F7%20passed-brightgreen)

Binary Vision transforms live webcam footage into character-based artwork using image processing and pretrained human segmentation. It offers both a terminal interface and a browser interface served locally by Flask.

![Binary Vision Demo](assets/demo.png)
<!-- Add your own demo here after saving assets/demo.gif:
![Binary Vision demo](assets/demo.gif)
-->
<p align="center">
  <img src="assets/demo.png" width="850" alt="Binary Vision Demo">
</p>

## Features

- Six rendering modes: Binary, ASCII, Matrix, Edge Detection, Thermal-style and RGB Binary.
- Adaptive local contrast enhancement (CLAHE), adjustable resolution and binary threshold.
- AI-powered human segmentation using PPHumanSeg; automatic face detection and zoom using Haar cascades.
- Live terminal keyboard controls and an interactive browser dashboard with camera selection, custom colours, brightness, mirroring, fullscreen and an FPS counter.
- PNG, video and animated GIF exports through the browser interface.
- Local processing: webcam frames are sent to the local Flask server, not a remote inference service.

Thermal-style rendering uses a false-colour intensity map, not a thermal sensor. Face zoom is detection-based and may jitter.

## Architecture

```mermaid
flowchart TD
    A[Webcam] --> B[Terminal capture or browser capture]
    B --> C[OpenCV frame processing]
    C --> D[Optional face detection and zoom]
    D --> E[Optional PPHumanSeg foreground mask]
    E --> F[Character rendering engine]
    F --> G[ANSI terminal output]
    F --> H[Flask response and browser canvas]
    H --> I[PNG / video / GIF exports]
```

## Performance

Measured on an Apple M4 MacBook Air using a 640 × 480 input frame, five warm-up iterations and 50 timed iterations per configuration.

| Rendering mode | 100 columns | 180 columns | 300 columns |
| --- | ---: | ---: | ---: |
| Binary | 208.69 | 177.91 | 87.49 |
| ASCII | 325.86 | 266.11 | 166.75 |
| Matrix | 253.22 | 147.03 | 69.57 |
| Edge Detection | 307.58 | 212.86 | 108.95 |
| Thermal-style | 214.91 | 108.83 | 46.98 |
| RGB Binary | 217.30 | 108.06 | 46.25 |

Values are isolated rendering throughput in frames per second (FPS).

| AI processing stage | Throughput (FPS) | Mean latency (ms) | Median latency (ms) |
| --- | ---: | ---: | ---: |
| Human segmentation | 123.37 | 8.11 | 8.11 |
| Face detection and zoom | 331.90 | 3.01 | 2.92 |
| Segmentation + rendering | 81.20 | 12.31 | 11.89 |
| Full AI + rendering pipeline | 65.94 | 15.17 | 14.98 |

AI benchmarks reuse a captured frame; rendering uses 180 columns when included. These figures exclude live camera capture, HTTP transfer and browser drawing. They are not end-to-end webcam FPS or segmentation accuracy measurements. Results vary with hardware and image content.

## Getting started

The project has been developed on macOS. The terminal interface uses POSIX terminal APIs and Apple's AVFoundation backend; Windows compatibility has not been tested.

```bash
git clone https://github.com/pranshulrajyan/binary-vision.git
cd binary-vision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The application requires OpenCV 4.x for the face detector used here. Download the pretrained model if it is not already present:

```bash
mkdir -p models
curl -fL 'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx' -o models/human_segmentation.onnx
```

### Browser interface

```bash
python src/app.py
```

Open <http://127.0.0.1:5000>, start the camera and grant camera permission. Use the camera selector if macOS selects an iPhone or another external camera. Stop the server with Ctrl+C when finished.

### Terminal interface

```bash
python src/main.py
```

The current macOS camera index is `1`; change it in `src/main.py` if necessary.

| Key | Action |
| --- | --- |
| `1`–`6` | Switch rendering mode |
| `+` / `-` | Adjust resolution |
| `[` / `]` | Adjust binary threshold |
| `B` | Toggle background removal |
| `F` | Toggle automatic face zoom |
| `Q` | Quit |

## Project structure

```text
binary-vision/
├── src/
│   ├── main.py                  # Terminal interface
│   ├── renderer.py              # Character rendering engine
│   ├── vision.py                # Segmentation and face detection
│   ├── app.py                   # Local Flask server
│   └── web/
│       └── index.html           # Browser interface
├── models/
│   └── human_segmentation.onnx   # Pretrained model
├── tests/
│   └── test_renderer.py
├── benchmarks/
│   ├── benchmark.py
│   └── benchmark_vision.py
├── requirements.txt
└── README.md
```

## Tests and reproducible benchmarks

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python benchmarks/benchmark.py
PYTHONPATH=src python benchmarks/benchmark_vision.py
```

All seven renderer unit tests passed in the recorded run (0.189 seconds). The tests cover mode output, binary characters, output dimensions, foreground/background masks and extreme pixel intensities. They do not validate model accuracy, browser rendering or media encoding.

## Credits

- [OpenCV Zoo — PPHumanSeg](https://huggingface.co/opencv/opencv_zoo/blob/main/models/human_segmentation_pphumanseg/README.md): pretrained segmentation model, ported from PaddleHub and distributed under Apache 2.0. See the [upstream license](https://github.com/opencv/opencv_zoo/blob/main/models/human_segmentation_pphumanseg/LICENSE).
- [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [Flask](https://flask.palletsprojects.com/) and [Pillow](https://python-pillow.org/).

Developed by [Pranshul Rajyan](https://github.com/pranshulrajyan).
