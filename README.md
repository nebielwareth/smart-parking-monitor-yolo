# Space Monitor: Smart Parking Occupancy Detection with YOLO

Turns existing CCTV footage into a parking sensor. A YOLO model finds every vehicle, each parking slot is checked against the detections, and the dashboard shows how many slots are taken and free. No ground sensors needed.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLOv8-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)

<p align="center"><img src="docs/demo-detection.png" width="640" alt="Detected occupied (red) and free (green) parking slots"></p>

## Results

Final project at Universitas Syiah Kuala, presented at **IEEE ICAIDES 2025** (*Intelligent Management Parking Using YOLO: Optimizing Space at Universitas Syiah Kuala*). YOLOv5, YOLOv8 and YOLO11 (n, s, m) were trained and compared on a campus parking dataset labelled in Roboflow.

| Best model | Precision | Recall | mAP50 |
|---|---|---|---|
| YOLOv8m | 0.991 | 0.979 | 0.991 |

The first version was built in a team during the Orbit Future Academy *AI 4 Jobs* program (MSIB Kampus Merdeka) and its AI and IoT parking monitor won **2nd place at Habibie Tech Festival 2024**.

## How it works

1. **Draw parking zones** once on a reference frame (`regionpt.py`, a Tkinter point selector) and save them as polygons in `bounding_boxes.json`.
2. **Detect vehicles** in an uploaded image, video or stream with YOLO tracking.
3. **Match detections to zones.** A slot is marked occupied when a vehicle centroid falls inside its polygon (`parking_management.py`).
4. **Visualise** occupied slots in red, free slots in green, with live occupancy and availability counters in the Flask web app (`app.py`).

<p align="center"><img src="docs/web-dashboard.jpg" width="720" alt="Space Monitor web dashboard"></p>

## Project structure

```
app.py                  Flask app: upload, image/video processing, MJPEG streaming
parking_management.py   Zone selection UI and occupancy logic (adapted from Ultralytics solutions)
regionpt.py             Launch the parking-zone point selector
templates/              Jinja templates for the dashboard
experiments/            Training script and webcam detection / distance estimation tests
```

## Run locally

```bash
pip install -r requirements.txt
# put your trained weights at weights/best.pt (or set MODEL_PATH)
python regionpt.py      # optional: draw your own parking zones
python app.py
```

Notes: model weights, datasets and the commercial HTML theme used by the original web UI are not included in this repository. The dashboard templates expect the theme files under `static/assets/`; swap in any Bootstrap theme to run the UI.

## Credits

- Built with **Fitrah Maulana** and the Space Monitor team, Orbit Future Academy AI 4 Jobs.
- `parking_management.py` is adapted from [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

**Muhammad Nebiel Wareth**, team lead and AI engineer · [LinkedIn](https://www.linkedin.com/in/muhammadnebielwareth)
