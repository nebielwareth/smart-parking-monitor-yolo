"""Train a YOLO model on the campus parking dataset (Roboflow export).

Usage:
    python experiments/train_yolo.py --model yolov8m.pt --data datasets/parking/data.yaml
"""
import argparse
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="yolov8m.pt", help="yolov5nu/su/mu, yolov8n/s/m, yolo11n/s/m ...")
parser.add_argument("--data", default="datasets/parking/data.yaml")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--lr0", type=float, default=0.01)
args = parser.parse_args()

model = YOLO(args.model)
model.train(data=args.data, epochs=args.epochs, batch=args.batch, lr0=args.lr0)
metrics = model.val()
print(metrics.box.map50, metrics.box.mp, metrics.box.mr)
