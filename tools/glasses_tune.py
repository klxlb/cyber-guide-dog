"""调“眼镜”识别：对比不同 imgsz / 阈值下的置信度与耗时。"""
import time

import cv2
import numpy as np
from ultralytics import YOLO

CLASSES = [
    "glasses", "door", "trash can", "stair", "whiteboard", "cabinet", "cup",
    "bottle", "chair", "person", "laptop", "keyboard", "monitor", "backpack",
    "tissue box", "cable", "umbrella", "table", "sofa", "toilet", "sink",
    "vase", "potted plant", "bench", "refrigerator", "fire hydrant", "pillow",
    "television", "remote", "wall",
]

PATHS = ["_debug/glasses.jpg", "_debug/vid2/s2.jpg", "_debug/vid2/s5.jpg"]


def imread(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def main():
    lines = []
    model = YOLO("models/yolov8s-worldv2.pt")
    model.set_classes(CLASSES)
    for path in PATHS:
        img = imread(path)
        if img is None:
            lines.append(f"{path} 读取失败")
            continue
        for size in (640, 960):
            for conf in (0.15, 0.22, 0.3):
                model.predict(img, imgsz=size, conf=conf, verbose=False)
                t0 = time.time()
                r = model.predict(img, imgsz=size, conf=conf, verbose=False)[0]
                ms = (time.time() - t0) * 1000
                found = [
                    (model.names[int(b.cls[0])], round(float(b.conf[0]), 2))
                    for b in r.boxes
                ][:6]
                lines.append(f"{path} imgsz={size} conf={conf} {ms:.0f}ms {found}")
    with open("_debug/glasses_tune.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
