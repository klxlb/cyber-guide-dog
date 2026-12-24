"""YOLO-World 开放词汇试跑：能不能用文字描述认出 COCO 以外的东西。

结果同时写进 _debug/world.txt，方便在长命令里可靠查看。
"""
import time

import cv2
from ultralytics import YOLO

CLASSES = [
    "glasses", "door", "trash can", "stair", "whiteboard", "cup", "bottle",
    "chair", "person", "laptop", "keyboard", "monitor", "backpack", "cabinet",
    "paper", "cable",
]

FRAMES = [
    "_debug/vid2/s0.jpg",
    "_debug/vid2/s1.jpg",
    "_debug/vid2/s2.jpg",
    "_debug/vid2/s3.jpg",
    "_debug/vid2/s4.jpg",
    "_debug/vid2/s5.jpg",
    "_debug/vid2/s6.jpg",
]


def main():
    lines = []
    model = YOLO("models/yolov8s-worldv2.pt")
    model.set_classes(CLASSES)
    for path in FRAMES:
        img = cv2.imread(path)
        if img is None:
            continue
        model.predict(img, imgsz=640, conf=0.15, verbose=False)  # 预热
        started = time.time()
        result = model.predict(img, imgsz=640, conf=0.15, verbose=False)[0]
        ms = (time.time() - started) * 1000
        found = [
            (model.names[int(b.cls[0])], round(float(b.conf[0]), 2))
            for b in result.boxes
        ][:7]
        lines.append(f"{path} {ms:.0f}ms {found}")
    with open("_debug/world.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
