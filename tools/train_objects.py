"""日常物品（COCO 80 类）小模型：用现有检测器当老师，自动标注视频后训练。

复用 train_blindpath.py 抽好的 raw，不重复解码视频：
  python tools/train_objects.py label
  python tools/train_objects.py train --epochs 60
  python tools/train_objects.py export

和盲道那套的区别：这里的老师是现成的 yolo26n，它已经能认 80 类日常物品。
所以训练不是为了"教会新的东西"，而是让模型更熟悉你所在城市的画面
（光照、角度、常见物体分布），相当于针对性微调。

导出会覆盖手机里的主检测器，覆盖前自动把原版备份到 models/backup/。
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("GV_BASE", str(ROOT / "datasets")))
RAW = BASE / "blindpath" / "raw"
DATA = BASE / "objects"
RUNS = BASE / "runs"
TEACHER = ROOT / "models" / "yolo26n.pt"

# 必须和手机端 LocalDetector.kt 里的 COCO 数组完全一致，否则播报会张冠李戴
NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def imread(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def label(conf: float = 0.25, imgsz: int = 640, keep_empty: float = 0.15):
    from ultralytics import YOLO

    if not RAW.exists():
        raise SystemExit("没有抽帧图片，先跑 train_blindpath.py extract")
    if not TEACHER.exists():
        raise SystemExit("缺少老师模型 models/yolo26n.pt")

    os.chdir(ROOT)
    teacher = YOLO(str(TEACHER))

    for d in (DATA / "images", DATA / "labels", DATA / "preview"):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    files = sorted(RAW.glob("*.jpg"))
    if not files:
        raise SystemExit("raw 目录里没有图片")

    counts = {i: 0 for i in range(len(NAMES))}
    hit = empty = 0
    for idx, file in enumerate(files, 1):
        img = imread(file)
        if img is None:
            continue
        h, w = img.shape[:2]
        r = teacher.predict(img, imgsz=imgsz, conf=conf, device=0, verbose=False)[0]
        lines = []
        drawn = []
        for box in r.boxes:
            cid = int(box.cls[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6 or bw * bh / (w * h) < 0.0008:
                continue
            counts[cid] += 1
            lines.append("%d %.6f %.6f %.6f %.6f" % (
                cid, ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h, bw / w, bh / h,
            ))
            drawn.append((cid, x1, y1, x2, y2))
        if not lines and random.random() > keep_empty:
            continue
        (DATA / "labels" / (file.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        shutil.copy(file, DATA / "images" / file.name)
        if drawn:
            # 抽查用：把认出来的东西框出来，训练前应该看一眼准不准
            vis = img.copy()
            for cid, x1, y1, x2, y2 in drawn:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
                cv2.putText(vis, NAMES[cid], (int(x1), max(14, int(y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                (DATA / "preview" / file.name).write_bytes(buf.tobytes())
        hit += 1 if lines else 0
        empty += 0 if lines else 1
        if idx % 50 == 0:
            print("标注进度 %d/%d" % (idx, len(files)), flush=True)

    print("标注完成: 有目标 %d 张, 负样本 %d 张" % (hit, empty))
    print("标注预览:", DATA / "preview")
    top = sorted(((n, counts[i]) for i, n in enumerate(NAMES)), key=lambda x: -x[1])[:8]
    print("出现最多的类别:", ", ".join("%s %d" % t for t in top if t[1]))
    write_yaml()


def write_yaml():
    files = sorted((DATA / "images").glob("*.jpg"))
    if not files:
        raise SystemExit("没有可训练图片，先跑 label")

    def positive(p):
        lab = DATA / "labels" / (p.stem + ".txt")
        return lab.exists() and lab.stat().st_size > 0

    pos = [p for p in files if positive(p)]
    neg = [p for p in files if not positive(p)]
    random.seed(42)
    random.shuffle(pos)
    random.shuffle(neg)

    def split(items):
        n = max(1, int(len(items) * 0.8)) if items else 0
        return items[:n], items[n:] or items[:1]

    pt, pv = split(pos)
    nt, nv = split(neg)
    for name, group in (("train", pt + nt), ("val", pv + nv)):
        for kind in ("images", "labels"):
            d = DATA / kind / name
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        for f in group:
            shutil.move(str(f), str(DATA / "images" / name / f.name))
            lab = DATA / "labels" / (f.stem + ".txt")
            target = DATA / "labels" / name / (f.stem + ".txt")
            if lab.exists():
                shutil.move(str(lab), str(target))
            else:
                target.write_text("", encoding="utf-8")
    for p in DATA.glob("labels/*.txt"):
        p.unlink()
    for p in DATA.rglob("*.cache"):
        p.unlink()

    names = "\n".join("  %d: %s" % (i, n) for i, n in enumerate(NAMES))
    (DATA / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n%s\n"
        % (str(DATA).replace("\\", "/"), names), encoding="utf-8"
    )
    print("数据集:", DATA / "data.yaml")


def train(epochs=60, imgsz=512, batch=8):
    from ultralytics import YOLO
    import torch

    yml = DATA / "data.yaml"
    if not yml.exists():
        raise SystemExit("还没有数据集，先跑 label")
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(TEACHER))
    model.train(data=str(yml), epochs=epochs, imgsz=imgsz, batch=batch,
                device=device, project=str(RUNS), name="objects", exist_ok=True,
                patience=15, mosaic=0.3, degrees=3.0, hsv_v=0.4, hsv_s=0.4,
                workers=4)
    best = RUNS / "objects" / "weights" / "best.pt"
    print("训练完成:", best)
    return best


def export(best: Path, imgsz=416):
    from ultralytics import YOLO

    path = YOLO(str(best)).export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    dst = ROOT / "models" / "yolo26n.onnx"
    # 覆盖手机主检测器之前先留一份原版，效果不如原来时能退回去
    if dst.exists():
        backup = ROOT / "models" / "backup" / "yolo26n_原版.onnx"
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy(dst, backup)
            print("已备份原版主检测器 →", backup)
    shutil.copy(path, dst)
    asset = ROOT / "android" / "app" / "src" / "main" / "assets" / "models" / dst.name
    shutil.copy(path, asset)
    print("导出:", dst, "%.1f MB，已同步到 APK assets" % (dst.stat().st_size / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["label", "train", "export", "all"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--weights", default="")
    args = ap.parse_args()
    if any(ord(c) > 127 for c in str(BASE)):
        raise SystemExit("数据目录必须是纯英文路径，或设置 GV_BASE")
    if args.stage in ("label", "all"):
        label()
    if args.stage in ("train", "all"):
        best = train(args.epochs)
        export(best)
    elif args.stage == "export":
        best = Path(args.weights) if args.weights else RUNS / "objects" / "weights" / "best.pt"
        export(best)


if __name__ == "__main__":
    main()
