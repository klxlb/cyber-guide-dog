"""井盖 / 垃圾 / 车辆小模型：真实视频抽帧后自动标注、训练、导出。

复用 train_blindpath.py 抽好的 raw 图片，不重复解码视频：
  python tools/train_road_hazards.py label
  python tools/train_road_hazards.py train --epochs 60
  python tools/train_road_hazards.py export

井盖和垃圾由 YOLO-World 用开放词汇提示词自动找，车辆由现有 yolo26n 标注。
自动标注只是候选：label 会把有井盖/垃圾的画面画框放到 preview，必须抽查。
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
DATA = BASE / "road_hazards"
RUNS = BASE / "runs"
WORLD = ROOT / "models" / "yolov8s-worldv2.pt"
COCO = ROOT / "models" / "yolo26n.pt"

NAMES = ["manhole_cover", "garbage", "car", "bicycle", "motorcycle", "bus", "truck"]
PROMPTS = [
    "manhole", "manhole cover", "round manhole cover",
    "circular metal cover on road", "sewer cover", "drain cover",
    "garbage on road", "litter", "garbage bag", "trash can",
]
PROMPT_CLASS = {p: (0 if i < 6 else 1) for i, p in enumerate(PROMPTS)}
# COCO 车辆编号 → 本模型编号
VEHICLE_MAP = {2: 2, 1: 3, 3: 4, 5: 5, 7: 6}


def imread(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tobytes())


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, threshold=0.5):
    """同一个井盖经常被几个提示词同时命中，只留最高分。"""
    out = []
    for item in sorted(boxes, key=lambda x: x[4], reverse=True):
        if all(item[0] != old[0] or iou(item[1:5], old[1:5]) < threshold for old in out):
            out.append(item)
    return out


def label(keep_empty: float = 0.20):
    from ultralytics import YOLO

    if not RAW.exists():
        raise SystemExit("没有抽帧图片，先运行 train_blindpath.py extract")
    if not WORLD.exists() or not COCO.exists():
        raise SystemExit("缺少老师模型，请检查 models 目录")

    # 从项目根目录运行时，ultralytics 会直接使用 weights/clip/ViT-B-32.pt，
    # 不要让它去网上重新下载 CLIP。
    os.chdir(ROOT)
    world = YOLO(str(WORLD))
    world.set_classes(PROMPTS)
    coco = YOLO(str(COCO))

    for d in (DATA / "images", DATA / "labels", DATA / "preview"):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    counts = {name: 0 for name in NAMES}
    hit = empty = 0
    files = sorted(RAW.glob("*.jpg"))
    for idx, file in enumerate(files, 1):
        img = imread(file)
        if img is None:
            continue
        h, w = img.shape[:2]
        yoff = int(h * 0.22)
        crop = img[yoff:]
        wr = world.predict(crop, imgsz=960, conf=0.05, device=0, verbose=False)[0]
        cr = coco.predict(img, imgsz=640, conf=0.35, classes=[0] + list(VEHICLE_MAP),
                          device=0, verbose=False)[0]
        people = [list(map(float, b.xyxy[0])) for b in cr.boxes if int(b.cls[0]) == 0]
        vehicles = [list(map(float, b.xyxy[0])) for b in cr.boxes if int(b.cls[0]) in VEHICLE_MAP]
        candidates = []
        for box in wr.boxes:
            prompt = str(wr.names.get(int(box.cls[0]), ""))
            cid = PROMPT_CLASS.get(prompt)
            if cid is None:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            y1, y2 = y1 + yoff, y2 + yoff
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh / float(w * h)
            if bw < 10 or bh < 6 or area < 0.001 or area > 0.35:
                continue
            if cid == 0:
                # 井盖是路面上的圆/椭圆；太靠上、细高或巨大的框多数是裤子和地砖。
                if conf < 0.12 or y2 < h * 0.38:
                    continue
                aspect = bw / max(bh, 1.0)
                if aspect < 0.65 or aspect > 5.0:
                    continue
                if any(iou((x1, y1, x2, y2), v) > 0.15 for v in vehicles):
                    continue  # 自行车轮不是井盖
                roi = img[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
                if roi.size:
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    green = cv2.inRange(hsv, (35, 45, 40), (95, 255, 255))
                    if cv2.countNonZero(green) / float(roi.shape[0] * roi.shape[1]) > 0.08:
                        continue  # 地铁地面上的绿色箭头
            else:
                # 垃圾要落在路面，不能把人手里提的袋子当成路面垃圾。
                if conf < 0.22 or y2 < h * 0.45:
                    continue
                if any(iou((x1, y1, x2, y2), p) > 0.20 for p in people):
                    continue
            candidates.append((cid, x1, y1, x2, y2, conf, prompt))

        for box in cr.boxes:
            old = int(box.cls[0])
            if old not in VEHICLE_MAP:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            candidates.append((VEHICLE_MAP[old], x1, y1, x2, y2, float(box.conf[0]), "coco"))

        candidates = nms(candidates)
        lines = []
        for cid, x1, y1, x2, y2, conf, prompt in candidates:
            counts[NAMES[cid]] += 1
            lines.append("%d %.6f %.6f %.6f %.6f" % (
                cid, ((x1 + x2) / 2) / w, ((y1 + y2) / 2) / h,
                (x2 - x1) / w, (y2 - y1) / h,
            ))
            if cid in (0, 1):
                color = (0, 0, 255) if cid == 0 else (0, 165, 255)
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(img, "%s %.2f" % (prompt, conf), (int(x1), max(20, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if not lines and random.random() > keep_empty:
            continue
        (DATA / "labels" / (file.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        shutil.copy(file, DATA / "images" / file.name)
        if any(c[0] in (0, 1) for c in candidates):
            imwrite(DATA / "preview" / file.name, img)
        hit += 1 if lines else 0
        empty += 0 if lines else 1
        if idx % 50 == 0:
            print("标注进度 %d/%d" % (idx, len(files)), flush=True)

    print("自动标注:", counts)
    print("保留图片: 有目标 %d 张, 负样本 %d 张" % (hit, empty))
    print("井盖/垃圾预览:", DATA / "preview")
    write_yaml()


def write_yaml():
    images = DATA / "images"
    labels = DATA / "labels"
    files = sorted(images.glob("*.jpg"))
    if not files:
        raise SystemExit("没有可训练图片")

    def positive(path):
        p = labels / (path.stem + ".txt")
        return p.exists() and p.stat().st_size > 0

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
            lab = labels / (f.stem + ".txt")
            target = DATA / "labels" / name / (f.stem + ".txt")
            if lab.exists():
                shutil.move(str(lab), str(target))
            else:
                target.write_text("", encoding="utf-8")
    for p in labels.glob("*.txt"):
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

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(COCO))
    model.train(data=str(DATA / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch,
                device=device, project=str(RUNS), name="road_hazards", exist_ok=True,
                patience=15, mosaic=0.2, degrees=2.0, hsv_v=0.35, hsv_s=0.35,
                workers=4)
    best = RUNS / "road_hazards" / "weights" / "best.pt"
    print("训练完成:", best)
    return best


def export(best: Path, imgsz=416):
    from ultralytics import YOLO

    path = YOLO(str(best)).export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    dst = ROOT / "models" / "road_hazards.onnx"
    shutil.copy(path, dst)
    shutil.copy(best, ROOT / "models" / "road_hazards.pt")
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
        best = Path(args.weights) if args.weights else RUNS / "road_hazards" / "weights" / "best.pt"
        export(best)


if __name__ == "__main__":
    main()
