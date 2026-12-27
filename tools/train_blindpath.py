"""盲道 nano 分割模型：自动标注 + 训练。

问题背景：电脑上那个 137MB 的分割模型精度够，但手机跑不动（单帧 2~4 秒）。
解法是"老师带学生"——用它给真实视频自动打标签，再训一个 6MB 的 nano 分割模型。

三步都可以单独跑：
  抽帧   python tools/train_blindpath.py extract --video 走路.mp4
  标注   python tools/train_blindpath.py label
  训练   python tools/train_blindpath.py train --epochs 40
  一把梭 python tools/train_blindpath.py all --video 走路.mp4 --epochs 40

抽帧和标注都不需要人工参与：标签是老师模型生成的，不是手画的。
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# 数据集默认放在项目下的 datasets；训练产物放同级 runs。
# 注意：整条路径必须是纯英文。ultralytics 内部用 cv2.imread/imwrite，
# 遇到中文路径会静默返回 None / False，样本和标签会"看起来成功、实际全丢"。
# 项目本身放在中文目录时，用环境变量指到别处，例如：
#   set GV_BASE=D:\gv-data
BASE = Path(os.environ.get("GV_BASE", str(ROOT / "datasets")))
DATA = BASE / "blindpath"
RUNS = BASE / "runs"
TEACHER = ROOT / "models" / "yolo-seg.pt"

# 老师模型的类别名 → 学生模型的数字类别
CLASS_MAP = {"blind_path": 0, "road_crossing": 1}
NAMES = {0: "blind_path", 1: "road_crossing"}


def _guard_path() -> None:
    """路径里带中文就直接说清楚，别让人对着"成功 0 张"猜半天。"""
    text = str(BASE)
    bad = [c for c in text if ord(c) > 127]
    if bad:
        raise SystemExit(
            "数据目录含非英文字符，cv2 在 Windows 上会静默失败：\n  %s\n"
            "请把项目放到纯英文路径，或设置环境变量 GV_BASE 指向纯英文目录，例如：\n"
            "  set GV_BASE=D:\\gv-data" % text
        )


def imwrite(path: Path, img) -> None:
    """cv2.imwrite 在非 ASCII 路径上会静默失败，这里用 Python 写字节。"""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("编码失败: %s" % path)
    Path(path).write_bytes(buf.tobytes())


def imread(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)



def extract(video: str, out_dir: Path | None = None, interval: float = 1.0,
            max_frames: int = 400, prefix: str = "", rotate: int = 0):
    """按秒抽帧，跳过几乎重复的画面（人停下、镜头不动时会有大量废帧）。

    prefix 用于多段视频：不同视频各自从 0 编号，不加前缀会互相覆盖。
    rotate 默认 0：这些录屏本身已经是竖屏正方向，再转就会把画面转歪。
    """
    out_dir = out_dir or DATA / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频: " + video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(fps * interval))
    turns = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}

    saved, idx, last_sig = 0, 0, None
    while saved < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            if rotate in turns:
                frame = cv2.rotate(frame, turns[rotate])
            sig = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
            if last_sig is None or np.abs(sig - last_sig).mean() > 2.5:
                imwrite(out_dir / ("%sf%05d.jpg" % (prefix, saved)), frame)
                last_sig = sig
                saved += 1
        idx += 1
    cap.release()
    print("抽帧完成: %s → %d 张" % (Path(video).name[:12], saved))
    return saved


def label(conf: float = 0.30, imgsz: int = 640, keep_empty: float = 0.15):
    """老师模型自动标注。掩码多边形直接写成 YOLO 分割格式的 txt。"""
    from ultralytics import YOLO

    raw = DATA / "raw"
    images = DATA / "images"
    labels = DATA / "labels"
    preview = DATA / "preview"
    for d in (images, labels, preview):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    if not raw.exists():
        raise SystemExit("还没有原始帧，先跑 extract")

    model = YOLO(str(TEACHER))
    files = sorted(raw.glob("*.jpg"))
    hit = empty = 0
    for f in files:
        img = imread(f)
        if img is None:
            print("读不了这张，跳过:", f)
            continue
        res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        lines = []
        kept = []
        if res.masks is not None and len(res.masks.data) > 0:
            names = model.names or {}
            for poly, cls in zip(res.masks.xyn, res.boxes.cls):
                name = str(names.get(int(cls), "")).lower()
                cid = CLASS_MAP.get(name, 0 if "blind" in name else None)
                if cid is None:
                    continue
                if len(poly) < 3:
                    continue
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                # 盲道是从脚下延伸出去的长条：矮胖的、悬在画面中部的、
                # 细得像地砖缝的，基本都是把裤子反光、白线当成盲道了
                if bh < 0.10 or bw < 0.02 or bw > 0.85:
                    continue
                if bh / max(bw, 1e-6) < 1.2:
                    continue
                if max(ys) < 0.75:
                    continue
                coords = " ".join("%.5f %.5f" % (x, y) for x, y in poly)
                lines.append("%d %s" % (cid, coords))
                kept.append((cid, [(int(x * img.shape[1]), int(y * img.shape[0])) for x, y in poly]))
        # 保留少量"确实没有盲道"的负样本，否则模型会把地砖全当成盲道
        if not lines and random.random() > keep_empty:
            continue
        name = f.stem + ".txt"
        (labels / name).write_text("\n".join(lines), encoding="utf-8")
        shutil.copy(f, images / f.name)
        if kept:
            # 抽查用：认出来的盲道区域涂半透明蓝，边线描红。
            # 自动标注不是百分百准，训练前应该看一眼这些预览
            overlay = img.copy()
            for cid, pts in kept:
                cv2.fillPoly(overlay, [np.array(pts, np.int32)],
                             (255, 200, 0) if cid == 0 else (0, 220, 120))
                cv2.polylines(img, [np.array(pts, np.int32)], True, (0, 0, 255), 2)
            vis = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                (preview / f.name).write_bytes(buf.tobytes())
        hit += 1 if lines else 0
        empty += 0 if lines else 1

    if hit + empty == 0:
        # 一张都没留下时用前几张当负样本。
        # 否则数据集是空的，训练阶段会直接报错，用户看不懂原因
        for f in files[:3]:
            shutil.copy(f, images / f.name)
            (labels / (f.stem + ".txt")).write_text("", encoding="utf-8")
            empty += 1
        print("警告: 这段视频里没识别到盲道，已留 %d 张空样本占位" % len(files[:3]))
        print("如果是真实现场，检查一下镜头是否拍到了地面")

    print("标注完成: 有目标 %d 张, 空样本 %d 张 → %s" % (hit, empty, images))
    print("标注预览:", preview)
    write_yaml()


def write_yaml():
    """按 8:2 划分训练/验证集。"""
    images = DATA / "images"
    labels = DATA / "labels"
    files = sorted(images.glob("*.jpg"))
    if not files:
        raise SystemExit("标注后没有留下任何图片：视频可能太短，或者镜头没拍到地面")

    def labeled(p: Path) -> bool:
        lab = labels / (p.stem + ".txt")
        return lab.exists() and lab.stat().st_size > 0

    # 有标签的和没标签的分开各取 20% 验证：混在一起随机分，
    # 很容易出现验证集里一条盲道都没有，指标直接算成 0，best.pt 也就失去意义
    pos = [f for f in files if labeled(f)]
    neg = [f for f in files if not labeled(f)]
    random.seed(0)
    random.shuffle(pos)
    random.shuffle(neg)

    def cut_of(items):
        if not items:
            return [], []
        n = max(1, int(len(items) * 0.8))
        return items[:n], items[n:]

    p_tr, p_va = cut_of(pos)
    n_tr, n_va = cut_of(neg)
    for split, group in (("train", p_tr + n_tr), ("val", p_va + n_va)):
        idir = DATA / "images" / split
        ldir = DATA / "labels" / split
        for d in (idir, ldir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        for f in group:
            if not f.exists():
                continue
            shutil.move(str(f), str(idir / f.name))
            lab = labels / (f.stem + ".txt")
            if lab.exists():
                shutil.move(str(lab), str(ldir / lab.name))
            else:
                (ldir / (f.stem + ".txt")).write_text("", encoding="utf-8")

    # 图片只有一两张时验证集会空，复制一份过去，否则训练阶段没法验证
    if not list((DATA / "images" / "val").glob("*.jpg")):
        train_imgs = list((DATA / "images" / "train").glob("*.jpg"))
        if train_imgs:
            f = train_imgs[0]
            shutil.copy(str(f), str(DATA / "images" / "val" / f.name))
            lab = DATA / "labels" / "train" / (f.stem + ".txt")
            if lab.exists():
                shutil.copy(str(lab), str(DATA / "labels" / "val" / lab.name))
            else:
                (DATA / "labels" / "val" / (f.stem + ".txt")).write_text("", encoding="utf-8")

    # 这一步必须在两个集合都搬完之后：ultralytics 会缓存标签列表，
    # 缓存里记着"验证集没有标签"就会一直按 0 指标算
    for f in labels.glob("*.txt"):
        f.unlink()
    for c in labels.glob("*.cache"):
        c.unlink()

    yml = DATA / "data.yaml"
    yml.write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: blind_path\n  1: road_crossing\n"
        % str(DATA).replace("\\", "/"),
        encoding="utf-8",
    )
    print("数据集就绪: %s" % yml)


def _weight(name: str) -> Path:
    """预训练权重统一放在项目 models 下（也兼容数据目录里的 weights）。

    ultralytics 自己去 GitHub 下权重时会卡在证书校验上（有些机器拿不到根证书），
    所以改成事先用 curl 下好，这里只负责找路径。
    """
    for local in (ROOT / "models" / Path(name).name, BASE / "weights" / Path(name).name):
        if local.exists():
            return local
    print("缺少预训练权重:", name, "——请下载后放到", ROOT / "models")
    return Path(name)


def train(epochs: int = 40, imgsz: int = 512, batch: int = 8, model: str = "yolo11n-seg.pt"):
    """训 nano 分割。手机上跑的是导出后的 onnx，输入可以再小到 320。"""
    from ultralytics import YOLO

    yml = DATA / "data.yaml"
    if not yml.exists():
        raise SystemExit("还没有数据集，先跑 label")
    device = 0
    try:
        import torch

        if not torch.cuda.is_available():
            device = "cpu"
            print("没有可用 GPU，用 CPU 训练会慢很多")
    except Exception:
        device = "cpu"

    net = YOLO(model if Path(model).exists() else str(_weight(model)))
    net.train(
        data=str(yml), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
        project=str(RUNS), name="blindpath_nano", exist_ok=True,
        patience=15, mosaic=0.3, degrees=3.0, fliplr=0.5,
        hsv_v=0.5, hsv_s=0.5,   # 夜路、逆光都要能认，颜色扰动开大一点
        workers=4,
    )
    best = RUNS / "blindpath_nano" / "weights" / "best.pt"
    print("训练完成，最优权重:", best)
    return best


def export(best: Path, imgsz: int = 320):
    """导出成手机用的 onnx，顺便报告体积。"""
    from ultralytics import YOLO

    net = YOLO(str(best))
    path = net.export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    size = Path(path).stat().st_size / 1e6
    dst = ROOT / "models" / "blindpath_nano.onnx"
    shutil.copy(path, dst)
    shutil.copy(best, ROOT / "models" / "blindpath_nano.pt")
    asset = ROOT / "android" / "app" / "src" / "main" / "assets" / "models" / dst.name
    shutil.copy(path, asset)
    print("已导出 %s（%.1f MB）→ %s，并同步到 APK assets" % (path, size, dst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "label", "train", "export", "all"])
    ap.add_argument("--video", nargs="+", default=[], help="可以一次给多段视频")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--rotate", type=int, default=0, help="0/90/180/270，默认不转")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--model", default="", help="继续训练时传上次 best.pt；留空则优先用现有学生模型")
    args = ap.parse_args()
    _guard_path()
    print("数据目录:", BASE)

    if args.stage in ("extract", "all"):
        if not args.video:
            raise SystemExit("extract 需要 --video")
        for i, video in enumerate(args.video):
            extract(video, interval=args.interval, max_frames=args.max_frames,
                    prefix="v%d_" % i, rotate=args.rotate)
    if args.stage in ("label", "all"):
        label()
    if args.stage in ("train", "all"):
        previous = ROOT / "models" / "blindpath_nano.pt"
        base_model = args.model or (str(previous) if previous.exists() else "yolo11n-seg.pt")
        best = train(epochs=args.epochs, imgsz=args.imgsz, model=base_model)
        if best.exists():
            export(best)


if __name__ == "__main__":
    main()
