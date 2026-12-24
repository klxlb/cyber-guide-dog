"""YOLO-World 开放词汇识别：只在说“这是什么”时跑一帧，平时不占用主循环。

COCO 那 80 类里没有眼镜、门、垃圾桶这些东西，靠这个模型用文字描述去认。
眼镜这类小东西整帧看容易漏，所以整帧没看清时再把画面中间放大看一遍。
"""
import threading

import numpy as np
from ultralytics import YOLO

# 英文提示词 -> 中文播报词，中文词必须能在 speech.py 的词表里找到
CLASSES = {
    "glasses": "眼镜",
    "door": "门",
    "trash can": "垃圾桶",
    "stair": "楼梯",
    "whiteboard": "白板",
    "cabinet": "柜子",
    "cup": "杯子",
    "bottle": "瓶子",
    "chair": "椅子",
    "person": "人",
    "laptop": "笔记本电脑",
    "keyboard": "键盘",
    "monitor": "显示器",
    "backpack": "背包",
    "tissue box": "纸巾盒",
    "cable": "线缆",
    "umbrella": "伞",
    "table": "桌子",
    "sofa": "沙发",
    "toilet": "马桶",
    "sink": "水槽",
    "vase": "花瓶",
    "potted plant": "花盆",
    "bench": "长椅",
    "refrigerator": "冰箱",
    "fire hydrant": "消防栓",
}

# 中间这块区域放大后重看，手里拿着的小东西基本都落在这里
CROP_BOX = (0.15, 0.10, 0.85, 0.90)


class WorldSpotter:
    def __init__(self, model_path: str, conf: float = 0.35, imgsz: int = 640):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.model = None
        self.lock = threading.Lock()

    def spot(self, bgr: np.ndarray) -> list[dict]:
        with self.lock:
            if self.model is None:
                model = YOLO(self.model_path)
                model.set_classes(list(CLASSES.keys()))
                self.model = model
            model = self.model
            found = self._run(model, bgr, offset=(0.0, 0.0), scale=(1.0, 1.0))

            h, w = bgr.shape[:2]
            x1, y1, x2, y2 = CROP_BOX
            crop = bgr[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            if crop.size:
                span = ((x1, y1), (x2 - x1, y2 - y1))
                if not found or found[0]["conf"] < 0.45:
                    # 整帧看不准，就把中间放大再看一遍，眼镜这种小东西差别很大
                    found = self._merge(found, self._run(model, crop, *span))
                if not found:
                    # 还是没有：用户是专门举着东西问的，宁可给个低分结果也别一句“没看清”
                    found = self._run(model, crop, *span, conf=0.12)
        return found[:5]

    def _run(self, model, img: np.ndarray, offset, scale, conf: float | None = None) -> list[dict]:
        result = model.predict(
            img, imgsz=self.imgsz, conf=self.conf if conf is None else conf, verbose=False
        )[0]
        ch, cw = img.shape[:2]
        found: list[dict] = []
        for box in result.boxes:
            name = model.names[int(box.cls[0])]
            zh = CLASSES.get(name)
            if not zh:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            cx_ratio = (offset[0] + (x1 + x2) / 2.0 / cw * scale[0])
            area_ratio = (x2 - x1) * (y2 - y1) / (cw * ch) * scale[0] * scale[1]
            found.append(
                {
                    "en": name,
                    "zh": zh,
                    "conf": round(float(box.conf[0]), 2),
                    "cx_ratio": cx_ratio,
                    "area_ratio": round(area_ratio, 3),
                }
            )
        found.sort(key=lambda o: o["conf"], reverse=True)
        return found

    @staticmethod
    def _merge(base: list[dict], extra: list[dict]) -> list[dict]:
        """整帧和放大两次的结果合并，同一个东西只留置信度高的那次。"""
        seen: dict[str, dict] = {}
        for item in base + extra:
            key = item["zh"]
            if key not in seen or item["conf"] > seen[key]["conf"]:
                seen[key] = item
        merged = sorted(seen.values(), key=lambda o: o["conf"], reverse=True)
        return merged
