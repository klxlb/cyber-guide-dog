"""盲道分割与方向引导。

模型来自 OpenAIglasses 项目（yolo-seg.pt）。借它的分割思路，但不借它的工程：
  - 不做光流外推（原作者自己都把 MASK_MISS_TTL 设成了 0）
  - 不在每帧同时跑三个大模型
  - 只输出三样东西：盲道在哪、往哪弯、人偏没偏

坐标约定：图像左上角为原点，x 向右，y 向下。
"""
import math
import time

import cv2
import numpy as np


class BlindPathGuide:
    def __init__(self, model_path: str, imgsz: int = 416, conf: float = 0.35):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        # 416 足够看清盲道走向，比 640 快一倍；分割在 CPU 上跑，尺寸就是命
        self.imgsz = imgsz
        self.conf = conf
        self.names = getattr(self.model, "names", {}) or {}
        self.last_ms = 0.0

    # ---------- 掩码 ----------

    def _masks_by_class(self, result, shape) -> dict:
        """按类别名把掩码分开：盲道（blind_path）和斑马线（road_crossing）各算各的。"""
        h, w = shape[:2]
        masks = result.masks
        if masks is None or len(masks.data) == 0:
            return {}
        data = masks.data.cpu().numpy()
        classes = [int(c) for c in result.boxes.cls] if result.boxes is not None else []

        out: dict[str, np.ndarray] = {}
        for i, cls_id in enumerate(classes):
            name = str(self.names.get(cls_id, "")).lower()
            key = "blind_path" if "blind" in name else (
                "road_crossing" if "cross" in name else name)
            m = cv2.resize(data[i], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
            if key in out:
                out[key] |= m
            else:
                out[key] = m
        return out

    # ---------- 几何 ----------

    @staticmethod
    def _centerline(mask):
        """逐行取掩码中心，得到盲道中心线。只看画面下 70%，远处的分叉不作数。"""
        h, w = mask.shape
        points = []
        for y in range(int(h * 0.3), h, max(4, h // 60)):
            xs = np.where(mask[y] > 0)[0]
            if len(xs) > w * 0.01:
                points.append((float(xs.mean()), float(y)))
        return points

    def analyze(self, bgr) -> dict:
        started = time.time()
        result = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        self.last_ms = (time.time() - started) * 1000

        masks = self._masks_by_class(result, bgr.shape)
        h, w = bgr.shape[:2]

        # 斑马线：画面下半部出现就算数；中心偏哪边，人就先往哪边挪
        crossing = False
        crossing_offset = 0.0
        cm = masks.get("road_crossing")
        if cm is not None and cm.any():
            lower = cm[int(h * 0.45):, :]
            if lower.any() and lower.mean() > 0.01:
                crossing = True
                ys, xs = np.where(lower)
                crossing_offset = float((xs.mean() - w / 2) / w)

        bm = masks.get("blind_path")
        if bm is None or not bm.any():
            return {"found": False, "crossing": crossing,
                    "crossing_offset": round(crossing_offset, 3)}
        mask = (bm * 255).astype(np.uint8)

        points = self._centerline(mask)
        if len(points) < 6:
            return {"found": False, "crossing": crossing,
                    "crossing_offset": round(crossing_offset, 3)}

        # 近端 = 画面最下面那段（脚边），远端 = 上面那段（要走去的方向）
        near = points[-1]
        far = points[0]
        offset = (near[0] - w / 2) / w          # <0 盲道在人左边
        dx = far[0] - near[0]
        dy = max(1.0, near[1] - far[1])
        turn_deg = math.degrees(math.atan2(dx, dy))   # >0 向右弯

        return {
            "found": True,
            "crossing": crossing,
            "crossing_offset": round(crossing_offset, 3),
            "offset": round(offset, 3),
            "turn_deg": round(turn_deg, 1),
            "mask_ratio": round(float((mask > 0).mean()), 4),
            "near": [round(near[0], 1), round(near[1], 1)],
            "far": [round(far[0], 1), round(far[1], 1)],
            "points": [[round(x, 1), round(y, 1)] for x, y in points[::4]],
        }

    @staticmethod
    def guidance(info: dict) -> str:
        """把几何结果翻成一句能照做的话。"""
        if not info.get("found"):
            return ""
        offset = info["offset"]
        turn = info["turn_deg"]
        if offset < -0.10:
            return "盲道在左边，向左靠"
        if offset > 0.10:
            return "盲道在右边，向右靠"
        if turn > 25:
            return "盲道向右转"
        if turn < -25:
            return "盲道向左转"
        return "沿盲道直行"


class BlindNavigator:
    """盲道与过街的状态机。

    为什么需要状态而不是单帧：分割会抖，直接拿单帧结果播报就会一会儿让往左、
    一会儿让往右。状态机把"上盲道→直行→转弯"和"对准斑马线→等灯→过街"串起来，
    播报的是"下一步该做什么"，不是"这一帧看到了什么"。

    避障优先级永远在状态机之上：有障碍时外部只报障碍，状态照常迁移。
    """

    def __init__(self):
        self.state = "off"       # off 无盲道 / on 在道上直行 / align 偏离 / turn 转弯
        self.crossing = "none"   # none / approach 对准 / wait 等灯 / cross 可过街
        self.miss = 0
        self._last = ""
        self._last_at = 0.0
        self._offset = None
        self._turn = None

    def update(self, info: dict, light: dict | None = None) -> str:
        now = time.time()
        found = bool(info.get("found"))

        # ---- 盲道状态迁移 ----
        if found:
            self.miss = 0
            # 指数平滑：单帧抖一下不会改变方向，避免"向左靠"紧接着又"向右靠"
            raw_off = info.get("offset", 0.0)
            raw_turn = info.get("turn_deg", 0.0)
            self._offset = raw_off if self._offset is None else self._offset * 0.7 + raw_off * 0.3
            self._turn = raw_turn if self._turn is None else self._turn * 0.7 + raw_turn * 0.3
            offset, turn = self._offset, self._turn
            if abs(offset) > 0.12:
                self.state = "align"
            elif abs(turn) > 25:
                self.state = "turn"
            else:
                self.state = "on"
        else:
            self.miss += 1
            if self.miss >= 2:
                self.state = "off"

        # ---- 过街状态迁移：先对准斑马线中心，再看灯 ----
        if info.get("crossing"):
            color = (light or {}).get("color")
            if color == "red":
                self.crossing = "wait"
            elif color == "green":
                self.crossing = "cross"
            else:
                self.crossing = "approach"
        else:
            self.crossing = "none"

        # ---- 生成引导语 ----
        text = ""
        if self.crossing == "wait":
            text = "红灯，请等待"
        elif self.crossing == "cross":
            text = "绿灯，可以过街"
        elif self.crossing == "approach":
            off = info.get("crossing_offset", 0.0)
            if off < -0.12:
                text = "向左移一点"
            elif off > 0.12:
                text = "向右移一点"
            else:
                text = "前方斑马线"
        elif self.state == "align":
            text = "盲道在左边，向左靠" if (self._offset or 0.0) < 0 else "盲道在右边，向右靠"
        elif self.state == "turn":
            text = "盲道向右转" if (self._turn or 0.0) > 0 else "盲道向左转"
        elif self.state == "on":
            text = "沿盲道直行"
        elif self.miss >= 2 and self._last.startswith(("盲道", "沿盲道")):
            text = "盲道断了"

        if not text:
            return ""
        changed = text != self._last
        # 方向/状态变了 4 秒内就说；同一个状态最多 20 秒重复一次，避免一路唠叨
        if (changed and now - self._last_at > 4) or (now - self._last_at > 20):
            self._last = text
            self._last_at = now
            return text
        return ""
