"""几何工具：单目测距、方位角、扇区可通行判断。

原理：相机高度已知时，画面里某个像素行 y 对应一个确定的俯角，
再用 h / tan(俯角) 就能估出地面点的距离。深度图用来给悬空物体、
以及几何法失效的情况兜底。
"""
import math

import cv2
import numpy as np

SECTORS = [
    (0.0, 0.2, "左侧"),
    (0.2, 0.4, "左前"),
    (0.4, 0.6, "正前"),
    (0.6, 0.8, "右前"),
    (0.8, 1.0, "右侧"),
]


def intrinsics(w: int, h: int, hfov_deg: float):
    fx = w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    return fx, fx, w / 2.0, h / 2.0


def distance_from_row(y: float, fy: float, cy: float, camera_height: float,
                      pitch_deg: float):
    """画面行号 → 地面距离（米）。接近地平线时返回 None。"""
    theta = math.atan2(y - cy, fy) + math.radians(pitch_deg)
    if theta <= math.radians(1.5):
        return None
    d = camera_height / math.tan(theta)
    if d <= 0 or d > 200:
        return None
    return d


def estimate_depth_scale(disp: np.ndarray, fy: float, cy: float,
                         camera_height: float, pitch_deg: float):
    """求 disp = k / 距离 的缩放系数 k；用画面底边的地面点标定。"""
    h, w = disp.shape
    row = int(h * 0.96)
    d = distance_from_row(row, fy, cy, camera_height, pitch_deg)
    if d is None:
        return None
    band = disp[int(h * 0.92):int(h * 0.99), int(w * 0.2):int(w * 0.8)]
    if band.size == 0:
        return None
    v = float(np.median(band))
    if v <= 1e-5:
        return None
    return v * d


def depth_distance(disp: np.ndarray, bbox, k):
    """用框下半部的深度中值估距离。"""
    if not k:
        return None
    h, w = disp.shape
    x1, y1, x2, y2 = bbox
    top = int(max(0, y1 + (y2 - y1) * 0.55))
    bottom = int(min(h, y2))
    left = int(max(0, x1))
    right = int(min(w, x2))
    if bottom <= top or right <= left:
        return None
    patch = disp[top:bottom, left:right]
    if patch.size == 0:
        return None
    v = float(np.median(patch))
    if v <= 1e-5:
        return None
    return k / v


def bearing_angle(x: float, cx: float, fx: float) -> float:
    return math.degrees(math.atan2(x - cx, fx))


def bearing_label(angle: float) -> str:
    if abs(angle) < 12:
        return "正前方"
    if angle <= -35:
        return "左侧"
    if angle < -12:
        return "左前方"
    if angle >= 35:
        return "右侧"
    return "右前方"


def sector_free_space(disp: np.ndarray, k, max_distance: float, fy: float,
                      cy: float, camera_height: float, pitch_deg: float):
    """把画面下方按列分成 5 个扇区，估每个方向能走多远。

    逐行逐列用 Python 循环太慢（一帧要上万次小数组运算），这里整列一次算完：
    每行先算出「平地应有的距离」d_geo，再拿实测深度换成 d_meas，
    d_meas 明显比 d_geo 近就说明那一行被东西挡住了。
    """
    h, w = disp.shape
    rows = np.arange(int(h * 0.97), int(h * 0.5), -8)
    if rows.size == 0:
        return []

    theta = np.arctan2(rows - cy, fy) + math.radians(pitch_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_geo = camera_height / np.tan(theta)
    d_geo = np.where(np.isfinite(d_geo) & (d_geo > 0) & (d_geo <= 200), d_geo, np.inf)

    out = []
    for x0, x1, label in SECTORS:
        samples = []
        for frac in (0.3, 0.5, 0.7):
            col = int(w * (x0 + (x1 - x0) * frac))
            band = disp[rows, max(0, col - 3): min(w, col + 4)]
            v = np.median(band, axis=1) if band.size else np.zeros(rows.shape)
            if k:
                d_meas = np.where(v > 1e-5, k / np.maximum(v, 1e-5), np.inf)
            else:
                d_meas = np.full(rows.shape, np.inf)
            blocked = (d_geo > max_distance) | (d_meas < d_geo * 0.65)
            hits = np.flatnonzero(blocked)
            if hits.size:
                samples.append(float(min(d_geo[hits[0]], max_distance)))
            else:
                finite = d_geo[np.isfinite(d_geo)]
                furthest = float(finite.max()) if finite.size else 1.0
                samples.append(float(min(max(furthest, 1.0), max_distance)))
        samples.sort()
        out.append({"side": label, "clear": round(samples[len(samples) // 2], 2)})
    return out


def suggest_side(sectors: list[dict]) -> str:
    if not sectors:
        return "正前方"
    front = next((s for s in sectors if s["side"] == "正前"), None)
    best = max(sectors, key=lambda s: s["clear"])
    # 正前只要不比最空的一侧差太多，就不必换方向
    if front and best["clear"] - front["clear"] < 0.8:
        return "正前方"
    return best["side"] if best["clear"] > 1.5 else "正前方"


def detect_ground_breaks(disp: np.ndarray, k, max_distance: float, fx: float,
                         threshold: float = 0.22):
    """在深度图上找水平方向的突变，判断台阶 / 路沿 / 跌落。

    属于启发式检测：只能提示「前方地面有高低差」，不做尺寸测量。
    """
    h, w = disp.shape
    y0, y1 = int(h * 0.55), int(h * 0.985)
    region = disp[y0:y1]
    if region.shape[0] < 8:
        return []

    diff = np.diff(region, axis=0)
    strong = (np.abs(diff) > threshold).astype(np.uint8)
    kernel = np.ones((1, max(5, w // 40)), np.uint8)
    strong = cv2.dilate(strong, kernel)
    ratio = strong.mean(axis=1)

    rows = np.where((ratio > 0.45) & (ratio < 0.9))[0]
    if rows.size == 0:
        return []

    # 连续行合并成一段
    groups, current = [], [rows[0]]
    for r in rows[1:]:
        if r - current[-1] <= 3:
            current.append(r)
        else:
            groups.append(current)
            current = [r]
    groups.append(current)

    breaks = []
    for group in groups:
        r = int(np.median(group))
        abs_row = r + y0
        sign = float(np.median(diff[r]))
        v = float(np.median(region[r]))
        if not k or v <= 1e-5:
            continue
        distance = k / v
        if distance <= 0 or distance > 8.0:
            continue
        kind = "step" if sign > 0 else "drop"
        col_center = int(np.argmax(strong[r]))
        side = bearing_label(bearing_angle(col_center, w / 2.0, fx))
        breaks.append(
            {
                "type": kind,
                "type_zh": "台阶或路沿" if kind == "step" else "下沉或坑洞",
                "side": side,
                "distance": round(min(distance, max_distance), 2),
                "confidence": round(min(1.0, float(ratio[r])), 2),
            }
        )
        if len(breaks) >= 2:
            break
    return breaks
