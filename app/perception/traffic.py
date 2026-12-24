"""红绿灯颜色与盲道识别（基于颜色，成本极低）。"""
import cv2
import numpy as np


def light_color(bgr: np.ndarray, bbox) -> dict | None:
    """裁剪灯框，用 HSV 判断亮起的是哪种颜色。"""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    h, w = bgr.shape[:2]
    crop = bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    masks = {
        "red": (((hue < 10) | (hue > 170)) & (sat > 120) & (val > 110)),
        "yellow": ((hue >= 15) & (hue <= 35) & (sat > 120) & (val > 140)),
        "green": ((hue >= 40) & (hue <= 95) & (sat > 100) & (val > 110)),
    }
    total = float(crop.shape[0] * crop.shape[1])
    scored = {name: float(mask.sum()) / total for name, mask in masks.items()}
    color, ratio = max(scored.items(), key=lambda kv: kv[1])
    if ratio < 0.05:
        return None
    return {"color": color, "ratio": round(ratio, 3)}


def detect_tactile_paving(bgr: np.ndarray) -> dict | None:
    """找画面下半部的黄色盲道（导盲线）。"""
    h, w = bgr.shape[:2]
    roi = bgr[int(h * 0.45):h]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([13, 60, 80]), np.array([42, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    ratio = float(mask.mean() / 255.0)
    if ratio < 0.02 or ratio > 0.15:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(biggest)
    if cw < w * 0.05 or ch < roi.shape[0] * 0.05:
        return None
    if cw > w * 0.75:
        return None

    # 盲道是细长条，用最小外接矩形排除大片黄色墙面、地砖
    rect = cv2.minAreaRect(biggest)
    side_a, side_b = rect[1]
    long_side, short_side = max(side_a, side_b), min(side_a, side_b)
    if short_side < 8 or long_side / max(1.0, short_side) < 2.2:
        return None

    # 真正的盲道会一直延伸到脚边，要求掩码接触到画面底部
    if y + ch < roi.shape[0] * 0.85:
        return None

    center = x + cw / 2.0
    offset = (center / w) - 0.5
    if offset < -0.15:
        side = "左侧"
    elif offset > 0.15:
        side = "右侧"
    else:
        side = "正前方"
    return {"side": side, "ratio": round(ratio, 3)}
