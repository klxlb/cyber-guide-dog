"""单张图片跑一遍感知流程，用来看 JSON 结构和可视化标注。

用法：
    .venv\\Scripts\\python.exe tools\\run_image.py 某张图.jpg [--height 1.45]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app.config import settings  # noqa: E402
from app.perception.pipeline import PerceptionPipeline  # noqa: E402

RISK_COLOR = {
    "high": (255, 77, 79),
    "mid": (255, 176, 32),
    "low": (53, 208, 127),
    "none": (125, 143, 161),
}

FONT_PATHS = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def load_font(size: int):
    for path in FONT_PATHS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def annotate(image, result):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    font = load_font(16)
    big = load_font(20)
    w, h = canvas.size

    for obs in result["obstacles"]:
        x1, y1, x2, y2 = (int(v) for v in obs["bbox"])
        color = RISK_COLOR.get(obs["risk"], RISK_COLOR["none"])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        text = f"{obs['zh']} {obs['distance']}m" if obs["distance"] else obs["zh"]
        tw, th = draw.textbbox((0, 0), text, font=font)[2:4]
        ty = max(0, y1 - th - 6)
        draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=color)
        draw.text((x1 + 5, ty + 3), text, fill=(8, 18, 12), font=font)

    sectors = result["free_space"]["sectors"]
    if sectors:
        band = w / len(sectors)
        for i, sec in enumerate(sectors):
            d = min(sec["clear"], 8.0)
            bar = int(d / 8.0 * (h * 0.18))
            x = int(i * band) + 4
            shade = (53, 208, 127) if d > 4 else (255, 176, 32) if d > 2 else (255, 77, 79)
            draw.rectangle([x, h - bar - 6, x + int(band) - 8, h - 6], fill=shade)
            draw.text((x + 6, h - bar - 26), f"{sec['side']} {sec['clear']}m",
                      fill=(255, 255, 255), font=font)

    y_cursor = 8
    for brk in result["ground_risk"]["breaks"]:
        text = f"{brk['side']} {brk['distance']}m {brk['type_zh']}"
        draw.text((10, y_cursor), text, fill=(255, 77, 79), font=big)
        y_cursor += 26

    light = result.get("traffic_light") or {}
    if light.get("detected"):
        draw.text((10, y_cursor), f"红绿灯: {light['color']}",
                  fill=(255, 209, 102), font=big)

    speech = result["speech"]
    tw, th = draw.textbbox((0, 0), speech, font=big)[2:4]
    draw.rectangle([0, h - th - 16, min(w, tw + 16), h], fill=(10, 16, 22))
    draw.text((8, h - th - 8), speech, fill=(255, 255, 255), font=big)

    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("用法: python tools/run_image.py 图片路径 [--height 1.45]")
        raise SystemExit(1)

    if "--height" in sys.argv:
        settings.camera_height = float(sys.argv[sys.argv.index("--height") + 1])

    image = cv2.imread(args[0])
    if image is None:
        print(f"读不到图片: {args[0]}")
        raise SystemExit(1)

    pipeline = PerceptionPipeline(settings)
    result = pipeline.process(image)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    out_path = ROOT / "out_annotated.jpg"
    cv2.imwrite(str(out_path), annotate(image, result))
    print(f"\n标注图已保存: {out_path}")


if __name__ == "__main__":
    main()
