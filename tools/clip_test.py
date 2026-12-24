"""用 CLIP 对“手里举着的东西”做整块分类：YOLO-World 认不出眼镜，这里用它兜底。

每个物品给几条不同的说法，取平均向量，比单句稳很多。
"""
import numpy as np
import cv2
import torch
from PIL import Image
from ultralytics.nn.text_model import CLIP

GROUPS = {
    "眼镜": ["a pair of eyeglasses", "eyeglasses held in a hand", "spectacles",
             "a person holding eyeglasses"],
    "瓶子": ["a water bottle", "a plastic bottle", "a bottle held in a hand"],
    "杯子": ["a cup", "a mug", "a cup held in a hand"],
    "手机": ["a mobile phone", "a smartphone held in a hand"],
    "笔记本电脑": ["a laptop computer", "a laptop on a desk"],
    "鼠标": ["a computer mouse", "a mouse on a desk"],
    "键盘": ["a computer keyboard"],
    "书": ["a book", "a notebook"],
    "剪刀": ["a pair of scissors", "scissors held in a hand"],
    "遥控器": ["a remote control", "a remote held in a hand"],
    "碗": ["a bowl", "a bowl on a table"],
    "背包": ["a backpack", "a bag"],
    "纸巾盒": ["a tissue box"],
    "线缆": ["a cable", "a wire"],
    "笔": ["a pen", "a pen held in a hand"],
    "手表": ["a wrist watch", "a watch on a wrist"],
    "人": ["a person", "a person's hand"],
}


def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    model = CLIP("ViT-B/32", torch.device("cpu"))
    class_feats = []
    names = list(GROUPS.keys())
    for prompts in GROUPS.values():
        feats = model.encode_text(model.tokenize(prompts))
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
        mean = feats.mean(dim=0)
        class_feats.append(mean / mean.norm(p=2))
    text_feat = torch.stack(class_feats)

    cases = [
        ("_debug/live2.jpg", "举着眼镜", (0.20, 0.45, 0.80, 0.95)),
        ("_debug/glasses.jpg", "桌面眼镜", (0.15, 0.10, 0.85, 0.90)),
        ("_debug/vid2/s5.jpg", "瓶子", (0.15, 0.10, 0.85, 0.90)),
        ("_debug/vid2/s2.jpg", "笔记本", (0.15, 0.10, 0.85, 0.90)),
        ("_debug/vid2/s3.jpg", "人", (0.15, 0.10, 0.85, 0.90)),
    ]
    out = []
    for path, tag, box in cases:
        img = imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        crop = img[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
        for name, im in (("整帧", img), ("裁中间", crop)):
            pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            tensor = model.image_preprocess(pil).unsqueeze(0).to(model.device)
            with torch.no_grad():
                feat = model.model.encode_image(tensor).float()
                feat /= feat.norm(p=2, dim=-1, keepdim=True)
                prob = (100.0 * feat @ text_feat.T).softmax(dim=-1)[0]
            top = prob.topk(3)
            items = [(names[int(i)], round(float(p), 3)) for p, i in zip(top.values, top.indices)]
            out.append(f"{path} {tag} {name} -> {items}")
    with open("_debug/clip_test.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
