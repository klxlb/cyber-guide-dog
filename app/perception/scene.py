"""手里举着东西问“这是什么”时，用 CLIP 对画面中间那块做整块分类。

YOLO-World 认不出眼镜这种细长物件（实测举到镜头前也认不出），
CLIP 看“这一块整体是什么”反而准，两个模型互补：
YOLO-World 负责定位，CLIP 在“手里有东西”时负责下结论。
"""
import threading

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics.nn.text_model import CLIP

# 中文播报词 -> 几种英文说法，取平均向量比单句稳很多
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
    "人": ["a person", "a person's hand", "an arm"],
}

# 举着东西问的时候，东西基本都在画面下半部分中间
CROP = (0.20, 0.42, 0.80, 0.96)


class SceneClassifier:
    def __init__(self, min_prob: float = 0.45):
        self.min_prob = min_prob
        self.model = None
        self.text_feat = None
        self.names: list[str] = []
        self.lock = threading.Lock()

    def _ensure(self):
        if self.model is not None:
            return
        model = CLIP("ViT-B/32", torch.device("cpu"))
        feats = []
        for prompts in GROUPS.values():
            f = model.encode_text(model.tokenize(prompts))
            f = f / f.norm(p=2, dim=-1, keepdim=True)
            mean = f.mean(dim=0)
            feats.append(mean / mean.norm(p=2))
        self.text_feat = torch.stack(feats)
        self.names = list(GROUPS.keys())
        self.model = model

    def classify(self, bgr: np.ndarray) -> list[dict]:
        """返回按可能性排序的几个候选，第一个就是“最像什么”。"""
        with self.lock:
            self._ensure()
            h, w = bgr.shape[:2]
            x1, y1, x2, y2 = CROP
            crop = bgr[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            if crop.size == 0:
                return []
            pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            tensor = self.model.image_preprocess(pil).unsqueeze(0).to(self.model.device)
            with torch.no_grad():
                feat = self.model.model.encode_image(tensor).float()
                feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
                prob = (100.0 * feat @ self.text_feat.T).softmax(dim=-1)[0]
            top = prob.topk(min(3, len(self.names)))
            return [
                {"zh": self.names[int(i)], "prob": round(float(p), 3)}
                for p, i in zip(top.values, top.indices)
            ]
