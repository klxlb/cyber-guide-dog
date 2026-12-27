"""YOLO 目标检测，输出带中文名、是否贴地的检测框。"""
import numpy as np
from ultralytics import YOLO

# COCO 类别中文名（只列会出现在出行场景里的）
ZH_NAMES = {
    "person": "行人",
    "bicycle": "自行车",
    "car": "汽车",
    "motorcycle": "摩托车",
    "bus": "公交车",
    "truck": "货车",
    "train": "列车",
    "dog": "狗",
    "cat": "猫",
    "bird": "鸟",
    "horse": "马",
    "sheep": "羊",
    "cow": "牛",
    "traffic light": "红绿灯",
    "stop sign": "停止标志",
    "bench": "长椅",
    "chair": "椅子",
    "couch": "沙发",
    "dining table": "桌子",
    "backpack": "背包",
    "handbag": "包",
    "suitcase": "行李箱",
    "umbrella": "伞",
    "bottle": "瓶子",
    "cup": "杯子",
    "book": "书",
    "potted plant": "花盆",
    "fire hydrant": "消防栓",
    "manhole_cover": "井盖",
    "parking meter": "停车咪表",
    "skateboard": "滑板",
    "sports ball": "球",
    "kite": "风筝",
    "surfboard": "冲浪板",
    "tv": "显示器",
    "laptop": "笔记本电脑",
    "cell phone": "手机",
    "keyboard": "键盘",
    "mouse": "鼠标",
    "remote": "遥控器",
    "wine glass": "酒杯",
    "fork": "叉子",
    "knife": "刀",
    "spoon": "勺子",
    "bowl": "碗",
    "banana": "香蕉",
    "apple": "苹果",
    "sandwich": "三明治",
    "orange": "橙子",
    "broccoli": "西兰花",
    "carrot": "胡萝卜",
    "hot dog": "热狗",
    "pizza": "披萨",
    "donut": "甜甜圈",
    "cake": "蛋糕",
    "toilet": "马桶",
    "sink": "水槽",
    "refrigerator": "冰箱",
    "oven": "烤箱",
    "microwave": "微波炉",
    "toaster": "烤面包机",
    "scissors": "剪刀",
    "teddy bear": "玩具熊",
    "hair drier": "吹风机",
    "toothbrush": "牙刷",
    "tie": "领带",
    "clock": "钟",
    "vase": "花瓶",
    "elephant": "大象",
    "bear": "熊",
    "zebra": "斑马",
    "giraffe": "长颈鹿",
    "airplane": "飞机",
    "boat": "船",
    "tennis racket": "网球拍",
    "baseball bat": "棒球棒",
    "frisbee": "飞盘",
}

# 这些类别一般踩在地面上，可以用框底部换算距离
ON_GROUND = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
    "dog", "cat", "horse", "sheep", "cow", "bench", "chair", "dining table",
    "fire hydrant", "parking meter", "potted plant", "backpack", "suitcase",
    "manhole_cover",
}

# 只报跟走路真正有关系的类别。书、杯子、显示器这些桌面小东西小模型最爱认错
# （显示器→书、手→人），报出来只会制造噪音，所以干脆不报。
ALLOWED = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
    "dog", "cat", "bench", "chair", "dining table", "couch", "toilet",
    "potted plant", "backpack", "suitcase", "umbrella", "fire hydrant",
    "manhole_cover",
    "tv", "laptop", "stop sign", "traffic light",
    "refrigerator", "sink",
    # 室内常见的绊脚物和日常用品
    "bottle", "cup", "vase", "book", "cell phone", "keyboard", "mouse",
    "remote", "clock", "scissors", "bowl", "sports ball", "teddy bear",
}

# 框太小的检测基本是误报，占画面不到 0.2% 就不报
MIN_BOX_RATIO = 0.002

# 桌面小物件的真实宽度（米）。室内看不到地板时深度会算得偏大
# （鼠标明明在手边却报一米八），用“成像宽度反推距离”把距离拉回来
REAL_WIDTH = {
    "bottle": 0.065, "cup": 0.08, "vase": 0.10, "book": 0.18,
    "cell phone": 0.075, "keyboard": 0.44, "mouse": 0.10, "remote": 0.06,
    "clock": 0.20, "scissors": 0.09, "bowl": 0.16, "sports ball": 0.22,
    "teddy bear": 0.25, "laptop": 0.32, "backpack": 0.30,
}

# 人是最关键的类别，但小模型也最容易把手臂、袖子、衣架认成人，所以单独提高门槛
PERSON_CONF = 0.55
# 坐着办公的人只有头和肩，框接近方形；只挡掉明显横着的（手臂、袖子）
PERSON_MIN_ASPECT = 1.0
# 水瓶、杯子这类小东西模型也容易瞎报，门槛抬高一点
SMALL_OBJECT_CONF = 0.5


class Detector:
    def __init__(self, model_path: str, imgsz: int = 640, conf: float = 0.5):
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        # 有显卡就用显卡：CPU 上一帧要一百多毫秒，显卡上是十几毫秒
        self.device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                self.device = "0"
        except Exception:
            pass

    def detect(self, bgr: np.ndarray) -> list[dict]:
        result = self.model.predict(
            bgr, imgsz=self.imgsz, conf=self.conf, verbose=False, device=self.device
        )[0]

        h, w = bgr.shape[:2]
        area_min = MIN_BOX_RATIO * w * h

        items: list[dict] = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            name = result.names.get(cls_id, str(cls_id))
            if name not in ALLOWED:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            box_w, box_h = x2 - x1, y2 - y1
            if box_w * box_h < area_min:
                continue
            conf = float(box.conf[0])
            if name == "person":
                # 手举到镜头前会占掉小半个画面，几乎贴着镜头，
                # 这种情况除非非常确定，否则不当成人
                coverage = box_w * box_h / float(w * h)
                need = 0.80 if coverage > 0.45 else PERSON_CONF
                if conf < need:
                    continue
                if box_h < box_w * PERSON_MIN_ASPECT:
                    continue
            elif name in ("bottle", "cup", "vase") and conf < SMALL_OBJECT_CONF:
                continue
            items.append(
                {
                    "label": name,
                    "zh": ZH_NAMES.get(name, "障碍物"),
                    "conf": round(conf, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "on_ground": name in ON_GROUND,
                }
            )
        return items
