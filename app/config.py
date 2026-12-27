"""全局参数：模型路径、相机内参近似、风险阈值。

所有参数都刻意做成可配置：换成眼镜相机时只需要改 hfov / 相机高度。
"""
from dataclasses import asdict, dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


@dataclass
class Settings:
    # 模型
    det_model: str = str(MODELS_DIR / "yolo26n.pt")
    depth_model: str = str(MODELS_DIR / "depth_anything_v2_small.onnx")
    # 只在“这是什么”时用到的开放词汇模型，可以认眼镜、门、垃圾桶这类东西
    world_model: str = str(MODELS_DIR / "yolov8s-worldv2.pt")
    # 单帧细看是用户主动问的，宁可多报一点也别“没看清”
    world_conf: float = 0.22
    world_imgsz: int = 640
    # 手里举着东西时 CLIP 的判定门槛，低于这个数就还是按 YOLO-World 的结果说
    scene_conf: float = 0.45
    det_imgsz: int = 640
    det_conf: float = 0.5
    depth_w: int = 224
    depth_h: int = 168

    # 相机：手持约 1.45 米，装在眼镜上约 1.6 米
    camera_height: float = 1.45
    pitch_deg: float = 0.0
    hfov_deg: float = 66.0

    # 距离与风险
    max_distance: float = 15.0
    near_high: float = 1.2
    near_mid: float = 3.0

    # 处理
    fps_limit: float = 10.0
    enable_step_detect: bool = True
    enable_paving: bool = True

    # 一次最多念几个物体。三件是"听得完、记得住"的上限，再多就会挤掉下一句
    speak_max_objects: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


settings = Settings()
