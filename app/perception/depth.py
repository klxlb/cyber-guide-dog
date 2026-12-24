"""单目深度估计（DepthAnything V2 small，ONNX）。

输出的 disp 已经统一成「数值越大越近」，方便直接换算距离。
"""
import os

import cv2
import numpy as np
import onnxruntime as ort


def pick_providers() -> list[str]:
    """按可用后端挑最快的一个：DirectML（Windows 上直接吃 N 卡）> CUDA > CPU。

    想强制用 CPU 可以设置环境变量 GV_DEVICE=cpu。
    """
    want = os.environ.get("GV_DEVICE", "auto").strip().lower()
    if want == "cpu":
        return ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    for name in ("DmlExecutionProvider", "CUDAExecutionProvider"):
        if name in available:
            return [name, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class DepthEstimator:
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: str, size: tuple[int, int] = (336, 252)):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = pick_providers()
        if "DmlExecutionProvider" in providers:
            # DirectML 不支持内存复用和并行执行，开着会直接报错
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=providers
        )
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]
        self.size = size  # (w, h)

    def infer(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - self.MEAN) / self.STD
        tensor = rgb.transpose(2, 0, 1)[None]

        raw = self.session.run(None, {self.input_name: tensor})[0][0]
        disp = cv2.resize(raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return self._to_disparity(disp)

    @staticmethod
    def _to_disparity(disp: np.ndarray) -> np.ndarray:
        """统一成 0~1、越大越近。"""
        lo, hi = float(disp.min()), float(disp.max())
        if hi - lo < 1e-6:
            return np.zeros_like(disp)
        disp = (disp - lo) / (hi - lo)

        # 相机朝前时，画面底部一定比顶部近；据此判断模型的数值方向
        h = disp.shape[0]
        top = float(disp[: max(1, h // 4)].mean())
        bottom = float(disp[-max(1, h // 5):].mean())
        if bottom < top:
            disp = 1.0 - disp
        return disp.astype(np.float32)
