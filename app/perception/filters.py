"""通用小滤波器。"""
from collections import deque


class MajorityFilter:
    """多数表决滤波（借自 OpenAIglasses 的 navigation_master）。

    红绿灯颜色、盲道方向这类会一跳一跳的信号，单帧结论不可靠：
    若干帧里谁出现次数多就信谁，比"连续两帧"更抗反光和误检。
    """

    def __init__(self, size: int = 8):
        self.buf = deque(maxlen=size)

    def push(self, value: str):
        self.buf.append(value)

    def majority(self) -> str:
        if not self.buf:
            return "unknown"
        counts: dict[str, int] = {}
        for v in self.buf:
            counts[v] = counts.get(v, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]
