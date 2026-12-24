"""云端视觉辅助：只在用户主动问的时候调用，不进实时播报环路。

实时避障必须离线、快、稳；云端负责"看得懂"：
  - 认出 COCO 之外的东西（眼镜、门、药盒、屏幕文字）
  - 把一堆检测框说成一句人话

Key 存在项目根目录 cloud_config.json，可以在 exe 界面上填，不用手改文件。
没填 key 时所有函数都返回 None，由调用方回退到本地识别。
"""
import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "cloud_config.json"
SAY_SCRIPT = ROOT / "tools" / "say_wav.ps1"

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-vl-plus"


class CloudAssist:
    def __init__(self):
        self.api_key = os.getenv("DASHSCOPE_API_KEY", "")
        self.base_url = DEFAULT_BASE_URL
        self.model = DEFAULT_MODEL
        self._client = None
        self._client_key = ""
        self.load()

    # ---------- 配置 ----------

    def load(self):
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if data.get("api_key"):
            self.api_key = data["api_key"]
        self.base_url = data.get("base_url") or DEFAULT_BASE_URL
        self.model = data.get("model") or DEFAULT_MODEL
        self._client = None

    def save(self, api_key: str, base_url: str = "", model: str = ""):
        if api_key:
            self.api_key = api_key.strip()
        if base_url:
            self.base_url = base_url.strip()
        if model:
            self.model = model.strip()
        CONFIG_PATH.write_text(json.dumps({
            "api_key": self.api_key,
            "base_url": self.base_url,
            "model": self.model,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        self._client = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def info(self) -> dict:
        return {
            "available": self.available,
            "has_key": bool(self.api_key),
            "key_tail": self.api_key[-4:] if self.api_key else "",
            "base_url": self.base_url,
            "model": self.model,
        }

    @property
    def client(self):
        if not self.api_key:
            return None
        if self._client is None or self._client_key != self.api_key + self.base_url:
            from openai import OpenAI

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=40)
            self._client_key = self.api_key + self.base_url
        return self._client

    # ---------- 提问 ----------

    def _ask(self, bgr, prompt: str) -> str | None:
        client = self.client
        if client is None:
            return None
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": "data:image/jpeg;base64," + b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        return (resp.choices[0].message.content or "").strip()

    def what_is_this(self, bgr) -> str | None:
        return self._ask(bgr, (
            "这是一位盲人用手机拍下的画面。请用一句简短的中文告诉他正前方最主要的东西是什么，"
            "如果有文字请读出来。不要描述无关细节，不要给安全保证，控制在 30 字以内。"
        ))

    def summarize(self, bgr, obstacles: list | None = None) -> str | None:
        hint = ""
        if obstacles:
            hint = "\n本地检测器看到：" + "、".join(
                "%s在%s约%s米" % (o.get("zh"), o.get("side"), o.get("distance"))
                for o in obstacles[:5]
            )
        return self._ask(bgr, (
            "这是一位盲人第一视角的画面。请用一两句口语化的中文概括当前路况："
            "他在人行道还是马路上，前方通不通，最近的障碍是什么、在哪个方向。"
            "不要逐条罗列，不要安慰话，60 字以内。" + hint
        ))


def synthesize_wav(text: str) -> bytes | None:
    """把云端的整句回答转成语音。

    手机端播报用的是"内置音频拼接"，云端答案不在词表里，拼不出来；
    手机又未必有语音引擎，所以在电脑上用系统中文语音合成后整段发过去。
    """
    if not text or not SAY_SCRIPT.exists():
        return None
    started = time.time()
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(SAY_SCRIPT), "-Text", text, "-Out", out],
            capture_output=True, timeout=40, check=True,
        )
        data = Path(out).read_bytes()
        return data if len(data) > 1000 else None
    except Exception:
        return None
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass
