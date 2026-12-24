"""裁掉语音片段首尾的静音。

为什么要单独做这一步：播报是把"左前方 + 两米 + 有 + 行人"这样的小片段
一首一首拼起来的。如果每段都带 200ms 的空白，一句话就有将近一秒的停顿，
听起来又慢又一顿一顿的，光把合成语速调快解决不了这个问题。

用法（gen_tts.ps1 跑完之后）：
    python tools/trim_tts.py
"""
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets" / "tts"

# 16bit 采样，超过这个幅度才算有声音（约 -40 dB）
THRESHOLD = 328
# 首尾各留一点余量，切太干净会显得生硬
MARGIN_MS = 25


def trim(path: Path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as w:
        params = w.getparams()
        frames = w.readframes(params.nframes)

    step = 2  # 16bit
    count = len(frames) // step
    if count == 0:
        return 0, 0

    samples = memoryview(frames)
    first, last = -1, -1
    for i in range(count):
        v = samples[i * 2] | (samples[i * 2 + 1] << 8)
        if v >= 32768:
            v -= 65536
        if abs(v) > THRESHOLD:
            if first < 0:
                first = i
            last = i
    if first < 0:
        return 0, 0  # 整段都是静音，不动它

    margin = int(params.framerate * MARGIN_MS / 1000)
    first = max(0, first - margin)
    last = min(count - 1, last + margin)
    if first == 0 and last == count - 1:
        return 0, 0

    kept = frames[first * step:(last + 1) * step]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(params.sampwidth)
        w.setframerate(params.framerate)
        w.writeframes(kept)
    return (count - (last - first + 1)) * 1000 // params.framerate, count * 1000 // params.framerate


def main() -> int:
    if not ASSETS.exists():
        print("找不到语音目录，先跑 tools\\gen_tts.ps1:", ASSETS)
        return 1
    files = sorted(ASSETS.glob("*.wav"))
    if not files:
        print("目录里没有 wav")
        return 1
    saved_ms = 0
    total_ms = 0
    for f in files:
        cut, total = trim(f)
        saved_ms += cut
        total_ms += total
    before = total_ms / 1000
    after = (total_ms - saved_ms) / 1000
    print("处理 %d 段：%.1f 秒 → %.1f 秒（省下 %.1f 秒空白）"
          % (len(files), before, after, saved_ms / 1000))
    return 0


if __name__ == "__main__":
    sys.exit(main())
