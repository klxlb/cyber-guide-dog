"""用一张图反复推流，验证 WebSocket 链路和帧率。

用法：
    .venv\\Scripts\\python.exe tools\\test_ws.py samples\\bus.jpg [帧数]
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parent.parent
URL = "ws://127.0.0.1:8765/ws/stream"


async def main():
    image = Path(sys.argv[1] if len(sys.argv) > 1 else "samples/bus.jpg")
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    data = image.read_bytes()

    async with websockets.connect(URL, max_size=8 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "config", "camera_height": 1.45}))
        print("config:", await ws.recv())

        started = time.time()
        for i in range(rounds):
            await ws.send(data)
            result = json.loads(await ws.recv())
            print(
                f"{i + 1:02d} latency={result['latency_ms']:>4}ms "
                f"alert={result['alert']['level']:<5} "
                f"suggest={result['free_space']['suggest']:<3} "
                f"{result['speech']}"
            )
        used = time.time() - started
        print(f"\n{rounds} 帧耗时 {used:.2f}s，链路吞吐 {rounds / used:.1f} fps")


if __name__ == "__main__":
    asyncio.run(main())
