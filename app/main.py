"""Guide Vision 感知服务。

接口（设备无关，方便以后换到眼镜或机器人）：
  POST /api/frame      一次一张 JPEG，返回结构化感知结果
  WS   /ws/stream      持续推 JPEG 帧，逐帧返回结果（手机 / 眼镜主用）
  GET  /api/health     模型与运行状态
  GET  /api/config     读写相机参数（高度 / 俯仰 / 视场角）
  GET  /               浏览器调试页
"""
import asyncio
import base64
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response

from .config import settings
from .perception.cloud_assist import CloudAssist, synthesize_wav
from .perception.pipeline import PerceptionPipeline


class _QuietAccessLog(logging.Filter):
    """界面每两秒探一次健康检查，这些请求日志会把真正的识别日志冲掉，直接静音。"""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        # 界面每十秒轮询一次这些接口，日志里全是同一行，真正的识别信息会被冲掉
        quiet = ("/api/health", "/api/client_log", "/api/cloud_config")
        return not any(p in message for p in quiet)


logging.getLogger("uvicorn.access").addFilter(_QuietAccessLog())

app = FastAPI(title="Guide Vision Perception Service", version="1.0.0")
pipeline = PerceptionPipeline(settings)
# 云端辅助：只在用户主动问时用，不进实时避障环路
cloud = CloudAssist()

STATIC_DIR = Path(__file__).resolve().parent / "static"

# 最近一帧和它的识别结果，方便远程看"手机到底拍到了什么"
LAST: dict = {"jpeg": None, "result": None, "ts": 0.0}

# 手机端上报的现场信息（语音识别接没接上、权限给没给），盲人用户没法自己念日志
CLIENT_LOG: list[dict] = []


def decode_jpeg(data: bytes):
    if not data:
        return None
    buf = np.frombuffer(data, np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def upright(image, degrees: int):
    """手机竖着拿时传感器画面是横的，必须先转正再识别，否则准确率断崖式下降。"""
    if image is None or not degrees:
        return image
    if degrees == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


@app.get("/api/last_frame")
def last_frame():
    if LAST["jpeg"] is None:
        return JSONResponse({"error": "还没有收到任何帧"}, status_code=404)
    return Response(content=LAST["jpeg"], media_type="image/jpeg")


@app.get("/api/last_result")
def last_result():
    if LAST["result"] is None:
        return JSONResponse({"error": "还没有识别结果"}, status_code=404)
    return LAST["result"]


@app.post("/api/client_log")
async def client_log(request: Request):
    """手机端把语音/权限的现场情况报上来，方便远程排查。"""
    try:
        body = await request.json()
    except ValueError:
        body = {"event": "raw", "detail": "无法解析"}
    body["ts"] = time.time()
    body["client"] = request.client.host if request.client else "?"
    CLIENT_LOG.append(body)
    del CLIENT_LOG[:-30]
    return {"ok": True, "count": len(CLIENT_LOG)}


@app.get("/api/client_log")
def get_client_log():
    return {"items": CLIENT_LOG[-20:]}


def _cloud_answer(question: str) -> dict:
    """云端细看 / 路况概括。整句回答在电脑上合成语音，手机直接播，不依赖手机词表。"""
    empty = {"type": "describe", "cloud": False, "speech_parts": [], "audio": ""}
    if not cloud.available:
        return dict(empty, speech="云端还没填 API Key，请在电脑端界面上填一下。")
    if not LAST.get("jpeg"):
        return dict(empty, speech="还没有画面，请先开始识别。")
    image = decode_jpeg(LAST["jpeg"])
    if image is None:
        return dict(empty, speech="画面解码失败。")

    try:
        if "情况" in question or "路况" in question:
            obstacles = (LAST.get("result") or {}).get("obstacles") or []
            text = cloud.summarize(image, obstacles)
        else:
            text = cloud.what_is_this(image)
    except Exception as exc:
        return dict(empty, speech="云端出错了：" + str(exc)[:80])
    if not text:
        return dict(empty, speech="云端没给出回答。")

    audio = synthesize_wav(text)
    return {
        "type": "describe", "cloud": True, "speech": text, "speech_parts": [],
        "audio": base64.b64encode(audio).decode("ascii") if audio else "",
    }


@app.get("/api/cloud_config")
def get_cloud_config():
    return cloud.info()


@app.post("/api/cloud_config")
async def set_cloud_config(request: Request):
    body = await request.json()
    cloud.save(body.get("api_key", ""), body.get("base_url", ""), body.get("model", ""))
    return cloud.info()


@app.post("/api/ask")
async def ask_cloud(request: Request):
    try:
        body = await request.json()
        question = body.get("question", "这是什么")
    except ValueError:
        question = "这是什么"
    return await asyncio.to_thread(_cloud_answer, question)


@app.post("/api/describe")
async def describe():
    """“这是什么”：对最近一帧跑一次开放词汇识别。"""
    if not LAST.get("jpeg"):
        return JSONResponse({"type": "describe", "objects": [],
                             "speech": "还没有画面。", "speech_parts": []})
    image = decode_jpeg(LAST["jpeg"])
    if image is None:
        return JSONResponse({"type": "describe", "objects": [],
                             "speech": "画面解码失败。", "speech_parts": []})
    return await asyncio.to_thread(pipeline.describe, image)


@app.get("/")
def debug_page():
    return FileResponse(STATIC_DIR / "debug.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "detector": pipeline.detector is not None,
        "depth": pipeline.depth is not None,
        "provider": pipeline.depth.provider if pipeline.depth else None,
        "fps": pipeline.fps,
        "frames": pipeline.frame_idx,
        "errors": pipeline.errors,
        "blind_path": getattr(pipeline, "_blind_info", {}),
        "road_hazards": getattr(pipeline, "hazards", None) is not None,
        "config": settings.to_dict(),
    }


@app.get("/api/config")
def get_config():
    return settings.to_dict()


@app.post("/api/config")
async def set_config(request: Request):
    body = await request.json()
    for key in ("camera_height", "pitch_deg", "hfov_deg", "near_high",
                "near_mid", "enable_step_detect", "enable_paving",
                "speak_max_objects"):
        if key in body:
            setattr(settings, key, body[key])
    return settings.to_dict()


@app.post("/api/frame")
async def single_frame(request: Request):
    body = await request.body()
    image = decode_jpeg(body)
    if image is None:
        return JSONResponse({"error": "无法解码图片，请确认是 JPEG"}, status_code=400)
    try:
        rotation = int(request.query_params.get("rotation", -1))
    except ValueError:
        rotation = -1
    try:
        pitch = float(request.query_params.get("pitch", ""))
    except ValueError:
        pitch = None
    result = await asyncio.to_thread(
        pipeline.process, image, None if rotation < 0 else rotation, pitch
    )
    LAST.update({"jpeg": _store_jpeg(image, result), "result": result,
                 "ts": result["ts"]})
    return result


def _store_jpeg(image, result):
    """存一份"模型实际看到的"画面，方便远程排查是不是方向不对。"""
    rot = (result.get("frame") or {}).get("rotation", 0)
    if not rot:
        return cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])[1].tobytes()
    return cv2.imencode(
        ".jpg", upright(image, rot), [int(cv2.IMWRITE_JPEG_QUALITY), 80]
    )[1].tobytes()


@app.websocket("/ws/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    # -1 表示“客户端还没说方向”，交给服务端自己判断；
    # 老版本 App 不上报，若默认成 0 就会把躺着的画面当成正的，什么都认不出
    rotation = -1
    # 手机陀螺仪测到的俯角，客户端变了才发；None 表示没上报
    live_pitch = None
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("text"):
                # 文本消息用于改参数：{"type":"config","camera_height":1.6}
                import json

                try:
                    payload = json.loads(message["text"])
                except ValueError:
                    continue
                if payload.get("type") == "ask":
                    # 云端细看：本地认不出时才走到这里
                    await ws.send_json(await asyncio.to_thread(
                        _cloud_answer, payload.get("question", "这是什么")
                    ))
                    continue

                if payload.get("type") == "describe":
                    jpeg = LAST.get("jpeg")
                    image = decode_jpeg(jpeg) if jpeg else None
                    if image is None:
                        await ws.send_json({"type": "describe", "objects": [],
                                            "speech": "还没有画面。", "speech_parts": []})
                    else:
                        await ws.send_json(
                            await asyncio.to_thread(pipeline.describe, image)
                        )
                    continue

                if payload.get("type") == "config":
                    if "rotation" in payload:
                        try:
                            rotation = int(payload["rotation"]) % 360
                        except (TypeError, ValueError):
                            rotation = 0
                    if "pitch" in payload:
                        try:
                            live_pitch = max(-45.0, min(60.0, float(payload["pitch"])))
                        except (TypeError, ValueError):
                            live_pitch = None
                    for key, value in payload.items():
                        if key not in ("type", "rotation", "pitch") and hasattr(settings, key):
                            setattr(settings, key, value)
                    await ws.send_json(
                        {"type": "config", "rotation": rotation,
                         "config": settings.to_dict()}
                    )
                continue

            data = message.get("bytes")
            if not data:
                continue
            image = decode_jpeg(data)
            if image is None:
                await ws.send_json({"type": "error", "message": "无法解码图片"})
                continue

            try:
                result = await asyncio.to_thread(
                    pipeline.process, image, None if rotation < 0 else rotation, live_pitch
                )
            except Exception as exc:
                # 单帧算错不能让整条连接掉线：手机端一断线就什么都听不到，
                # 重连虽然会自动做，但那几秒盲人是没有提示的
                pipeline.errors.append(f"处理失败: {exc}")
                del pipeline.errors[:-10]
                await ws.send_json({"type": "error", "message": "这一帧没算出来"})
                continue
            LAST.update({"jpeg": _store_jpeg(image, result), "result": result,
                         "ts": result["ts"]})
            await ws.send_json(result)
    except WebSocketDisconnect:
        return