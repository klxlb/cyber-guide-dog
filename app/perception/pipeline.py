"""把检测、测距、地面、红绿灯、盲道合成一条结构化结果 + 一句播报。"""
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..config import Settings
from . import geometry as geo
from . import traffic as traf
from .blindpath import BlindNavigator, BlindPathGuide
from .detector import REAL_WIDTH, Detector
from .depth import DepthEstimator
from .filters import MajorityFilter
from .scene import SceneClassifier
from .world import WorldSpotter

CN_NUM = {
    1: "一", 2: "两", 3: "三", 4: "四", 5: "五", 6: "六",
    7: "七", 8: "八", 9: "九", 10: "十", 11: "十一", 12: "十二",
}
RISK_ORDER = {"none": 0, "low": 1, "mid": 2, "high": 3}


# 只开口说"真的可能撞上"的东西。十米外的行人、侧面马路上的车、画面下方自己的鞋，
# 全念出来只会把人吵得不敢走。
VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle", "train"}
SPEAK_MAX_DIST = 6.0       # 普通障碍超过这个距离不念
PERSON_MAX_DIST = 5.0      # 远处的人不碍事
VEHICLE_MAX_DIST = 6.0     # 车要近了才说
VEHICLE_MAX_ANGLE = 30.0   # 侧面马路上的车不报（人在人行道时车都在侧面）


def fmt_distance(d) -> str:
    if d is None:
        return ""
    if d < 0.7:
        return "不到一米"
    n = max(1, int(round(d)))
    return f"{CN_NUM.get(n, str(n))}米"


def risk_of(distance, angle: float, near_high: float, near_mid: float) -> str:
    if distance is None:
        return "low"
    front = abs(angle) < 35
    if distance <= near_high:
        return "high" if front else "mid"
    if distance <= near_mid and front:
        return "mid"
    return "low"


def rotate_frame(bgr: np.ndarray, deg: int) -> np.ndarray:
    import cv2

    if not deg:
        return bgr
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


class PerceptionPipeline:
    def __init__(self, settings: Settings):
        self.s = settings
        self.detector = None
        self.depth = None
        self.hazards = None
        self._hazard_dets: list[dict] = []
        self._hazard_tick = 0
        self.errors: list[str] = []

        try:
            self.detector = Detector(
                settings.det_model, settings.det_imgsz, settings.det_conf
            )
        except Exception as exc:  # 模型缺失时服务仍可运行，只是没有检测结果
            self.errors.append(f"检测模型加载失败: {exc}")

        try:
            self.depth = DepthEstimator(
                settings.depth_model, (settings.depth_w, settings.depth_h)
            )
        except Exception as exc:
            self.errors.append(f"深度模型加载失败: {exc}")

        self.frame_idx = 0
        self.last_ts = 0.0
        self.fps = 0.0
        # 画面方向：None 表示还没判断过；锁定后按度数记住，定期重新确认
        self.rotation_lock: int | None = None
        self.rotation_at = 0
        self._cur_deg = 0
        self._last_probe = 0.0
        self._last_fullscan = 0.0
        self._last_hint: int | None = None
        self._hint_bad = 0
        self._empty_streak = 0
        self._seen: dict[tuple, int] = {}
        # 上一帧有没有障碍：一路通畅时不再反复念"没有障碍"
        self._had_obstacle = False
        self._last_hint_speech = ""
        self._last_hint_at = 0.0
        # 红绿灯颜色按 8 帧多数表决，避免一阵反光就从红灯跳成黄灯
        self._light_votes = MajorityFilter(8)
        # 盲道分割：单独线程降频跑（CPU 上约 700ms），不拖慢检测环路
        self.blindpath = None
        self._blind_info: dict = {"found": False}
        self._blind_at = 0.0
        self._blind_running = False
        self.nav = BlindNavigator()
        # 客户端实测俯角；None 表示没上报，退回配置里的固定值
        self.live_pitch: float | None = None
        # 开放词汇模型很重，第一次说“这是什么”时才加载
        self.spotter = WorldSpotter(
            settings.world_model, settings.world_conf, settings.world_imgsz
        )
        # 手里举着东西问“这是什么”时，再用 CLIP 判一次那一大块是什么
        self.classifier = SceneClassifier(settings.scene_conf)
        # 检测（CPU）和深度（显卡）互不相干，两路同时跑，单帧能省下二十多毫秒
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gv")

        # 盲道分割是可选的：模型文件在就启用，不在就只保留原来的颜色粗判
        try:
            from ..config import MODELS_DIR

            seg = MODELS_DIR / "yolo-seg.pt"
            if seg.exists():
                self.blindpath = BlindPathGuide(str(seg))
                print("盲道分割已启用:", seg, flush=True)
        except Exception as exc:
            print("盲道分割未启用:", exc, flush=True)
            self.blindpath = None

        try:
            from ..config import MODELS_DIR

            hazard = MODELS_DIR / "road_hazards.pt"
            if hazard.exists():
                self.hazards = Detector(str(hazard), imgsz=512, conf=0.30)
                print("井盖识别已启用:", hazard, flush=True)
        except Exception as exc:
            print("井盖识别未启用:", exc, flush=True)
            self.hazards = None

    # ---------- 盲道 ----------

    def _maybe_update_blindpath(self, bgr):
        """分割在 CPU 上要 700ms 左右，绝不能在检测环路里同步跑。

        单独开线程、800ms 一次，结果缓存下来慢慢用；盲道方向本来也不需要每帧更新。
        """
        if self.blindpath is None or self._blind_running:
            return
        now = time.time()
        if now - self._blind_at < 0.8:
            return
        self._blind_at = now
        self._blind_running = True
        frame = bgr.copy()

        def job():
            try:
                self._blind_info = self.blindpath.analyze(frame)
            except Exception:
                pass
            finally:
                self._blind_running = False

        import threading

        threading.Thread(target=job, daemon=True).start()

    def _blind_speech(self, light: dict | None = None) -> str:
        # 状态迁移和节流都在 BlindNavigator 里，这里只负责把当前灯色递过去
        return self.nav.update(self._blind_info, light)


    # ---------- 对外入口 ----------

    def process(self, bgr: np.ndarray, rotation_hint: int | None = None,
                pitch_deg: float | None = None) -> dict:
        # 手机把陀螺仪测到的俯角一起发过来：相机是平视还是低头，距离差一倍
        if pitch_deg is not None:
            self.live_pitch = max(-45.0, min(60.0, float(pitch_deg)))
        started = time.time()
        now = time.time()
        if self.last_ts:
            dt = now - self.last_ts
            if dt > 1e-4:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else self.fps * 0.8 + inst * 0.2
        self.last_ts = now
        self.frame_idx += 1

        src = bgr
        if rotation_hint != self._last_hint:
            # 客户端换了方向就重新相信它一次
            self._last_hint = rotation_hint
            self._hint_bad = 0
        # 上报的方向连续几帧什么都认不出，说明这个手机的旋转角是错的，别再盲信
        hint = rotation_hint if self._hint_bad <= 3 else None

        bgr, dets = self._upright(src, hint)
        self._maybe_update_blindpath(bgr)
        dets, disp = self._detect_and_depth(bgr, dets)
        if rotation_hint is not None and hint is not None:
            self._hint_bad = 0 if dets else self._hint_bad + 1

        # 手机上报的角度不一定对（有的机型一直报 0，画面其实是躺着的），
        # 一个东西都认不出来时换几个方向试试
        if not dets:
            alt = self._probe_orientation(src, self._cur_deg)
            if alt is not None:
                bgr, dets, disp = alt

        h, w = bgr.shape[:2]
        s = self.s
        fx, fy, cx, cy = geo.intrinsics(w, h, s.hfov_deg)

        k = (
            geo.estimate_depth_scale(disp, fy, cy, s.camera_height, s.pitch_deg)
            if disp is not None
            else None
        )

        obstacles = self._build_obstacles(dets, disp, k, fx, fy, cx, cy, h, w)

        sectors = (
            geo.sector_free_space(
                disp, k, s.max_distance, fy, cy, s.camera_height, s.pitch_deg
            )
            if disp is not None
            else []
        )
        sectors = self._apply_obstacles(sectors, obstacles)
        suggest = geo.suggest_side(sectors) if sectors else "正前方"

        breaks = (
            geo.detect_ground_breaks(disp, k, s.max_distance, fx)
            if (disp is not None and s.enable_step_detect)
            else []
        )

        light = self._traffic_light(bgr, dets, disp, k, fx, cx)
        if light.get("detected"):
            self._light_votes.push(light.get("color") or "unknown")
            voted = self._light_votes.majority()
            if voted in ("red", "green", "yellow"):
                light["color"] = voted
        paving = traf.detect_tactile_paving(bgr) if s.enable_paving else None

        speakable = self._speech_view(obstacles, w, h)
        alert = self._alert_level(speakable, breaks, light)
        speech, speech_tokens = self._build_speech(
            speakable, breaks, light, paving, suggest
        )

        # 没有实际障碍时只在"刚刚还有、现在通了"时报一次；
        # 盲道、方向建议这类提示 15 秒最多一句（方向变了也不算新内容，否则走一路念一路）。
        # 红灯不受此限，那是要停下来的信号。
        has_real = (bool(speakable) or bool(breaks)
                    or bool(light and light.get("color") == "red"))
        now_t = time.time()
        if has_real:
            self._had_obstacle = True
        else:
            if speech == "前方暂时没有障碍。":
                if not self._had_obstacle:
                    speech, speech_tokens = "", []
            elif speech:
                # 盲道引导是行走时要持续修正的信息，4 秒一句；
                # 其余提示（更空、地上有盲道）15 秒一句就够了
                is_blind = speech.startswith("盲道") or speech.startswith("沿盲道")
                gap = 4.0 if is_blind else 15.0
                if now_t - self._last_hint_at < gap:
                    speech, speech_tokens = "", []
                else:
                    self._last_hint_at = now_t
            self._had_obstacle = False

        return {
            "type": "perception",
            "ts": round(now, 3),
            "frame": {"w": w, "h": h, "idx": self.frame_idx,
                      "rotation": self.rotation_lock or 0},
            "fps": round(self.fps, 1),
            "latency_ms": int((time.time() - started) * 1000),
            "camera": {
                "height": s.camera_height,
                "pitch": s.pitch_deg,
                "hfov": s.hfov_deg,
            },
            "obstacles": obstacles,
            "blind_path": self._blind_info,
            "free_space": {
                "sectors": sectors,
                "suggest": suggest,
                "front_clear": next(
                    (x["clear"] for x in sectors if x["side"] == "正前"), None
                ),
            },
            "ground_risk": {"breaks": breaks},
            "traffic_light": light,
            "tactile_paving": paving,
            "alert": alert,
            "speech": speech,
            "speech_parts": speech_tokens,
            "errors": self.errors,
        }

    # ---------- 内部 ----------

    def _detect_and_depth(self, bgr, dets=None):
        """检测和深度同时跑，谁先算完都不等对方。"""
        det_future = self.pool.submit(self.detector.detect, bgr) if self.detector else None
        depth_future = self.pool.submit(self.depth.infer, bgr) if self.depth else None
        if det_future is not None:
            dets = det_future.result()
        if self.hazards is not None:
            # 井盖不用每帧重算；车辆仍由主检测器负责，避免两个模型重复报同一辆车
            if self._hazard_tick % 2 == 0:
                self._hazard_dets = [
                    d for d in self.hazards.detect(bgr) if d["label"] == "manhole_cover"
                ]
            self._hazard_tick += 1
            dets = (dets or []) + self._hazard_dets
        self._empty_streak = 0 if dets else self._empty_streak + 1
        disp = depth_future.result() if depth_future else None
        return (dets or []), disp

    def _upright(self, bgr, rotation_hint: int | None = None):
        """把画面转到正立。

        手机能上报传感器的旋转角时直接用它，这是最准的；
        老客户端不上报时才用“哪个角度认出最多东西”来自行判断。
        """
        if self.detector is None:
            self._cur_deg = 0
            return bgr, []

        if rotation_hint is not None:
            deg = int(rotation_hint) % 360
            if deg % 90 == 0:
                self.rotation_lock = deg
                self.rotation_at = self.frame_idx
                self._cur_deg = deg
                return rotate_frame(bgr, deg), []

        if self.rotation_lock is not None and (self.frame_idx - self.rotation_at) < 300:
            # 锁定的角度连续几十帧什么都认不出时，才重新试探一次
            if self._empty_streak < 20:
                self._cur_deg = self.rotation_lock
                return rotate_frame(bgr, self.rotation_lock), []

        # 整帧四处扫描很贵，最多两秒一次
        if self.rotation_lock is not None and time.time() - self._last_fullscan < 2.0:
            self._cur_deg = self.rotation_lock
            return rotate_frame(bgr, self.rotation_lock), []
        self._last_fullscan = time.time()

        best_deg, best_dets, best_img = 0, [], bgr
        best_key = (-1, -1.0)
        for deg in (0, 90, 270, 180):
            img = rotate_frame(bgr, deg)
            dets = self.detector.detect(img)
            # 正立与倒立常常都能认出东西，同分时偏向竖持手机最常见的 90 度
            key = (len(dets), sum(d["conf"] for d in dets) + (0.05 if deg == 90 else 0.0))
            if key > best_key:
                best_deg, best_dets, best_img, best_key = deg, dets, img, key

        self.rotation_lock = best_deg
        self.rotation_at = self.frame_idx
        self._cur_deg = best_deg
        return best_img, best_dets

    def _probe_orientation(self, src, cur_deg: int):
        """上报的角度一个东西都认不出时，把其余方向试一遍。

        只在“真的什么都看不到”时触发，而且缩小一半跑，最多每两秒一次，
        所以平时不影响帧率；找对了就把角度锁住，后面直接按这个角度转。
        """
        now = time.time()
        if now - self._last_probe < 2.0:
            return None
        self._last_probe = now

        best_deg, best_conf, best_count = None, 0.0, 0
        for deg in (0, 90, 270, 180):
            if deg == cur_deg:
                continue
            img = rotate_frame(src, deg)
            h, w = img.shape[:2]
            probe = cv2.resize(img, (w // 2, h // 2)) if max(h, w) > 480 else img
            dets = self.detector.detect(probe)
            if not dets:
                continue
            # 正立和倒立两种角度常常都能认出来，这种情况下优先按竖持手机最常见的 90 度
            conf = max(d["conf"] for d in dets) + (0.03 if deg == 90 else 0.0)
            if conf > best_conf:
                best_deg, best_conf, best_count = deg, conf, len(dets)

        if best_deg is None or best_conf < 0.45:
            return None

        img = rotate_frame(src, best_deg)
        self.rotation_lock = best_deg
        self.rotation_at = self.frame_idx
        self._cur_deg = best_deg
        dets = self.detector.detect(img)
        disp = self.depth.infer(img) if self.depth else None
        return img, dets, disp

    def describe(self, bgr: np.ndarray) -> dict:
        """“这是什么”：对当前这一帧跑一次开放词汇模型，报前方具体是什么。

        传进来的必须是已经转正的画面（服务端缓存的就是转正后的帧），
        这里不能再转一次，否则竖着拿手机时会正好差 90 度，什么都认不出来。
        不占用主循环，只有用户问了才跑，所以慢一点也没关系。
        """
        started = time.time()
        img = bgr
        h, w = img.shape[:2]
        fx = geo.intrinsics(w, h, self.s.hfov_deg)[0]
        try:
            items = self.spotter.spot(img)
        except Exception as exc:
            return {
                "type": "describe", "objects": [], "error": str(exc),
                "speech": "细看功能暂时用不了。", "speech_parts": [],
            }

        # 画面下半部分有一大块“人”，多半是用户举着东西的手：
        # 这时用 CLIP 判一下手里那块到底是什么，眼镜这类细东西全靠它
        held = None
        if any(o["zh"] == "人" and o["area_ratio"] >= 0.08 for o in items):
            try:
                cand = self.classifier.classify(img)
            except Exception:
                cand = []
            if cand and cand[0]["zh"] != "人" and cand[0]["prob"] >= self.classifier.min_prob:
                held = cand[0]

        objects: list[dict] = []
        if held is not None:
            # 用户问的就是手里的东西，别的（桌上的电脑）先不念，免得混淆
            objects.append({"zh": held["zh"], "conf": held["prob"], "side": "正前方"})
        else:
            seen = set()
            for item in items:
                angle = geo.bearing_angle(item["cx_ratio"] * w, w / 2.0, fx)
                side = geo.bearing_label(angle)
                key = (item["zh"], side)
                if key in seen:  # 同类同方位只报一次
                    continue
                seen.add(key)
                objects.append({"zh": item["zh"], "conf": item["conf"], "side": side})
                if len(objects) >= 2:
                    break

        if not objects:
            return {
                "type": "describe", "objects": [],
                "speech": "没看清前面的东西。",
                "speech_parts": ["没看清前面的东西"],
                "latency_ms": int((time.time() - started) * 1000),
            }

        pieces = [[o["side"], "有", o["zh"]] for o in objects]
        return {
            "type": "describe",
            "objects": objects,
            "speech": "，".join("".join(p) for p in pieces) + "。",
            "speech_parts": [t for p in pieces for t in p],
            "latency_ms": int((time.time() - started) * 1000),
        }

    def _speech_view(self, obstacles, w, h):
        """播报用的子集：远处的人、侧面的车、自己的鞋都不念。

        界面上的框照常画（调试要看），只是不朗读。
        obstacles 已按距离从近到远排好，所以第一辆车就是最近的一辆。
        """
        out = []
        vehicle_taken = False
        for o in obstacles:
            # 3 米外、侧面的低风险物体不念：走路时一路念个不停比漏报更让人烦躁
            if o.get("risk") == "low":
                continue
            label = o.get("label")
            d = o.get("distance")
            angle = abs(o.get("angle") or 0)
            x1, y1, x2, y2 = o["bbox"]
            if label == "person":
                # 画面最下方、靠边、窄长的一条"腿"，多半是用户自己的鞋
                if (y2 / h > 0.80 and y1 / h > 0.25
                        and abs((x1 + x2) / 2 - w / 2) > 0.20 * w
                        and (x2 - x1) < 0.35 * w):
                    continue
                if d is not None and d > PERSON_MAX_DIST:
                    continue
            elif label in VEHICLES:
                if angle > VEHICLE_MAX_ANGLE:
                    continue  # 侧面的车：人在人行道时它不构成威胁
                if d is not None and d > VEHICLE_MAX_DIST:
                    continue
                if d is None and y2 / h < 0.72:
                    continue  # 算不出距离就看框底：还在画面中上部的车都很远
                if vehicle_taken:
                    continue  # 多辆车只念最近的一辆
                vehicle_taken = True
            else:
                if d is not None and d > SPEAK_MAX_DIST:
                    continue
            out.append(o)
        return out

    def _build_obstacles(self, dets, disp, k, fx, fy, cx, cy, h, w):
        out = []
        for det in dets:
            if det["label"] in ("traffic light", "stop sign"):
                continue
            x1, y1, x2, y2 = det["bbox"]
            angle = geo.bearing_angle((x1 + x2) / 2.0, cx, fx)

            distance, source = None, "none"
            geo_d = None
            if det["on_ground"]:
                geo_d = geo.distance_from_row(
                    y2, fy, cy, self.s.camera_height,
                    self.live_pitch if self.live_pitch is not None else self.s.pitch_deg,
                )
            depth_d = (
                geo.depth_distance(disp, det["bbox"], k) if disp is not None else None
            )
            # 桌面、手里的东西不在地面上，用"框底行→地面距离"会把它算得很远
            # （笔记本明明在面前却报三米多），这类只看深度
            if det["on_ground"]:
                if geo_d is not None and depth_d is not None:
                    distance, source = min(geo_d, depth_d), "both"
                elif geo_d is not None:
                    distance, source = geo_d, "geometry"
                elif depth_d is not None:
                    distance, source = depth_d, "depth"
            else:
                if depth_d is not None:
                    distance, source = depth_d, "depth"
                elif geo_d is not None:
                    distance, source = geo_d, "geometry"

            # 桌面小物件按“真实宽度 ÷ 成像宽度”反推距离：
            # 室内看不到地板时深度标定会偏大（鼠标在手边却报一米八），这条更准
            width_m = REAL_WIDTH.get(det["label"])
            if width_m:
                box_w = max(1.0, x2 - x1)
                if box_w >= 8:
                    size_d = fx * width_m / box_w
                    if distance is None or size_d < distance:
                        distance, source = size_d, "size_prior"

            # 兜底：占画面很大的东西一定在近处，深度比例失准时靠这条纠正
            box_h_ratio = (y2 - y1) / float(h)
            if box_h_ratio > 0.35 and (distance is None or distance > 1.5):
                distance, source = 1.0, "size"
            elif box_h_ratio > 0.20 and (distance is None or distance > 2.5):
                distance, source = 1.8, "size"

            if distance is not None:
                distance = min(distance, self.s.max_distance)

            out.append(
                {
                    "label": det["label"],
                    "zh": det["zh"],
                    "conf": det["conf"],
                    "bbox": [round(v, 1) for v in det["bbox"]],
                    "angle": round(angle, 1),
                    "side": geo.bearing_label(angle),
                    "distance": round(distance, 2) if distance else None,
                    "distance_src": source,
                    "risk": risk_of(distance, angle, self.s.near_high, self.s.near_mid),
                }
            )

        out.sort(key=lambda o: (o["distance"] if o["distance"] is not None else 99))
        out = self._confirm(out)
        return out[:12]

    def _confirm(self, out):
        """连续两帧都认出来才算数。

        手从镜头前划过、屏幕反光这类误检通常只闪一两帧，
        真实的桌椅人是稳定的，用这个办法压掉抖动，比单纯提高阈值可靠。
        """
        hits: dict[tuple, int] = {}
        for o in out:
            key = (o["zh"], o["side"])
            hits[key] = min(self._seen.get(key, 0) + 1, 5)
        for key, n in self._seen.items():
            if key not in hits and n > 1:
                hits[key] = n - 1  # 偶尔漏一帧不立刻清零
        self._seen = hits
        return [o for o in out if hits.get((o["zh"], o["side"]), 0) >= 2]

    def _apply_obstacles(self, sectors, obstacles):
        """把检测到的障碍算进各扇区的可通行距离。"""
        if not sectors or not obstacles:
            return sectors
        mapping = {
            "正前方": "正前",
            "左前方": "左前",
            "右前方": "右前",
            "左侧": "左侧",
            "右侧": "右侧",
        }
        for sec in sectors:
            nearest = None
            culprit = None
            for obs in obstacles:
                if mapping.get(obs["side"]) != sec["side"]:
                    continue
                if obs["distance"] is None:
                    continue
                if nearest is None or obs["distance"] < nearest:
                    nearest = obs["distance"]
                    culprit = obs["zh"]
            if nearest is not None and nearest < sec["clear"]:
                sec["clear"] = round(nearest, 2)
                sec["blocked_by"] = culprit
        return sectors

    def _traffic_light(self, bgr, dets, disp, k, fx, cx):
        for det in dets:
            if det["label"] != "traffic light":
                continue
            info = traf.light_color(bgr, det["bbox"])
            if not info:
                continue
            x1, y1, x2, y2 = det["bbox"]
            angle = geo.bearing_angle((x1 + x2) / 2.0, cx, fx)
            dist = geo.depth_distance(disp, det["bbox"], k) if disp is not None else None
            return {
                "detected": True,
                "color": info["color"],
                "ratio": info["ratio"],
                "side": geo.bearing_label(angle),
                "distance": round(min(dist, self.s.max_distance), 2) if dist else None,
            }
        return {"detected": False}

    def _alert_level(self, obstacles, breaks, light) -> dict:
        level = "none"
        for obs in obstacles:
            if RISK_ORDER[obs["risk"]] > RISK_ORDER[level]:
                level = obs["risk"]
        if any(b["distance"] <= 2.5 for b in breaks):
            level = "high"
        elif breaks and RISK_ORDER[level] < RISK_ORDER["mid"]:
            level = "mid"
        if light and light.get("color") == "red":
            level = "high"
        pattern = {"high": "urgent", "mid": "notice"}.get(level, "none")
        return {"level": level, "pattern": pattern}

    def _pick_objects(self, obstacles, limit: int) -> list[dict]:
        """同类同方位合并：人堆只念一次，同一把椅子不念两遍。"""
        picked: list[dict] = []
        for obs in obstacles:
            dup = False
            for item in picked:
                if item["zh"] != obs["zh"] or item["side"] != obs["side"]:
                    continue
                # 同一方位的行人一律只报一次（人堆不再按距离拆成好几句）
                if obs["label"] == "person":
                    dup = True
                    break
                d1, d2 = item["distance"], obs["distance"]
                if d1 is None or d2 is None or abs(d1 - d2) < 1.5:
                    dup = True
                    break
            if dup:
                continue
            picked.append(obs)
            if len(picked) >= limit:
                break
        return picked

    def _build_speech(self, obstacles, breaks, light, paving, suggest) -> tuple[str, list[str]]:
        """一句话说完最关键的信息，控制在三个短句以内。

        要实时反复播报，句子太长会一直被下一句打断，所以只留最重要的两三件事：
        地面风险 > 最近的物体 > 红绿灯 > 盲道/更空的方向。

        返回 (整句话, 词序列)。词序列用于手机端用内置音频拼出来，不依赖系统语音引擎。
        """
        pieces: list[list[str]] = []

        if breaks:
            b = breaks[0]
            pieces.append([b["side"], "地面有", b["type_zh"]])

        # 有地面风险时只留一个物体，避免一句话太长
        limit = 1 if pieces else self.s.speak_max_objects
        for obs in self._pick_objects(obstacles, limit):
            # 只说事实，不喊"小心"：一路都在喊反而让人麻木，
            # 用户要的是知道前面有什么，由他自己决定停还是绕
            piece = [obs["side"]]
            if obs["distance"]:
                piece.append(fmt_distance(obs["distance"]))
            piece += ["有", obs["zh"]]
            pieces.append(piece)

        if light and light.get("color") in ("red", "green", "yellow"):
            pieces.append([{"red": "前方红灯", "green": "前方绿灯",
                            "yellow": "前方黄灯"}[light["color"]]])

        if not pieces:
            # 路上没障碍时，盲道引导比"哪边更空"有用得多
            blind = self._blind_speech(light)
            if blind:
                pieces.append([blind])
            else:
                if paving:
                    pieces.append(["地上有盲道"])
                if suggest != "正前方":
                    pieces.append([suggest, "更空"])

        if not pieces:
            return "前方暂时没有障碍。", ["前方暂时没有障碍"]

        used = pieces[:3]
        text = "，".join("".join(p) for p in used) + "。"
        tokens = [t for p in used for t in p]
        return text, tokens
