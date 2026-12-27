package com.guidevision.perception

import android.content.Context
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.roundToInt
import kotlin.math.tan

/**
 * 手机本地的感知流程：检测 → 方位 → 距离 → 挑重点 → 拼成一句话。
 *
 * 这里不跑深度模型（手机太慢），距离有两条路：
 *   1) 有真实尺寸的桌面小件：fx × 真实宽度 ÷ 成像宽度
 *   2) 踩在地上的大件：框底行 → 俯角 → 地面距离（相机高度按手持 1.45 米算）
 * 两条都有时取更近的，宁可报近一点也别漏。
 *
 * 输出的 JSON 和服务端 /api/frame 结构一致，界面和播报可以直接复用。
 */
class LocalPerception(context: Context) {

    companion object {
        const val CAMERA_HEIGHT = 1.45f
        const val HFOV_DEG = 66f
        const val MAX_DISTANCE = 15f
        const val NEAR_HIGH = 1.2f
        const val NEAR_MID = 3.0f
        /** 一句话最多说几件事。三件是"听得完、记得住"的上限，再多就会挤掉下一句 */
        const val SPEAK_MAX_OBJECTS = 3
        /** 手机上的距离是估算的，超过这个数误差太大，只念"有"，不念几米 */
        const val SPEAK_MAX_DISTANCE = 8.0

        // 只开口说"真的可能撞上"的东西：远处的人、侧面马路上的车、画面下方自己的鞋都不念
        val VEHICLES = setOf("car", "bus", "truck", "motorcycle", "bicycle", "train")
        const val SPEAK_MAX_DIST = 6.0      // 普通障碍超过这个距离不念
        const val PERSON_MAX_DIST = 5.0     // 远处的人不碍事
        const val VEHICLE_MAX_DIST = 6.0    // 车要近了才说
        const val VEHICLE_MAX_ANGLE = 30.0  // 侧面的车不报（人在人行道时车都在侧面）
        val RISK_ORDER = mapOf("none" to 0, "low" to 1, "mid" to 2, "high" to 3)
        val CN_NUM = arrayOf(
            "", "一", "两", "三", "四", "五", "六", "七", "八",
            "九", "十", "十一", "十二", "十三", "十四", "十五",
        )
    }

    private val detector = LocalDetector(context)
    /** 井盖由单独的小模型补充；车辆标签参与训练以减少车轮误检，但播报仍走主检测器 */
    private val hazards = LocalDetector(
        context,
        assetName = "models/road_hazards.onnx",
        classNames = arrayOf(
            "manhole_cover", "garbage", "car", "bicycle", "motorcycle", "bus", "truck",
        ),
        allowed = setOf("manhole_cover"),
        zhNames = mapOf("manhole_cover" to "井盖"),
    )
    private var hazardDets: List<LocalDetector.Det> = emptyList()
    private var hazardTick = 0
    /** 盲道分割：小模型，隔几帧跑一次，没有障碍时用来指路 */
    private val blind = LocalBlindPath(context)
    private var blindGuide: LocalBlindPath.Guide? = null
    private var blindTick = 0

    /** 最近一帧，问“这是什么”时直接拿它再算一次，不用等下一帧 */
    private var lastFrame: Bitmap? = null
    private var lastRotation = 0

    private var lastTs = 0L
    private var fps = 0.0
    private var frameIdx = 0
    /** 连续两帧都认出来才算数，压掉手划过镜头、反光这类一闪而过的误检 */
    private var seen = HashMap<String, Int>()
    /** 上一帧有没有障碍：一路通畅时不再反复念"没有障碍" */
    private var hadObstacle = false
    /** 连续多少帧没有可播障碍。抖一下不算"通畅"，否则会反复播"前方暂时没有障碍" */
    private var emptyStreak = 0
    /** 盲道方向最近几次的结果，取多数：手一抖就"直行↔向左靠"来回播是最吵的来源 */
    private val blindHistory = ArrayDeque<String?>()
    private var blindStable: String? = null

    val loadMs: Long get() = detector.loadMs + hazards.loadMs

    @Synchronized
    fun process(src: Bitmap, rotationDeg: Int = 0): JSONObject {
        val started = System.currentTimeMillis()
        val now = started
        if (lastTs > 0) {
            val dt = (now - lastTs) / 1000.0
            if (dt > 1e-4) {
                val inst = 1.0 / dt
                fps = if (fps == 0.0) inst else fps * 0.8 + inst * 0.2
            }
        }
        lastTs = now
        frameIdx++
        lastFrame = src
        lastRotation = rotationDeg

        val rot = ((rotationDeg % 360) + 360) % 360
        val w = if (rot == 90 || rot == 270) src.height else src.width
        val h = if (rot == 90 || rot == 270) src.width else src.height
        // 井盖模型隔帧跑，结果在两次推理之间复用；主检测器仍然每帧跑
        if (hazardTick++ % 3 == 0) hazardDets = hazards.detect(src, rot, conf = 0.30f)
        val dets = detector.detect(src, rot) + hazardDets
        val obstacles = buildObstacles(dets, w, h)
        // 盲道不用每帧看：分割比检测贵，隔三帧跑一次足够指路
        if (blind.available) {
            blindTick++
            if (blindTick % 3 == 1) {
                blindGuide = blind.analyze(src, rot)
                // 最近五次结果取多数，同一方向连续出现三次才认，避免边界上左右横跳
                blindHistory.addLast(blind.guidanceOf(blindGuide))
                while (blindHistory.size > 5) blindHistory.removeFirst()
                val top = blindHistory.groupingBy { it }.eachCount().maxByOrNull { it.value }
                if (top != null && top.value >= 3) blindStable = top.key
            }
        }
        val speakable = speechView(obstacles, w, h)
        val speech = buildSpeech(speakable).toMutableMap()

        // 一路通畅就闭嘴；而且"通畅"要连续几帧都成立才算，画面抖一下不算
        emptyStreak = if (speakable.isEmpty()) emptyStreak + 1 else 0
        val text = speech["text"] as String
        if (text == "前方暂时没有障碍。") {
            // 还在抖（没稳定），或者本来就一直通畅，都不念
            if (emptyStreak < 4 || !hadObstacle) {
                speech["text"] = ""
                speech["tokens"] = emptyList<String>()
            }
        }
        hadObstacle = speakable.isNotEmpty() || (hadObstacle && emptyStreak < 4)

        val level = speakable.maxByOrNull { RISK_ORDER[it.optString("risk")] ?: 0 }
            ?.optString("risk") ?: "none"
        val pattern = when (level) {
            "high" -> "urgent"
            "mid" -> "notice"
            else -> "none"
        }

        return JSONObject().apply {
            put("type", "perception")
            put("ts", System.currentTimeMillis() / 1000.0)
            put("local", true)
            put("frame", JSONObject().put("w", w).put("h", h).put("idx", frameIdx))
            put("fps", (fps * 10).roundToInt() / 10.0)
            put("latency_ms", System.currentTimeMillis() - started)
            put(
                "obstacles",
                JSONArray().also { arr -> obstacles.forEach { arr.put(it) } }
            )
            put("alert", JSONObject().put("level", level).put("pattern", pattern))
            put(
                "blind_path",
                JSONObject().put("found", blindGuide?.found ?: false)
                    .put("offset", (blindGuide?.offset ?: 0f).toDouble())
                    .put("turn", (blindGuide?.turn ?: 0f).toDouble())
                    .put("ratio", ((blindGuide?.maskRatio ?: 0f) * 1000).roundToInt() / 1000.0)
            )
            put("speech", speech["text"])
            put(
                "speech_parts",
                JSONArray().also { arr -> (speech["tokens"] as List<*>).forEach { arr.put(it) } }
            )
        }
    }

    /**
     * “这是什么”：用更低的门槛再跑一次，只报最可能的一两样。
     * 手机上认不出眼镜、门这类东西，认不出就直说，不瞎猜。
     */
    @Synchronized
    fun describe(): JSONObject {
        val started = System.currentTimeMillis()
        val frame = lastFrame
        val empty = JSONObject()
            .put("type", "describe")
            .put("objects", JSONArray())
            .put("speech", "没看清前面的东西。")
            .put("speech_parts", JSONArray().put("没看清前面的东西"))
        if (frame == null) return empty

        val w = if (lastRotation == 90 || lastRotation == 270) frame.height else frame.width
        val fx = fx(w)
        val objects = JSONArray()
        val tokens = ArrayList<String>()
        val used = HashSet<String>()
        val found = detector.detect(frame, lastRotation, conf = 0.30f) +
            hazards.detect(frame, lastRotation, conf = 0.25f)
        for (det in found.sortedByDescending { it.conf }) {
            if (det.zh in used) continue
            used.add(det.zh)
            val side = sideOf(det.bbox, w, fx)
            objects.put(JSONObject().put("zh", det.zh).put("conf", det.conf).put("side", side))
            tokens.add(side)
            tokens.add("有")
            tokens.add(det.zh)
            if (objects.length() >= 2) break
        }

        if (objects.length() == 0) return empty
        return JSONObject()
            .put("type", "describe")
            .put("objects", objects)
            .put("speech", tokens.joinToString("") + "。")
            .put("speech_parts", JSONArray().also { arr -> tokens.forEach { arr.put(it) } })
            .put("latency_ms", System.currentTimeMillis() - started)
    }

    // ---------- 内部 ----------

    private fun fx(width: Int): Float =
        (width / (2.0 * tan(Math.toRadians(HFOV_DEG / 2.0)))).toFloat()

    private fun sideOf(bbox: FloatArray, w: Int, fx: Float): String {
        val cx = (bbox[0] + bbox[2]) / 2f
        val angle = Math.toDegrees(atan2((cx - w / 2f).toDouble(), fx.toDouble()))
        return when {
            abs(angle) < 12 -> "正前方"
            angle <= -35 -> "左侧"
            angle < -12 -> "左前方"
            angle >= 35 -> "右侧"
            else -> "右前方"
        }
    }

    private fun angleOf(bbox: FloatArray, w: Int, fx: Float): Float {
        val cx = (bbox[0] + bbox[2]) / 2f
        return Math.toDegrees(atan2((cx - w / 2f).toDouble(), fx.toDouble())).toFloat()
    }

    /** 画面行号 → 地面距离（米）。接近地平线时返回 null */
    private fun distanceFromRow(y: Float, fy: Float, cy: Float): Float? {
        // 像素相对光轴的俯角 + 相机光轴本身的俯角 = 视线打到地面的真实角度。
        // 少了后面这一项，低头看路时算出来的距离会成倍偏大。
        val thetaPx = atan2(y - cy, fy)
        val theta = thetaPx + Math.toRadians(pitchDeg.toDouble()).toFloat()
        if (theta <= Math.toRadians(1.5)) return null
        val d = CAMERA_HEIGHT / tan(theta.toDouble())
        if (d <= 0 || d > 200) return null
        return d.toFloat()
    }

    /** 相机光轴俯角，由 [TiltSensor] 每帧更新 */
    private var pitchDeg: Float = 0f

    fun setPitch(deg: Float) {
        pitchDeg = deg.coerceIn(-45f, 60f)
    }

    /**
     * 播报用的子集：远处的人、侧面的车、自己的鞋都不念。
     * 界面上的框照常画（调试要看），只是不朗读。
     * obstacles 已按距离从近到远排好，所以第一辆车就是最近的一辆。
     */
    private fun speechView(obstacles: List<JSONObject>, w: Int, h: Int): List<JSONObject> {
        val out = ArrayList<JSONObject>()
        var vehicleTaken = false
        for (o in obstacles) {
            // 3 米外、侧面的低风险物体不念：走路时一路念个不停比漏报更让人烦躁
            if (o.optString("risk") == "low") continue
            val label = o.optString("label")
            val d = if (o.isNull("distance")) null else o.optDouble("distance")
            val angle = abs(o.optDouble("angle", 0.0))
            val box = o.optJSONArray("bbox") ?: continue
            val x1 = box.optDouble(0).toFloat()
            val y1 = box.optDouble(1).toFloat()
            val x2 = box.optDouble(2).toFloat()
            val y2 = box.optDouble(3).toFloat()
            when {
                label == "person" -> {
                    // 画面最下方、靠边、窄长的一条"腿"，多半是用户自己的鞋
                    if (y2 / h > 0.80f && y1 / h > 0.25f &&
                        abs((x1 + x2) / 2 - w / 2f) > 0.20f * w && (x2 - x1) < 0.35f * w
                    ) continue
                    if (d != null && d > PERSON_MAX_DIST) continue
                }
                label in VEHICLES -> {
                    if (angle > VEHICLE_MAX_ANGLE) continue
                    if (d != null && d > VEHICLE_MAX_DIST) continue
                    // 算不出距离就看框底：还在画面中上部的车都很远
                    if (d == null && y2 / h < 0.72f) continue
                    if (vehicleTaken) continue  // 多辆车只念最近的一辆
                    vehicleTaken = true
                }
                else -> {
                    if (d != null && d > SPEAK_MAX_DIST) continue
                }
            }
            out.add(o)
        }
        return out
    }

    private fun buildObstacles(dets: List<LocalDetector.Det>, w: Int, h: Int): List<JSONObject> {
        val fx = fx(w)
        val fy = fx
        val cx = w / 2f
        val cy = h / 2f
        val out = ArrayList<Pair<JSONObject, Float>>(dets.size)

        for (det in dets) {
            // 手机上认不出红绿灯的颜色，报"前方有红绿灯"反而误导，跟服务端一样直接跳过
            if (det.label == "traffic light" || det.label == "stop sign") continue
            val x1 = det.bbox[0]
            val y1 = det.bbox[1]
            val x2 = det.bbox[2]
            val y2 = det.bbox[3]
            val angle = angleOf(det.bbox, w, fx)

            var distance: Float? = null
            if (det.label in LocalDetector.ON_GROUND) {
                distance = distanceFromRow(y2, fy, cy)
            }
            LocalDetector.REAL_WIDTH[det.label]?.let { realW ->
                val boxW = (x2 - x1).coerceAtLeast(1f)
                if (boxW >= 8f) {
                    val sizeD = fx * realW / boxW
                    if (distance == null || sizeD < distance!!) distance = sizeD
                }
            }
            // 前两条都算不出来时才靠"占画面多大"猜；原来这条会覆盖已有的估算，
            // 一件占画面 40% 的远处大车被硬说成 1 米，是距离误报的主要来源之一
            val hRatio = (y2 - y1) / h.toFloat()
            if (distance == null) {
                distance = when {
                    hRatio > 0.45f -> 1.2f
                    hRatio > 0.25f -> 2.2f
                    else -> null
                }
            }
            if (distance != null && distance!! > MAX_DISTANCE) distance = MAX_DISTANCE

            val front = abs(angle) < 35
            val risk = when {
                distance == null -> "low"
                distance!! <= NEAR_HIGH -> if (front) "high" else "mid"
                distance!! <= NEAR_MID && front -> "mid"
                else -> "low"
            }

            val obj = JSONObject().apply {
                put("label", det.label)
                put("zh", det.zh)
                put("conf", (det.conf * 1000).roundToInt() / 1000.0)
                put(
                    "bbox",
                    JSONArray().put(x1.toDouble()).put(y1.toDouble())
                        .put(x2.toDouble()).put(y2.toDouble())
                )
                put("angle", (angle * 10).roundToInt() / 10.0)
                put("side", sideOf(det.bbox, w, fx))
                if (distance == null) put("distance", JSONObject.NULL)
                else put("distance", (distance!! * 100).roundToInt() / 100.0)
                put("risk", risk)
            }
            out.add(obj to (distance ?: 99f))
        }

        out.sortBy { it.second }
        val confirmed = confirm(out.map { it.first })
        return confirmed.take(12)
    }

    private fun confirm(items: List<JSONObject>): List<JSONObject> {
        val hits = HashMap<String, Int>()
        for (o in items) {
            val key = o.optString("zh") + "/" + o.optString("side")
            hits[key] = minOf((seen[key] ?: 0) + 1, 5)
        }
        for ((key, n) in seen) {
            if (!hits.containsKey(key) && n > 1) hits[key] = n - 1
        }
        seen = hits
        return items.filter { (hits[it.optString("zh") + "/" + it.optString("side")] ?: 0) >= 2 }
    }

    private fun fmtDistance(d: Double?): String {
        if (d == null || d == 0.0) return ""
        if (d < 0.7) return "不到一米"
        val n = d.roundToInt().coerceIn(1, 15)
        return CN_NUM[n] + "米"
    }

    /** 同类同方位合并：人堆只念一次，同一把椅子不念两遍 */
    private fun pickObjects(items: List<JSONObject>, limit: Int): List<JSONObject> {
        val picked = ArrayList<JSONObject>()
        for (o in items) {
            var dup = false
            for (k in picked) {
                if (k.optString("zh") != o.optString("zh")) continue
                if (k.optString("side") != o.optString("side")) continue
                // 同一方位的行人一律只报一次（人堆不再按距离拆成好几句）
                if (o.optString("label") == "person") {
                    dup = true
                    break
                }
                val d1 = if (k.isNull("distance")) null else k.optDouble("distance")
                val d2 = if (o.isNull("distance")) null else o.optDouble("distance")
                if (d1 == null || d2 == null || abs(d1 - d2) < 1.5) {
                    dup = true
                    break
                }
            }
            if (dup) continue
            picked.add(o)
            if (picked.size >= limit) break
        }
        return picked
    }

    /** 一句话说完最关键的信息，最多两个短句；返回整句话和拼音频用的词序列 */
    private fun buildSpeech(obstacles: List<JSONObject>): Map<String, Any> {
        val pieces = ArrayList<List<String>>()
        for (o in pickObjects(obstacles, SPEAK_MAX_OBJECTS)) {
            // 只说事实，不喊"小心"：一路都在喊反而让人麻木，
            // 用户要的是知道前面有什么，由他自己决定停还是绕
            val piece = ArrayList<String>()
            piece.add(o.optString("side"))
            val d = if (o.isNull("distance")) null else o.optDouble("distance")
            if (d != null && d > 0 && d <= SPEAK_MAX_DISTANCE) piece.add(fmtDistance(d))
            piece.add("有")
            piece.add(o.optString("zh"))
            pieces.add(piece)
        }

        if (pieces.isEmpty()) {
            // 前方没东西可报时，退一步告诉盲人盲道在哪、要不要靠。
            // 用多数表决后的结果，不然"直行"和"向左靠"会随手的抖动来回念
            blindStable?.let { guide ->
                return mapOf("text" to "$guide。", "tokens" to listOf(guide))
            }
            return mapOf("text" to "前方暂时没有障碍。", "tokens" to listOf("前方暂时没有障碍"))
        }
        val used = pieces.take(SPEAK_MAX_OBJECTS)
        return mapOf(
            "text" to used.joinToString("，") { it.joinToString("") } + "。",
            "tokens" to used.flatten(),
        )
    }

    /** 给云端用的最近一帧：转成和眼睛看到的方向一致，免得横着喂进去认不准 */
    @Synchronized
    fun snapshotForCloud(): Bitmap? {
        val frame = lastFrame ?: return null
        val rot = ((lastRotation % 360) + 360) % 360
        if (rot == 0) return frame
        val m = android.graphics.Matrix()
        m.postRotate(rot.toFloat())
        return Bitmap.createBitmap(frame, 0, 0, frame.width, frame.height, m, true)
    }

    fun close() {
        detector.close()
        hazards.close()
        blind.close()
    }
}
