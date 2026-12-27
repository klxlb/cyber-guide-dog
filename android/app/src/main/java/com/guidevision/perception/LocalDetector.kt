package com.guidevision.perception

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 手机上自己跑的 YOLO26n（ONNX）。
 *
 * 服务端那一套（深度模型 + YOLO-World + CLIP）手机扛不住，所以只搬这一步：
 * 看图里有什么、在哪个方向。距离用「真实宽度 ÷ 成像宽度」反推，
 * 地面上的大件再用「框底行 → 地面距离」估一次，取更近的那个。
 *
 * 输出与服务器 /api/frame 的字段保持一致，好让界面和播报直接复用。
 */
class LocalDetector(
    context: Context,
    private val inputSize: Int = INPUT_SIZE,
    private val assetName: String = "models/yolo26n.onnx",
    private val classNames: Array<String>? = null,
    private val allowed: Set<String> = ALLOWED,
    private val zhNames: Map<String, String> = ZH,
) {

    companion object {
        const val INPUT_SIZE = 416
        /** 框太小基本是误报，占画面不到 0.2% 就不报 */
        const val MIN_BOX_RATIO = 0.002f
        /** 人是最关键的类别，但小模型也最容易把手臂、袖子认成人 */
        const val PERSON_CONF = 0.55f
        const val PERSON_MIN_ASPECT = 1.0f
        const val SMALL_OBJECT_CONF = 0.5f
        const val NMS_IOU = 0.45f

        /** 只报跟走路真有关系、而且内置音频里念得出来的类别 */
        val ALLOWED = setOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
            "dog", "cat", "bench", "chair", "dining table", "couch", "toilet",
            "potted plant", "backpack", "suitcase", "umbrella", "fire hydrant",
            "tv", "laptop", "stop sign", "traffic light", "refrigerator", "sink",
            "bottle", "cup", "vase", "book", "cell phone", "keyboard", "mouse",
            "remote", "clock", "scissors", "bowl", "sports ball", "teddy bear",
        )

        val ZH = mapOf(
            "person" to "行人", "bicycle" to "自行车", "car" to "汽车",
            "motorcycle" to "摩托车", "bus" to "公交车", "truck" to "货车",
            "train" to "列车", "dog" to "狗", "cat" to "猫", "bench" to "长椅",
            "chair" to "椅子", "dining table" to "桌子", "couch" to "沙发",
            "toilet" to "马桶", "potted plant" to "花盆", "backpack" to "背包",
            "suitcase" to "行李箱", "umbrella" to "伞", "fire hydrant" to "消防栓",
            "tv" to "显示器", "laptop" to "笔记本电脑", "stop sign" to "停止标志",
            "traffic light" to "红绿灯", "refrigerator" to "冰箱", "sink" to "水槽",
            "bottle" to "瓶子", "cup" to "杯子", "vase" to "花瓶", "book" to "书",
            "cell phone" to "手机", "keyboard" to "键盘", "mouse" to "鼠标",
            "remote" to "遥控器", "clock" to "钟", "scissors" to "剪刀",
            "bowl" to "碗", "sports ball" to "球", "teddy bear" to "玩具熊",
        )

        /** 这些一般踩在地上，可以用「框底行 → 地面距离」估距离 */
        val ON_GROUND = setOf(
            "person", "bicycle", "car", "motorcycle", "bus", "truck", "train",
            "dog", "cat", "bench", "chair", "dining table", "fire hydrant",
            "potted plant", "backpack", "suitcase", "manhole_cover",
        )

        /** 桌面小物件的真实宽度（米），室内看不到地板时靠它把距离拉回来 */
        val REAL_WIDTH = mapOf(
            "bottle" to 0.065f, "cup" to 0.08f, "vase" to 0.10f, "book" to 0.18f,
            "cell phone" to 0.075f, "keyboard" to 0.44f, "mouse" to 0.10f,
            "remote" to 0.06f, "clock" to 0.20f, "scissors" to 0.09f,
            "bowl" to 0.16f, "sports ball" to 0.22f, "teddy bear" to 0.25f,
            "laptop" to 0.32f, "backpack" to 0.30f,
        )
    }

    data class Det(
        val label: String,
        val zh: String,
        val conf: Float,
        val bbox: FloatArray,
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    private val canvasBitmap: Bitmap =
        Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(canvasBitmap)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    private val pixels = IntArray(inputSize * inputSize)
    private val buffer: FloatBuffer = FloatBuffer.allocate(3 * inputSize * inputSize)

    /** 加载耗时，界面上给明眼人看一眼 */
    val loadMs: Long

    init {
        val started = System.currentTimeMillis()
        val bytes = context.assets.open(assetName).use { it.readBytes() }
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(bytes, options)
        inputName = session.inputNames.first()
        loadMs = System.currentTimeMillis() - started
    }

    /**
     * 跑一帧。返回的 bbox 是相对"转正后画面"的像素坐标。
     *
     * 旋转和缩放放在这一次绘制里一起做：不再单独生成一张转正的 Bitmap，
     * 每帧少分配、少拷贝一次整图（长时间跑省内存也省电）。
     */
    fun detect(src: Bitmap, rotationDeg: Int = 0, conf: Float = 0.5f): List<Det> {
        val sw = src.width
        val sh = src.height
        if (sw <= 0 || sh <= 0) return emptyList()

        val rot = ((rotationDeg % 360) + 360) % 360
        val uprightW = if (rot == 90 || rot == 270) sh else sw
        val uprightH = if (rot == 90 || rot == 270) sw else sh

        // letterbox：等比缩放 + 灰色补边，和 ultralytics 的训练预处理一致
        val scale = min(inputSize.toFloat() / uprightW, inputSize.toFloat() / uprightH)
        val nw = (uprightW * scale).roundToInt().coerceAtLeast(1)
        val nh = (uprightH * scale).roundToInt().coerceAtLeast(1)
        val dx = (inputSize - nw) / 2f
        val dy = (inputSize - nh) / 2f
        canvas.drawColor(Color.rgb(114, 114, 114))
        val save = canvas.save()
        canvas.translate(dx + nw / 2f, dy + nh / 2f)
        canvas.rotate(rot.toFloat())
        val bw = sw * scale
        val bh = sh * scale
        canvas.drawBitmap(src, null, RectF(-bw / 2f, -bh / 2f, bw / 2f, bh / 2f), paint)
        canvas.restoreToCount(save)
        canvasBitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        // NCHW，RGB，0~1
        val plane = inputSize * inputSize
        for (i in 0 until plane) {
            val p = pixels[i]
            buffer.put(i, ((p shr 16) and 0xFF) / 255f)
            buffer.put(plane + i, ((p shr 8) and 0xFF) / 255f)
            buffer.put(2 * plane + i, (p and 0xFF) / 255f)
        }

        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
        val tensor = OnnxTensor.createTensor(env, buffer, shape)
        var cols = 84
        val raw = tensor.use { t ->
            session.run(mapOf(inputName to t)).use { out ->
                val o = out.get(0) as OnnxTensor
                val s = o.info.shape          // [1, 84, N]
                cols = s[1].toInt()
                val rows = s[2].toInt()
                o.floatBuffer.let { fb ->
                    val copy = FloatArray(cols * rows)
                    fb.get(copy)
                    copy
                }
            }
        }
        val n = raw.size / cols
        return decode(raw, n, cols, scale, dx, dy, uprightW, uprightH, conf)
    }

    private fun decode(
        raw: FloatArray, n: Int, cols: Int,
        scale: Float, dx: Float, dy: Float, sw: Int, sh: Int, conf: Float,
    ): List<Det> {
        val areaMin = MIN_BOX_RATIO * sw * sh
        val cands = ArrayList<Det>(32)

        for (i in 0 until n) {
            var bestCls = -1
            var bestScore = conf
            for (c in 4 until cols) {
                val s = raw[c * n + i]
                if (s > bestScore) {
                    bestScore = s
                    bestCls = c - 4
                }
            }
            if (bestCls < 0) continue

            val cx = raw[i]
            val cy = raw[n + i]
            val bw = raw[2 * n + i]
            val bh = raw[3 * n + i]
            val x1 = (cx - bw / 2f - dx) / scale
            val y1 = (cy - bh / 2f - dy) / scale
            val x2 = (cx + bw / 2f - dx) / scale
            val y2 = (cy + bh / 2f - dy) / scale

            val label = (classNames ?: COCO).getOrNull(bestCls) ?: continue
            if (label !in allowed) continue

            val boxW = x2 - x1
            val boxH = y2 - y1
            if (boxW <= 1f || boxH <= 1f) continue
            if (boxW * boxH < areaMin) continue

            if (label == "person") {
                // 手举到镜头前会占掉小半个画面，几乎贴着镜头，这种情况除非非常确定才当人
                val coverage = boxW * boxH / (sw.toFloat() * sh)
                val need = if (coverage > 0.45f) 0.80f else PERSON_CONF
                if (bestScore < need) continue
                if (boxH < boxW * PERSON_MIN_ASPECT) continue
            } else if (label in SMALL_CLASSES && bestScore < SMALL_OBJECT_CONF) {
                continue
            }

            cands.add(
                Det(
                    label = label,
                    zh = zhNames[label] ?: "障碍物",
                    conf = bestScore,
                    bbox = floatArrayOf(x1, y1, x2, y2),
                )
            )
        }

        return nms(cands)
    }

    /** 同类之间做一遍非极大值抑制，避免一把椅子报好几个框 */
    private fun nms(items: List<Det>): List<Det> {
        val sorted = items.sortedByDescending { it.conf }
        val keep = ArrayList<Det>(sorted.size)
        for (item in sorted) {
            var dup = false
            for (k in keep) {
                if (k.label != item.label) continue
                if (iou(k.bbox, item.bbox) > NMS_IOU) {
                    dup = true
                    break
                }
            }
            if (!dup) keep.add(item)
        }
        return keep
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        val x1 = max(a[0], b[0])
        val y1 = max(a[1], b[1])
        val x2 = min(a[2], b[2])
        val y2 = min(a[3], b[3])
        val inter = max(0f, x2 - x1) * max(0f, y2 - y1)
        if (inter <= 0f) return 0f
        val ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return if (ua <= 0f) 0f else inter / ua
    }

    fun close() {
        try {
            session.close()
        } catch (e: Exception) {
            // 关不掉就算了，进程结束时系统会回收
        }
    }

    private val SMALL_CLASSES = setOf("bottle", "cup", "vase")

    /** COCO 80 类的顺序，ONNX 输出里的第 4 个通道起就是这个顺序 */
    private val COCO = arrayOf(
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    )
}
