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
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 手机上跑的盲道分割（nano 学生模型，ONNX 320）。
 *
 * 电脑端那个 137MB 的分割模型精度够但手机单帧要两三秒，所以用老师模型自动标注
 * 真实录屏、再训一个小模型搬进 APK。这里只回答一件事：盲道在画面哪里、往哪拐。
 *
 * 和检测模型一样走 letterbox，坐标都相对"转正后的画面"，和 [LocalDetector] 对齐。
 */
class LocalBlindPath(context: Context, private val inputSize: Int = INPUT_SIZE) {

    companion object {
        const val INPUT_SIZE = 320
        /** 低于这个置信度多半是把地砖缝当成了盲道 */
        const val CONF = 0.45f
        /** 中心线偏移多少才算"要靠一靠"，太小会左右来回指挥 */
        const val OFFSET_DEAD = 0.08f
        /** 远端和近端中心线横向差多少算转弯 */
        const val TURN_DEAD = 0.07f
        /** 掩码占画面不到这个比例，说明只是零碎误检，不开口 */
        const val MIN_MASK_RATIO = 0.006f
    }

    data class Guide(
        /** 这一帧有没有认到盲道 */
        val found: Boolean = false,
        /** 斑马线（第二条盲道类，暂时没有训练样本，留着接口） */
        val crossing: Boolean = false,
        /** 盲道中心相对画面中心的横向偏移，负数=在左边 */
        val offset: Float = 0f,
        /** 远端相对近端的横向偏移，负数=向左拐 */
        val turn: Float = 0f,
        /** 掩码像素占整幅画面的比例，用来判断是不是零星误检 */
        val maskRatio: Float = 0f,
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "images"

    private val bitmap: Bitmap =
        Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(bitmap)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    private val pixels = IntArray(inputSize * inputSize)
    private val buffer: FloatBuffer = FloatBuffer.allocate(3 * inputSize * inputSize)

    /** 模型不在包里时整个功能静默关闭，不影响原来的检测播报 */
    val available: Boolean

    /** 加载耗时，界面调试用 */
    var loadMs: Long = 0L
        private set

    init {
        val started = System.currentTimeMillis()
        session = try {
            val bytes = context.assets.open("models/blindpath_nano.onnx").use { it.readBytes() }
            val options = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            env.createSession(bytes, options).also { inputName = it.inputNames.first() }
        } catch (e: Exception) {
            null
        }
        loadMs = System.currentTimeMillis() - started
        available = session != null
    }

    /**
     * 看一帧，返回盲道的位置和走向。
     * 只在"没有障碍要报"的时候才用得上，所以调用方隔几帧调一次就够。
     */
    fun analyze(src: Bitmap, rotationDeg: Int = 0): Guide {
        val sess = session ?: return Guide()
        val sw = src.width
        val sh = src.height
        if (sw <= 0 || sh <= 0) return Guide()

        val rot = ((rotationDeg % 360) + 360) % 360
        val uw = if (rot == 90 || rot == 270) sh else sw
        val uh = if (rot == 90 || rot == 270) sw else sh

        val scale = min(inputSize.toFloat() / uw, inputSize.toFloat() / uh)
        val nw = (uw * scale).roundToInt().coerceAtLeast(1)
        val nh = (uh * scale).roundToInt().coerceAtLeast(1)
        val dx = (inputSize - nw) / 2f
        val dy = (inputSize - nh) / 2f

        canvas.drawColor(Color.rgb(114, 114, 114))
        val save = canvas.save()
        canvas.translate(dx + nw / 2f, dy + nh / 2f)
        canvas.rotate(rot.toFloat())
        canvas.drawBitmap(
            src, null,
            RectF(-sw * scale / 2f, -sh * scale / 2f, sw * scale / 2f, sh * scale / 2f),
            paint,
        )
        canvas.restoreToCount(save)
        bitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

        val plane = inputSize * inputSize
        for (i in 0 until plane) {
            val p = pixels[i]
            buffer.put(i, ((p shr 16) and 0xFF) / 255f)
            buffer.put(plane + i, ((p shr 8) and 0xFF) / 255f)
            buffer.put(2 * plane + i, (p and 0xFF) / 255f)
        }

        var preds = FloatArray(0)
        var channels = 0
        var anchors = 0
        var protos = FloatArray(0)
        var protoH = 0
        var protoW = 0

        OnnxTensor.createTensor(env, buffer, longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()))
            .use { tensor ->
                sess.run(mapOf(inputName to tensor)).use { out ->
                    val o0 = out.get(0) as OnnxTensor
                    val s0 = o0.info.shape
                    channels = s0[1].toInt()
                    anchors = s0[2].toInt()
                    preds = FloatArray(channels * anchors)
                    o0.floatBuffer.get(preds)
                    if (out.size() > 1) {
                        val o1 = out.get(1) as OnnxTensor
                        val s1 = o1.info.shape
                        protoH = s1[2].toInt()
                        protoW = s1[3].toInt()
                        protos = FloatArray(s1[1].toInt() * protoH * protoW)
                        o1.floatBuffer.get(protos)
                    }
                }
            }

        // 分割头导出后是 [1, 4+类别数+32, N]，最后 32 行是掩码系数
        val maskCh = 32
        val classes = channels - 4 - maskCh
        if (classes <= 0 || protoH == 0) return Guide()

        var bestI = -1
        var bestScore = CONF
        var bestCls = 0
        for (i in 0 until anchors) {
            for (c in 0 until classes) {
                val s = preds[(4 + c) * anchors + i]
                if (s > bestScore) {
                    bestScore = s
                    bestCls = c
                    bestI = i
                }
            }
        }
        if (bestI < 0) return Guide()

        val cx = preds[bestI]
        val cy = preds[anchors + bestI]
        val bw = preds[2 * anchors + bestI]
        val bh = preds[3 * anchors + bestI]
        val boxX1 = cx - bw / 2f
        val boxY1 = cy - bh / 2f
        val boxX2 = cx + bw / 2f
        val boxY2 = cy + bh / 2f

        // 掩码只要在框里算，整张 80×80 逐点算没必要
        val k = protoW.toFloat() / inputSize
        val mx1 = (boxX1 * k).toInt().coerceIn(0, protoW - 1)
        val mx2 = (boxX2 * k).toInt().coerceIn(0, protoW - 1)
        val my1 = (boxY1 * k).toInt().coerceIn(0, protoH - 1)
        val my2 = (boxY2 * k).toInt().coerceIn(0, protoH - 1)
        val coeff = FloatArray(maskCh) { preds[(4 + classes + it) * anchors + bestI] }

        val rowCount = IntArray(protoH)
        val rowSum = FloatArray(protoH)
        var total = 0
        val planeP = protoH * protoW
        // 原型图铺满的是补过灰边的 320 画布，不是原图：
        // 竖屏录进去的图左右各有一大块灰边，直接拿画布坐标当画面位置会整体偏右一大截
        for (y in my1..my2) {
            val base = y * protoW
            for (x in mx1..mx2) {
                var logit = 0f
                for (m in 0 until maskCh) {
                    logit += coeff[m] * protos[m * planeP + base + x]
                }
                if (logit > 0f) {
                    rowCount[y]++
                    rowSum[y] += ((x + 0.5f) / k - dx) / scale / uw
                    total++
                }
            }
        }
        // 占比也按"画面本身"算，不然竖屏时灰边占掉一大半，永远达不到阈值
        val ratio = total.toFloat() / (nw * nh * k * k)
        if (total < 8 || ratio < MIN_MASK_RATIO) return Guide(found = false, maskRatio = ratio)

        // 逐行取中心，再拿最远和最靠近的一段比较，判断是直走还是拐弯
        val rows = (0 until protoH).filter { rowCount[it] > 0 }
        if (rows.size < 4) return Guide(found = false, maskRatio = ratio)
        val centers = rows.map { rowSum[it] / rowCount[it] }
        val nearSpan = (rows.size * 0.25f).roundToInt().coerceAtLeast(1)
        val farSpan = (rows.size * 0.25f).roundToInt().coerceAtLeast(1)
        val nearX = centers.takeLast(nearSpan).average().toFloat()
        val farX = centers.take(farSpan).average().toFloat()

        return Guide(
            found = true,
            crossing = bestCls == 1,
            offset = nearX - 0.5f,
            turn = farX - nearX,
            maskRatio = ratio,
        )
    }

    /** 把位置和走向变成一句现成的话；词表里都有对应的音频 */
    fun guidanceOf(guide: Guide?): String? {
        if (guide == null || !guide.found) return null
        if (guide.crossing) return "前方斑马线"
        if (guide.turn <= -TURN_DEAD) return "盲道向左转"
        if (guide.turn >= TURN_DEAD) return "盲道向右转"
        if (abs(guide.offset) < OFFSET_DEAD) return "沿盲道直行"
        return if (guide.offset < 0) "盲道在左边，向左靠" else "盲道在右边，向右靠"
    }

    fun close() {
        try {
            session?.close()
        } catch (e: Exception) {
            // 关不掉就算了，进程结束时系统会回收
        }
        session = null
    }
}
