package com.guidevision.perception

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import org.json.JSONObject
import java.util.Locale

/** 在相机画面上画检测框、每个方向的可通行距离、地面突变提示。 */
class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var data: JSONObject? = null
    private var srcW = 640
    private var srcH = 480

    private val density = resources.displayMetrics.density

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 12f * density
        typeface = Typeface.DEFAULT_BOLD
        color = Color.parseColor("#08120C")
    }
    private val whitePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 12f * density
        color = Color.WHITE
        typeface = Typeface.DEFAULT_BOLD
    }
    private val warnPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 15f * density
        color = Color.parseColor("#FF4D4F")
        typeface = Typeface.DEFAULT_BOLD
    }

    fun update(json: JSONObject) {
        data = json
        json.optJSONObject("frame")?.let {
            srcW = it.optInt("w", srcW)
            srcH = it.optInt("h", srcH)
        }
        invalidate()
    }

    private fun riskColor(risk: String): Int = when (risk) {
        "high" -> Color.parseColor("#FF4D4F")
        "mid" -> Color.parseColor("#FFB020")
        "low" -> Color.parseColor("#35D07F")
        else -> Color.parseColor("#7D8FA1")
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val json = data ?: return
        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        // 与 PreviewView 的 fitCenter 显示方式保持一致
        val srcAspect = srcW.toFloat() / srcH.toFloat()
        val viewAspect = viewW / viewH
        var dw = viewW
        var dh = viewH
        var dx = 0f
        var dy = 0f
        if (srcAspect > viewAspect) {
            dh = viewW / srcAspect
            dy = (viewH - dh) / 2f
        } else {
            dw = viewH * srcAspect
            dx = (viewW - dw) / 2f
        }
        val sx = dw / srcW
        val sy = dh / srcH

        // 五个方向的可通行距离
        json.optJSONObject("free_space")?.optJSONArray("sectors")?.let { sectors ->
            val bandW = dw / sectors.length()
            for (i in 0 until sectors.length()) {
                val sec = sectors.getJSONObject(i)
                val clear = minOf(sec.optDouble("clear", 0.0), 8.0)
                val barH = (clear / 8.0 * dh * 0.16).toFloat()
                fillPaint.color = when {
                    clear > 4 -> Color.parseColor("#5535D07F")
                    clear > 2 -> Color.parseColor("#55FFB020")
                    else -> Color.parseColor("#55FF4D4F")
                }
                val left = dx + i * bandW + 2f
                canvas.drawRect(
                    left, dy + dh - barH - 4f,
                    left + bandW - 4f, dy + dh - 4f, fillPaint
                )
                val text = String.format(
                    Locale.CHINA, "%s %.1fm", sec.optString("side"), clear
                )
                canvas.drawText(text, left + 4f, dy + dh - 8f, whitePaint)
            }
        }

        // 检测框
        json.optJSONArray("obstacles")?.let { list ->
            for (i in 0 until list.length()) {
                val obs = list.getJSONObject(i)
                val bbox = obs.optJSONArray("bbox") ?: continue
                if (bbox.length() < 4) continue
                val x1 = (dx + bbox.getDouble(0) * sx).toFloat()
                val y1 = (dy + bbox.getDouble(1) * sy).toFloat()
                val x2 = (dx + bbox.getDouble(2) * sx).toFloat()
                val y2 = (dy + bbox.getDouble(3) * sy).toFloat()

                val color = riskColor(obs.optString("risk"))
                boxPaint.color = color
                canvas.drawRect(x1, y1, x2, y2, boxPaint)

                val dist = if (obs.isNull("distance")) "" else
                    String.format(Locale.CHINA, " %.1fm", obs.optDouble("distance"))
                val label = obs.optString("zh") + dist
                val tw = labelPaint.measureText(label)
                val top = (y1 - 18f * density).coerceAtLeast(dy)
                fillPaint.color = color
                canvas.drawRect(x1, top, x1 + tw + 10f, top + 18f * density, fillPaint)
                canvas.drawText(label, x1 + 5f, top + 13f * density, labelPaint)
            }
        }

        // 地面高低差
        var textY = dy + 24f * density
        json.optJSONObject("ground_risk")?.optJSONArray("breaks")?.let { breaks ->
            for (i in 0 until breaks.length()) {
                val brk = breaks.getJSONObject(i)
                val text = String.format(
                    Locale.CHINA, "%s %.1fm %s",
                    brk.optString("side"),
                    brk.optDouble("distance"),
                    brk.optString("type_zh")
                )
                canvas.drawText(text, dx + 10f, textY, warnPaint)
                textY += 22f * density
            }
        }

        // 红绿灯颜色
        json.optJSONObject("traffic_light")?.let { light ->
            if (light.optBoolean("detected")) {
                fillPaint.color = when (light.optString("color")) {
                    "red" -> Color.parseColor("#FF4D4F")
                    "green" -> Color.parseColor("#35D07F")
                    else -> Color.parseColor("#FFD166")
                }
                canvas.drawCircle(dx + dw - 26f * density, dy + 26f * density,
                    12f * density, fillPaint)
            }
        }
    }
}
