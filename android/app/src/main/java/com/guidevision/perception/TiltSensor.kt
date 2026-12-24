package com.guidevision.perception

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * 实时俯仰角。距离全靠"框底落在画面第几行 + 相机有多高"倒推，
 * 而这个推算对相机朝向极其敏感：同一件 2 米外的东西，
 * 相机平视时报 2 米，低头 20 度看路时就报成 4 米多。
 *
 * 手机自带陀螺仪+加速度计，俯仰角是白给的信息，没必要假设它一直是 0。
 * 只取俯仰角，不用航向角（那需要磁力计，室内会被钢筋带偏）。
 */
class TiltSensor(context: Context) : SensorEventListener {

    private val manager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val sensor = manager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        ?: manager?.getDefaultSensor(Sensor.TYPE_GRAVITY)

    private val rotation = FloatArray(9)
    private val angles = FloatArray(3)

    /** 相机光轴相对水平面的俯角，向下为正；拿不到传感器时为 0 */
    @Volatile
    var pitchDeg: Float = 0f
        private set

    @Volatile
    var valid: Boolean = false
        private set

    fun start() {
        sensor ?: return
        manager?.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME)
    }

    fun stop() {
        manager?.unregisterListener(this)
        valid = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type == Sensor.TYPE_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(rotation, event.values)
        } else {
            // 没有旋转矢量时用重力向量兜底：竖屏时重力沿 y 轴，俯角就是重力在 y-z 平面的夹角
            val x = event.values[0]
            val y = event.values[1]
            val z = event.values[2]
            val pitch = Math.toDegrees(kotlin.math.atan2(-y, -z).toDouble()).toFloat()
            pitchDeg = smooth(pitch)
            valid = true
            return
        }
        SensorManager.getOrientation(rotation, angles)
        // getOrientation 的 pitch：手机竖直举在面前约 0，屏幕朝上平放约 -90
        // 后置相机光轴与之垂直，所以光轴俯角 = -pitch
        val pitch = -Math.toDegrees(angles[1].toDouble()).toFloat()
        pitchDeg = smooth(pitch)
        valid = true
    }

    /** 加权平滑，避免手抖让距离一分钟跳好几次 */
    private fun smooth(raw: Float): Float {
        if (!valid) return raw
        val delta = raw - pitchDeg
        if (abs(delta) < 0.8f) return pitchDeg
        return pitchDeg + delta * 0.25f
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    /** 给界面显示用：俯角取整 */
    fun displayPitch(): Int = pitchDeg.roundToInt()
}
