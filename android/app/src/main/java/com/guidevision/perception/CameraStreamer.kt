package com.guidevision.perception

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors

/**
 * 相机取帧：CameraX 只保留最新一帧，按 targetFps 抽帧压成 JPEG 交给上层发送。
 *
 * 这里不绑定界面的生命周期，而是绑一个“永远在前台”的生命周期：
 * 用户按电源键熄屏后相机和推流都不能断（盲人走路时屏幕根本不看）。
 * 熄屏时把预览摘掉，只留分析，省电也不会因为 Surface 没了报错。
 */
class CameraStreamer(
    private val context: Context,
    private val owner: LifecycleOwner,
    /** 推流模式：压成 JPEG 交给服务端 */
    private val onFrame: ((ByteArray, Int) -> Unit)? = null,
    /** 本地模式：直接把画面交给手机上的检测，省掉压缩再解压 */
    private val onBitmap: ((Bitmap, Int) -> Unit)? = null
) {
    private val executor = Executors.newSingleThreadExecutor()
    private var lastSent = 0L
    private var provider: ProcessCameraProvider? = null
    private var previewView: PreviewView? = null
    private var started = false

    var targetFps: Int = 15
    var jpegQuality: Int = 60
    var onError: ((String) -> Unit)? = null

    fun start(previewView: PreviewView?) {
        this.previewView = previewView
        started = true
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            try {
                provider = providerFuture.get()
                bind()
            } catch (e: Exception) {
                onError?.invoke("相机启动失败: ${e.message}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    /** 熄屏时传 null 摘掉预览，亮屏时再挂回去 */
    fun setPreview(view: PreviewView?) {
        if (previewView === view) return
        previewView = view
        if (started && provider != null) bind()
    }

    private fun bind() {
        val provider = provider ?: return
        try {
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(android.util.Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(executor) { image -> handleFrame(image) }

            val useCases = mutableListOf<UseCase>(analysis)
            previewView?.let { view ->
                useCases.add(
                    Preview.Builder().build().also { it.setSurfaceProvider(view.surfaceProvider) }
                )
            }

            provider.unbindAll()
            provider.bindToLifecycle(
                owner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                *useCases.toTypedArray()
            )
        } catch (e: Exception) {
            onError?.invoke("相机启动失败: ${e.message}")
        }
    }

    private fun handleFrame(image: ImageProxy) {
        try {
            val now = System.currentTimeMillis()
            if (targetFps > 0 && now - lastSent < 1000 / targetFps) return
            lastSent = now

            // 本地识别：不压 JPEG，直接把画面和朝向交给检测（旋转在检测里一次画完）
            if (onBitmap != null) {
                onBitmap.invoke(image.toBitmap(), image.imageInfo.rotationDegrees)
                return
            }

            val nv21 = toNv21(image)
            val yuv = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
            val out = ByteArrayOutputStream()
            yuv.compressToJpeg(
                Rect(0, 0, image.width, image.height),
                jpegQuality,
                out
            )
            // 把传感器方向一起交给上层：服务端按这个角度把画面转正，
            // 否则竖着拿手机时所有东西都是横着的，模型几乎认不出来
            onFrame?.invoke(out.toByteArray(), image.imageInfo.rotationDegrees)
        } catch (e: Exception) {
            onError?.invoke("取帧失败: ${e.message}")
        } finally {
            image.close()
        }
    }

    private fun toNv21(image: ImageProxy): ByteArray {
        val width = image.width
        val height = image.height
        val ySize = width * height
        val nv21 = ByteArray(ySize + width * height / 2)

        // Y 平面：行跨度和宽度一致时整块拷贝，否则逐行拷贝，比逐像素快一个数量级
        val yBuf = image.planes[0].buffer
        val yRowStride = image.planes[0].rowStride
        if (yRowStride == width) {
            yBuf.get(nv21, 0, ySize)
        } else {
            for (row in 0 until height) {
                val saved = yBuf.position()
                yBuf.position(row * yRowStride)
                yBuf.get(nv21, row * width, width)
                yBuf.position(saved)
            }
        }

        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride
        val uvWidth = width / 2
        val uvHeight = height / 2
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        var index = ySize
        if (uvPixelStride == 2) {
            // 已经是交错存储，整块拿过来按 VU 顺序翻转即可
            val uPos = uBuf.position()
            val vPos = vBuf.position()
            for (row in 0 until uvHeight) {
                val uStart = uPos + row * uvRowStride
                val vStart = vPos + row * uvRowStride
                for (col in 0 until uvWidth) {
                    nv21[index++] = vBuf.get(vStart + col * 2)
                    nv21[index++] = uBuf.get(uStart + col * 2)
                }
            }
        } else {
            for (row in 0 until uvHeight) {
                for (col in 0 until uvWidth) {
                    val offset = row * uvRowStride + col * uvPixelStride
                    nv21[index++] = vBuf.get(offset)
                    nv21[index++] = uBuf.get(offset)
                }
            }
        }
        return nv21
    }

    fun stop() {
        started = false
        // 真正把相机解绑，否则停止后摄像头还亮着、下次再开容易抢占失败
        try {
            provider?.unbindAll()
        } catch (e: Exception) {
            // 已经解绑过就忽略
        }
        provider = null
        executor.shutdown()
    }
}
