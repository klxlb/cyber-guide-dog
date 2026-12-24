package com.guidevision.perception

import android.os.Handler
import android.os.Looper
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.json.JSONObject
import java.util.concurrent.TimeUnit

/**
 * 把 JPEG 帧推给感知服务，收结构化结果。
 *
 * 盲人走动时手机和电脑之间经常断（走出 Wi-Fi 范围、电脑休眠），
 * 断了必须自己接回来，不能指望用户去点按钮：这里做了无限次自动重连，
 * 间隔从 1 秒慢慢拉到 5 秒，连上就恢复正常节奏。
 */
class PerceptionSocket(private val url: String) {

    private val client = OkHttpClient.Builder()
        .pingInterval(20, TimeUnit.SECONDS)
        .build()

    private val main = Handler(Looper.getMainLooper())
    private var webSocket: WebSocket? = null
    private var closed = false
    private var attempts = 0

    var onResult: ((JSONObject) -> Unit)? = null
    var onState: ((String) -> Unit)? = null

    fun connect() {
        if (closed) return
        val request = Request.Builder().url(url).build()
        webSocket = client.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                attempts = 0
                onState?.invoke("已连接")
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                try {
                    onResult?.invoke(JSONObject(text))
                } catch (_: Exception) {
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                onState?.invoke("连接失败: ${t.message}")
                scheduleReconnect()
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                onState?.invoke("已断开")
                scheduleReconnect()
            }
        })
    }

    /** 断线重连：间隔 1、2、3、4、5 秒封顶，一直重试到用户主动关闭 */
    private fun scheduleReconnect() {
        if (closed) return
        attempts++
        val delay = minOf(5000L, 1000L * attempts)
        onState?.invoke("重连中（第 $attempts 次）")
        main.postDelayed({
            if (!closed) connect()
        }, delay)
    }

    fun send(jpeg: ByteArray) {
        webSocket?.send(ByteString.of(*jpeg))
    }

    /** 文本消息带参数，比如每帧的画面旋转角度 */
    fun sendConfig(json: JSONObject) {
        webSocket?.send(json.toString())
    }

    fun close() {
        closed = true
        main.removeCallbacksAndMessages(null)
        try {
            webSocket?.close(1000, null)
        } catch (_: Exception) {
        }
        webSocket = null
    }
}
