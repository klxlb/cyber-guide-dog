package com.guidevision.perception

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import org.json.JSONArray
import org.json.JSONObject
import java.util.ArrayDeque

/**
 * 用 APK 里自带的音频片段拼出播报。
 *
 * 很多盲人手机没装任何语音引擎（系统设置里那一步他们走不了），
 * 所以把"左前方""两米""有""椅子"这些词预先录成小片段打进包里，
 * 按顺序播出来就是一句话，完全不依赖系统 TTS。
 */
class AudioSpeaker(context: Context) {

    private val appContext = context.applicationContext
    private val manifest: Map<String, String> by lazy { loadManifest() }
    private val queue = ArrayDeque<String>()

    private val player = MediaPlayer().apply {
        setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
        )
        setOnCompletionListener { playNext() }
    }

    @Volatile
    private var playing = false

    fun has(token: String): Boolean = manifest.containsKey(token)

    /** 词表齐全才用内置音频，缺词时返回 false 交给系统语音兜底 */
    fun hasAll(tokens: List<String>): Boolean =
        tokens.isNotEmpty() && tokens.all { manifest.containsKey(it) }

    fun play(tokens: List<String>, interrupt: Boolean = true) {
        val files = tokens.mapNotNull { manifest[it] }
        if (files.isEmpty()) return
        if (interrupt) stop()
        queue.addAll(files)
        if (!playing) playNext()
    }

    fun say(token: String) = play(listOf(token))

    /**
     * 播一整段音频。云端的回答是自由文本，词表拼不出来，
     * 所以在电脑上合成好 wav 整段发过来，这里直接播。
     */
    fun playWav(data: ByteArray) {
        if (data.isEmpty()) return
        stop()
        try {
            val file = java.io.File(appContext.cacheDir, "cloud_answer.wav")
            file.writeBytes(data)
            player.reset()
            player.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            player.setDataSource(file.absolutePath)
            player.prepare()
            player.start()
            playing = true
        } catch (e: Exception) {
            playing = false
        }
    }

    private fun playNext() {
        val name = queue.pollFirst()
        if (name == null) {
            playing = false
            return
        }
        try {
            player.reset()
            player.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            appContext.assets.openFd("tts/$name").use { afd ->
                player.setDataSource(afd.fileDescriptor, afd.startOffset, afd.length)
            }
            player.prepare()
            player.start()
            playing = true
        } catch (e: Exception) {
            playing = false
            playNext()
        }
    }

    fun stop() {
        queue.clear()
        playing = false
        try {
            if (player.isPlaying) player.stop()
        } catch (e: Exception) {
            // 停止时播放器可能已经处于无效状态，忽略即可
        }
    }

    fun shutdown() {
        stop()
        try {
            player.release()
        } catch (e: Exception) {
            // 已经释放过就不管了
        }
    }

    private fun loadManifest(): Map<String, String> = try {
        // 生成脚本写出来的文件带 BOM，不剥掉 JSONObject 会直接解析失败、整包哑掉
        val text = appContext.assets.open("tts/manifest.json")
            .bufferedReader().use { it.readText() }
            .removePrefix("\uFEFF")
            .trim()
        val map = HashMap<String, String>()
        if (text.startsWith("[")) {
            // 兼容数组格式 [{"key":..,"value":..}]
            val array = JSONArray(text)
            for (i in 0 until array.length()) {
                val item = array.getJSONObject(i)
                map[item.getString("key")] = item.getString("value")
            }
        } else {
            val json = JSONObject(text)
            json.keys().forEach { key -> map[key] = json.getString(key) }
        }
        map
    } catch (e: Exception) {
        emptyMap()
    }
}
