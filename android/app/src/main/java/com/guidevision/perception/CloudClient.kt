package com.guidevision.perception

import android.graphics.Bitmap
import android.util.Base64
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit

/**
 * 手机直连云端：填一次 Key 就能用，不经过电脑。
 *
 * 用 qwen-omni-turbo，一次调用同时返回文字和语音（base64 音频分片）。
 * 这样手机上一个语音引擎都没装也能把回答念出来——和"内置音频拼接"是同一个目的：
 * 不把出声的希望寄托在手机厂商身上。
 */
class CloudClient(private val apiKey: String) {

    data class Answer(val text: String, val audio: ByteArray?, val error: String = "")

    private val client = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .build()

    fun ask(image: Bitmap, question: String): Answer {
        return try {
            val payload = buildPayload(image, question)
            val request = Request.Builder()
                .url("$BASE_URL/chat/completions")
                .header("Authorization", "Bearer $apiKey")
                .post(payload.toString().toRequestBody("application/json".toMediaType()))
                .build()

            val text = StringBuilder()
            val audio = ByteArrayOutputStream()
            client.newCall(request).execute().use { resp ->
                if (!resp.isSuccessful) {
                    return Answer("", null, "云端返回 ${resp.code}：" + (resp.body?.string() ?: "").take(120))
                }
                val source = resp.body!!.source()
                while (!source.exhausted()) {
                    val line = source.readUtf8Line() ?: break
                    if (!line.startsWith("data:")) continue
                    val data = line.substring(5).trim()
                    if (data == "[DONE]") break
                    parseChunk(data, text, audio)
                }
            }
            val pcm = audio.toByteArray()
            Answer(
                text.toString().trim(),
                if (pcm.isNotEmpty()) pcmToWav(pcm) else null,
            )
        } catch (e: Exception) {
            Answer("", null, "云端连不上：" + (e.message ?: "网络错误"))
        }
    }

    private fun buildPayload(image: Bitmap, question: String): JSONObject {
        // 768 宽足够看清，也省流量和 token
        val scale = 768f / image.width
        val bmp = if (scale < 1f) {
            Bitmap.createScaledBitmap(image, 768, (image.height * scale).toInt(), true)
        } else image
        val buf = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.JPEG, 70, buf)
        val b64 = Base64.encodeToString(buf.toByteArray(), Base64.NO_WRAP)

        val prompt = if (question.contains("情况") || question.contains("路况")) {
            "这是一位盲人第一视角的画面。用一两句口语化中文概括当前路况：他在人行道还是马路上，" +
                "前方通不通，最近的障碍是什么、在哪个方向。不要逐条罗列，60 字以内。"
        } else {
            "这是一位盲人用手机拍下的画面。用一句简短中文告诉他正前方最主要的东西是什么，" +
                "有文字就读出来。不要描述无关细节，不要给安全保证，30 字以内。"
        }

        return JSONObject()
            .put("model", MODEL)
            .put("modalities", JSONArray().put("text").put("audio"))
            .put("audio", JSONObject().put("voice", "Cherry").put("format", "wav"))
            .put("stream", true)
            .put("stream_options", JSONObject().put("include_usage", true))
            .put("messages", JSONArray().put(JSONObject()
                .put("role", "user")
                .put("content", JSONArray()
                    .put(JSONObject().put("type", "image_url")
                        .put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$b64")))
                    .put(JSONObject().put("type", "text").put("text", prompt)))))
    }

    private fun parseChunk(data: String, text: StringBuilder, audio: ByteArrayOutputStream) {
        try {
            val choices = JSONObject(data).optJSONArray("choices") ?: return
            if (choices.length() == 0) return
            val choice = choices.getJSONObject(0)
            val delta = choice.optJSONObject("delta")
            val piece = delta?.optString("content")
            if (!piece.isNullOrEmpty()) text.append(piece)
            val audioObj = delta?.optJSONObject("audio")
            val b64 = audioObj?.optString("data")
            if (!b64.isNullOrEmpty()) {
                audio.write(Base64.decode(b64, Base64.DEFAULT))
            }
        } catch (e: Exception) {
            // 单片解析失败就跳过，别让整个回答作废
        }
    }

    /** Omni 给的是 PCM 分片，拼起来补上 WAV 头（24kHz / 16bit / 单声道）就能播 */
    private fun pcmToWav(pcm: ByteArray, sampleRate: Int = 24000): ByteArray {
        val out = ByteArrayOutputStream(44 + pcm.size)
        fun int32(v: Int) {
            out.write(v and 0xff); out.write((v shr 8) and 0xff)
            out.write((v shr 16) and 0xff); out.write((v shr 24) and 0xff)
        }
        fun int16(v: Int) { out.write(v and 0xff); out.write((v shr 8) and 0xff) }
        out.write("RIFF".toByteArray()); int32(36 + pcm.size); out.write("WAVE".toByteArray())
        out.write("fmt ".toByteArray()); int32(16); int16(1); int16(1)
        int32(sampleRate); int32(sampleRate * 2); int16(2); int16(16)
        out.write("data".toByteArray()); int32(pcm.size)
        out.write(pcm)
        return out.toByteArray()
    }

    companion object {
        private const val BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        private const val MODEL = "qwen-omni-turbo"
    }
}
