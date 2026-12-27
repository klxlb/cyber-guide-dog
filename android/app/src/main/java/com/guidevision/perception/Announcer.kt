package com.guidevision.perception

import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import java.util.Locale

/**
 * 分级播报：文字变了才念，风险升级立刻念，长时间没变化也会重念一次。
 *
 * 之前"语音不响"的根本原因是 TTS 初始化是异步的：第一帧结果到达时引擎还没就绪，
 * 播报被直接丢掉，而且去重逻辑把同一句话永久静音。这里改成先把待播内容缓存，
 * 就绪后再补播。
 */
class Announcer(context: Context) {

    private val appContext = context.applicationContext
    private var tts: TextToSpeech? = null
    private var ready = false
    private var pending: String? = null
    private val tone = ToneGenerator(AudioManager.STREAM_MUSIC, 90)

    private var lastText = ""
    private var lastLevel = "none"
    private var lastAt = 0L
    private var lastSpokeAt = 0L

    var onState: ((String) -> Unit)? = null

    /** 内置音频播放器：词表齐全时优先用它，不依赖系统语音引擎 */
    var onSpeakTokens: ((List<String>) -> Unit)? = null

    private var initializing = false

    /**
     * 很多国产手机把默认语音引擎关掉了，直接新建 TextToSpeech 会返回 ERROR
     * （界面上的"引擎没起来"）。这里改成：默认引擎失败就挨个试机器上装了的引擎。
     */
    fun prepare() {
        if (ready || initializing) return
        initializing = true
        val candidates = mutableListOf<String?>()
        candidates.add(null)
        candidates.addAll(installedEngines())
        tryInit(candidates, 0)
    }

    private fun installedEngines(): List<String> = try {
        val intent = Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE)
        appContext.packageManager.queryIntentServices(intent, 0)
            .mapNotNull { it.serviceInfo?.packageName }
            .distinct()
    } catch (e: Exception) {
        emptyList()
    }

    private fun tryInit(candidates: List<String?>, index: Int) {
        if (index >= candidates.size) {
            initializing = false
            onState?.invoke("没有可用的语音引擎，请装讯飞语记或 Google 语音服务")
            return
        }
        val engineName = candidates[index]
        val listener = TextToSpeech.OnInitListener { status ->
            val engine = tts
            if (status != TextToSpeech.SUCCESS || engine == null) {
                engine?.shutdown()
                tts = null
                tryInit(candidates, index + 1)
                return@OnInitListener
            }
            // 导航类音频走媒体音量，不会被"无障碍"通道静音
            engine.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            var lang = engine.setLanguage(Locale.SIMPLIFIED_CHINESE)
            if (lang == TextToSpeech.LANG_MISSING_DATA || lang == TextToSpeech.LANG_NOT_SUPPORTED) {
                lang = engine.setLanguage(Locale.CHINA)
            }
            if (lang == TextToSpeech.LANG_MISSING_DATA || lang == TextToSpeech.LANG_NOT_SUPPORTED) {
                lang = engine.setLanguage(Locale.getDefault())
            }
            if (lang == TextToSpeech.LANG_MISSING_DATA || lang == TextToSpeech.LANG_NOT_SUPPORTED) {
                // 这个引擎没中文包，换下一个
                engine.shutdown()
                tts = null
                tryInit(candidates, index + 1)
                return@OnInitListener
            }
            // 走路时听的人没有余裕等，比默认语速快一些
            engine.setSpeechRate(1.35f)
            ready = true
            initializing = false
            onState?.invoke("就绪")
            pending?.let { text ->
                pending = null
                speakNow(text)
            }
        }
        tts = if (engineName == null) {
            TextToSpeech(appContext, listener)
        } else {
            TextToSpeech(appContext, listener, engineName)
        }
    }

    /** 设置里"试听"用，能立刻判断是语音引擎的问题还是感知的问题 */
    fun speakTest() = say("语音测试，正前方两米有椅子")

    private var lastKey = ""

    companion object {
        /** 同一个短句的静默窗口：12 秒内说过就不再重复 */
        private const val CLAUSE_HOLD_MS = 12000L
        /** 风险等级排序，用于判断"是不是突然贴脸了" */
        private val RISK = mapOf("none" to 0, "low" to 1, "mid" to 2, "high" to 3)
        /** 方位词不参与比对：物体在"正前方↔左前方"边界抖动时不该被当成新内容 */
        private val SIDE_WORDS = Regex("正前方|左前方|右前方|左侧|右侧|前方")
    }

    /** 每个短句最近一次播报的时刻，用来判断整句里还有没有新内容 */
    private val clauseAt = HashMap<String, Long>()

    fun announce(text: String, pattern: String, level: String, tokens: List<String> = emptyList()) {
        if (text.isBlank()) return
        val now = SystemClock.elapsedRealtime()

        // 拆成一个个短句再比较：画面轻轻一晃，"左前方有椅子，正前方有行人"就可能变成
        // "正前方有行人，左前方有椅子"。内容一模一样只是换了顺序，不该再念一遍。
        val clauses = text.trimEnd('。').split("，", "。")
            .map { it.trim() }.filter { it.isNotEmpty() }
        // 方位词和距离都不参与比对：
        //   物体在"正前方↔左前方"边界上抖一下，不该再念一遍；
        //   "正前方两米有行人"和"正前方三米有行人"也只是同一件事。
        val keys = clauses.map { c ->
            c.replace(SIDE_WORDS, "")
                .replace(Regex("[一二两三四五六七八九十]+米"), "")
                .replace("不到一米", "")
        }
        val fresh = keys.count { k ->
            val at = clauseAt[k]
            at == null || now - at > CLAUSE_HOLD_MS
        }
        // 只有"突然贴近到一米以内"才允许插队播报；
        // 中风险↔高风险在边界上抖个不停时不再抢话，否则就是一路响
        val grab = level == "high" && (RISK[lastLevel] ?: 0) <= 1 && text.contains("不到一米")

        // 整句都在静默窗口内、也没有突然贴脸，就是画面在抖，不出声
        if (fresh == 0 && !grab) return
        // 紧急情况最多 2.5 秒一句，普通提示 4 秒一句，防止一路念个不停
        if (now - lastSpokeAt < (if (pattern == "urgent") 2500 else 4000)) return

        lastSpokeAt = now
        lastText = text
        lastKey = text
        lastLevel = level
        lastAt = now
        keys.forEach { clauseAt[it] = now }
        // 长时间走动后清掉过期记录，避免表无限变大
        if (clauseAt.size > 40) {
            clauseAt.entries.removeAll { now - it.value > CLAUSE_HOLD_MS }
        }

        // 只用提示音，不震动：手机放在口袋里一直震会让人发慌，
        // 而且分不清哪次更急，反而不如一句清楚的播报
        when (pattern) {
            "urgent" -> tone.startTone(ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 240)
            "notice" -> tone.startTone(ToneGenerator.TONE_PROP_BEEP, 120)
        }

        if (tokens.isNotEmpty() && onSpeakTokens != null) {
            onSpeakTokens?.invoke(tokens)
        } else if (ready) {
            speakNow(text)
        } else {
            pending = text
        }
    }

    /** 界面状态类播报（已开始/已暂停/设置提示），不受去重限制 */
    fun say(text: String) {
        if (text.isBlank()) return
        lastText = ""
        lastKey = ""
        lastLevel = "none"
        lastAt = 0L
        lastSpokeAt = SystemClock.elapsedRealtime()
        if (ready) speakNow(text) else pending = text
    }

    private fun speakNow(text: String) {
        val bundle = Bundle()
        bundle.putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, 1.0f)
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, bundle, "gv-${SystemClock.elapsedRealtime()}")
    }

    fun stopSpeaking() {
        tts?.stop()
    }

    fun shutdown() {
        tts?.shutdown()
        tts = null
        ready = false
        initializing = false
        pending = null
        tone.release()
    }
}
