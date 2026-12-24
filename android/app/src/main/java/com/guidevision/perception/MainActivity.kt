package com.guidevision.perception

import android.Manifest
import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognitionService
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.view.WindowManager
import android.widget.EditText
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

/**
 * 盲人可用的手机端。
 *   - 屏幕右下角一个圆钮：写着“开始/停止”，位置固定，摸一次就记住，不挡镜头也不容易误触
 *   - 也可以直接说话：“启动”开始，“关闭”停止
 *   - 播报用 APK 自带音频拼出来，手机上不用装任何语音引擎
 *   - 长按圆钮打开设置（只改服务器地址），建议由明眼人代设
 */
class MainActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var statusText: TextView
    private lateinit var speechText: TextView
    private lateinit var hintText: TextView
    private lateinit var toggleButton: TextView

    private var streamer: CameraStreamer? = null
    private var socket: PerceptionSocket? = null
    /** 手机本地识别，默认用它，不连电脑 */
    private var local: LocalPerception? = null
    private var running = false
    private var lastRotation = -1
    /** 本地识别连续出错的次数，用来判断要不要自己重启 */
    private var frameErrors = 0
    private var restarting = false

    private var recognizer: SpeechRecognizer? = null
    private var listenFailures = 0
    private var lastDescribeAt = 0L
    private var lastTapAt = 0L
    /** 语音识别是怎么接上的，界面提示里会显示，方便判断耳机/系统的问题 */
    private var voiceSource = ""

    private val main = Handler(Looper.getMainLooper())
    private val speaker by lazy { AudioSpeaker(this) }
    private val announcer by lazy { Announcer(this) }
    private val prefs by lazy { getSharedPreferences("guidevision", MODE_PRIVATE) }
    /** 实时俯仰角：距离推算必须知道相机是平视还是低头 */
    private lateinit var tilt: TiltSensor
    private var lastPitchSent = -999f

    /**
     * 相机绑定在这个“永远在前台”的生命周期上，而不是界面自己的：
     * 按电源键熄屏后界面暂停了，但相机和推流要继续跑。
     */
    private val alwaysOn = object : LifecycleOwner {
        private val registry = LifecycleRegistry(this).apply {
            currentState = Lifecycle.State.RESUMED
        }
        override val lifecycle: Lifecycle get() = registry
    }

    /** 熄屏时把预览摘掉，亮屏再挂回去 */
    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> streamer?.setPreview(null)
                Intent.ACTION_SCREEN_ON -> if (running) streamer?.setPreview(previewView)
            }
        }
    }

    private var pendingStart = false

    /** 相机和麦克风一次性问完，不来回弹两次，减少盲人要处理的步骤 */
    private val permissionRequest =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
            val micOk = result[Manifest.permission.RECORD_AUDIO]
                ?: hasPermission(Manifest.permission.RECORD_AUDIO)
            val cameraOk = result[Manifest.permission.CAMERA]
                ?: hasPermission(Manifest.permission.CAMERA)
            if (micOk) startVoiceCommands()
            else statusText.text = "没有麦克风权限，语音控制不可用，请点右下角圆钮"
            reportClient("permission", "mic=$micOk camera=$cameraOk")
            if (pendingStart && cameraOk) startStreaming()
            pendingStart = false
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.preview)
        overlayView = findViewById(R.id.overlay)
        statusText = findViewById(R.id.status)
        speechText = findViewById(R.id.speech)
        hintText = findViewById(R.id.hint)
        toggleButton = findViewById(R.id.btnToggle)

        // 系统语音只是兜底，内置音频优先
        tilt = TiltSensor(this)
        tilt.start()
        announcer.onSpeakTokens = { tokens -> speaker.play(tokens) }
        announcer.onState = { msg ->
            runOnUiThread {
                // 内置音频能用就不必打扰用户；两条路都不通才红字提示
                if (!speaker.hasAll(listOf("已开始"))) {
                    hintText.text = "语音：$msg"
                    hintText.setTextColor(
                        if (msg == "就绪") 0xFF9AA7B4.toInt() else 0xFFFF6B6B.toInt()
                    )
                }
            }
        }
        hintText.text = "说“启动/关闭/这是什么”，或点右下角圆钮；连点两下屏幕也能问前面是什么"

        // 手机上装不了语音识别时的兜底：连着点两下屏幕 = “这是什么”，不新增任何按钮
        findViewById<android.view.View>(R.id.root).setOnClickListener {
            val now = System.currentTimeMillis()
            if (now - lastTapAt < 600) {
                lastTapAt = 0
                requestDescribe()
            } else {
                lastTapAt = now
            }
        }

        toggleButton.setOnClickListener {
            if (running) stopStreaming() else ensurePermission()
        }
        toggleButton.setOnLongClickListener {
            showSettings()
            true
        }

        updateButton()
        announcer.prepare()
        statusText.text = "赛博导盲犬 ${BuildConfig.VERSION_NAME} · 未开始"

        val screenFilter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_SCREEN_ON)
        }
        registerReceiver(screenReceiver, screenFilter)

        if (hasPermission(Manifest.permission.CAMERA) && hasPermission(Manifest.permission.RECORD_AUDIO)) {
            startVoiceCommands()
        } else {
            // 首启只弹这一次，两个权限一起申请
            permissionRequest.launch(
                arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
            )
        }
        speakUi("点屏幕上的开始按钮")
    }

    private fun hasPermission(permission: String): Boolean =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    /** 把现场情况报给服务端：用户看不到提示文字，这里留一条可远程查的记录 */
    private fun reportClient(event: String, detail: String = "") {
        val base = serverUrl().replace("ws://", "http://").substringBefore("/ws")
        val payload = JSONObject()
            .put("event", event)
            .put("detail", detail)
            .put("build", BUILD_TAG)
            .put("sdk", Build.VERSION.SDK_INT)
            .put("model", Build.MODEL)
        Thread {
            try {
                val body = payload.toString().toRequestBody("application/json".toMediaType())
                val request = Request.Builder().url("$base/api/client_log").post(body).build()
                OkHttpClient().newCall(request).execute().close()
            } catch (e: Exception) {
                // 上报失败不影响使用，直接忽略
            }
        }.start()
    }

    override fun onPause() {
        // 熄屏也会走到这里：不能停，盲人走路时屏幕是关着的。
        // 推流由前台服务保活，只有用户说“关闭”或者点圆钮才停。
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        // 亮屏回到界面时把预览挂回去
        if (running) streamer?.setPreview(previewView)
    }

    override fun onDestroy() {
        stopStreaming(false)
        try {
            unregisterReceiver(screenReceiver)
        } catch (e: Exception) {
            // 没注册成功就不管
        }
        recognizer?.destroy()
        recognizer = null
        tilt.stop()
        speaker.shutdown()
        announcer.shutdown()
        super.onDestroy()
    }

    // ---------- 播报 ----------

    /** 界面提示（已开始 / 已停止）优先用内置音频 */
    private fun speakUi(token: String) {
        if (speaker.has(token)) speaker.say(token) else announcer.say(token)
    }

    private fun updateButton() {
        if (running) {
            toggleButton.text = "停止"
            toggleButton.contentDescription = "停止"
            toggleButton.setBackgroundResource(R.drawable.bg_circle_stop)
        } else {
            toggleButton.text = "开始"
            toggleButton.contentDescription = "开始"
            toggleButton.setBackgroundResource(R.drawable.bg_circle_start)
        }
    }

    // ---------- 语音控制 ----------

    private fun startVoiceCommands() {
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) return
        if (recognizer == null) {
            recognizer = buildRecognizer()
            if (recognizer == null) {
                // 这台手机确实没有语音识别服务，别让用户一直等
                hintText.text = "这台手机没有语音识别，点右下角圆钮开关，连点两下屏幕问前面是什么"
                reportClient("voice", "无识别服务")
                return
            }
            hintText.text = "语音控制已开（$voiceSource），说“启动”“关闭”“这是什么”"
            reportClient("voice", "已接入:$voiceSource")
        }
        listenOnce()
    }

    /**
     * 国内很多手机没装 Google 语音服务，系统默认识别不可用时：
     *   1) 先试 Android 12 起的“设备端识别”
     *   2) 再把机器上装着的所有识别服务挨个试一遍
     */
    private fun buildRecognizer(): SpeechRecognizer? {
        if (SpeechRecognizer.isRecognitionAvailable(this)) {
            return try {
                SpeechRecognizer.createSpeechRecognizer(this).apply {
                    setRecognitionListener(listener)
                }.also { voiceSource = "系统默认" }
            } catch (e: Exception) {
                null
            }
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            try {
                @Suppress("NewApi")
                val onDevice = SpeechRecognizer.createOnDeviceSpeechRecognizer(this)
                if (onDevice != null) {
                    onDevice.setRecognitionListener(listener)
                    voiceSource = "设备端"
                    return onDevice
                }
            } catch (e: Exception) {
                // 这台机器不支持设备端识别，继续找第三方服务
            }
        }

        val services = try {
            packageManager.queryIntentServices(
                Intent(RecognitionService.SERVICE_INTERFACE),
                PackageManager.GET_META_DATA
            )
        } catch (e: Exception) {
            emptyList()
        }
        for (info in services) {
            val serviceInfo = info.serviceInfo ?: continue
            try {
                val r = SpeechRecognizer.createSpeechRecognizer(
                    this,
                    ComponentName(serviceInfo.packageName, serviceInfo.name)
                )
                r.setRecognitionListener(listener)
                voiceSource = serviceInfo.packageName
                return r
            } catch (e: Exception) {
                // 这个服务不可用，换下一个
            }
        }
        return null
    }

    private fun listenOnce() {
        val r = recognizer ?: return
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "zh-CN")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
            // 用设备端识别时优先离线，没网也能听
            if (voiceSource == "设备端") {
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            }
        }
        try {
            r.startListening(intent)
        } catch (e: Exception) {
            // 有些机型频繁调用会抛异常，等下一轮重试
        }
    }

    private val listener = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}

        override fun onError(error: Int) {
            // 没说话、没听清是最常见的情况，别当成故障，立刻接着听
            if (error == SpeechRecognizer.ERROR_NO_MATCH ||
                error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT ||
                error == SpeechRecognizer.ERROR_CLIENT
            ) {
                main.postDelayed({ listenOnce() }, 300)
                return
            }
            listenFailures++
            if (listenFailures < 6) {
                main.postDelayed({ listenOnce() }, 1200)
            } else {
                // 一直被系统拦住就歇一会儿再试，别死循环耗电
                listenFailures = 0
                hintText.text = "语音被系统拦住了，可以点圆钮，或连点两下屏幕问前面是什么"
                reportClient("voice_error", "code=$error src=$voiceSource")
                main.postDelayed({ listenOnce() }, 20000)
            }
        }

        override fun onPartialResults(partialResults: Bundle?) = handle(partialResults)

        override fun onResults(results: Bundle?) {
            handle(results)
            listenFailures = 0
            main.postDelayed({ listenOnce() }, 400)
        }

        private fun handle(bundle: Bundle?) {
            val list = bundle?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                ?: return
            val text = list.joinToString(" ")
            when {
                text.contains("这是什么") || text.contains("前面是什么") ||
                    text.contains("有什么") || text.contains("看看前面") ||
                    text.contains("看一下") || text.contains("什么东") -> {
                    requestDescribe()
                }
                text.contains("启动") || text.contains("开始") || text.contains("打开") -> {
                    if (!running) {
                        statusText.text = "语音指令：启动"
                        ensurePermission()
                    }
                }
                text.contains("关闭") || text.contains("停止") || text.contains("暂停") -> {
                    if (running) {
                        statusText.text = "语音指令：关闭"
                        stopStreaming()
                    }
                }
            }
        }
    }

    // ---------- 推流 ----------

    private fun ensurePermission() {
        if (hasPermission(Manifest.permission.CAMERA)) {
            startStreaming()
            return
        }
        pendingStart = true
        permissionRequest.launch(
            arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
        )
    }

    private fun serverUrl(): String =
        prefs.getString("server", DEFAULT_SERVER) ?: DEFAULT_SERVER

    /** 默认在手机上自己算；1.0 连电脑版装上就是连电脑，也能在设置里改 */
    private fun useComputer(): Boolean =
        prefs.getBoolean("use_pc", BuildConfig.DEFAULT_USE_PC)

    private fun startStreaming() {
        if (running) return
        if (useComputer()) {
            startRemote()
            statusText.text = "正在推流到 ${serverUrl()}"
            reportClient("stream_start", "url=${serverUrl()}")
        } else {
            if (!startLocal()) return
        }
        running = true
        updateButton()
        // 前台服务保活：按电源键熄屏后相机和识别都不断
        KeepAliveService.start(this)
        // 亮着的时候屏幕别自己黑掉
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        speakUi("已开始")
    }

    /**
     * 手机自己算：相机帧直接进 ONNX 模型，不联网。
     * 熄屏后照样跑，结果走内置音频播报。
     */
    private fun startLocal(): Boolean {
        val perception = try {
            LocalPerception(this)
        } catch (e: Exception) {
            statusText.text = "本地模型加载失败：${e.message}"
            announcer.say("本地识别启动失败")
            return false
        }
        local = perception
        frameErrors = 0
        streamer = CameraStreamer(
            this,
            alwaysOn,
            onBitmap = { bitmap, rotation ->
                try {
                    perception.setPitch(tilt.pitchDeg)
                    val json = perception.process(bitmap, rotation)
                    frameErrors = 0
                    runOnUiThread { handleResult(json) }
                } catch (e: Exception) {
                    // 单帧出错不打断后面的识别；连续出错说明是相机或模型卡死了，重启一次
                    frameErrors++
                    if (frameErrors >= 30) restartLocal()
                }
            }
        ).also { stream ->
            stream.onError = { msg -> runOnUiThread { statusText.text = msg } }
            // 推理本身就会卡住节奏，这里不要再多抽帧
            stream.targetFps = 10
            stream.start(previewView)
        }
        statusText.text = "本地识别 · 模型加载 ${perception.loadMs}ms"
        return true
    }

    /** 连续出错后的自恢复：把相机、模型整体重来一遍，用户不用管 */
    private fun restartLocal() {
        if (!running || restarting) return
        restarting = true
        frameErrors = 0
        statusText.text = "本地识别出错，正在重启…"
        reportClient("local_restart", "连续30帧异常")
        main.postDelayed({
            if (running) {
                stopStreaming(false)
                main.postDelayed({
                    restarting = false
                    startStreaming()
                }, 800)
            } else {
                restarting = false
            }
        }, 200)
    }

    private fun startRemote() {
        val url = serverUrl()

        // 断线会一直自己重连，这里只在第一次失败时提醒一次，不然会一直吵
        var warned = false
        socket = PerceptionSocket(url).also { s ->
            s.onResult = { json -> runOnUiThread { handleResult(json) } }
            s.onState = { state ->
                runOnUiThread {
                    statusText.text = "连接：$state"
                    if (state.startsWith("连接失败") && !warned) {
                        warned = true
                        speakUi("连不上服务器")
                    }
                    if (state == "已连接") warned = false
                }
            }
            s.connect()
        }

        streamer = CameraStreamer(
            this,
            alwaysOn,
            onFrame = { jpeg, rotation ->
                // 朝向变了就告诉服务端，让它把画面转正再识别
                if (rotation != lastRotation) {
                    lastRotation = rotation
                    socket?.sendConfig(
                        JSONObject().put("type", "config").put("rotation", rotation)
                    )
                }
                // 俯角变了 2 度以上就同步一次：服务端算距离要用它，不传就会一直按平视算
                val pitch = tilt.pitchDeg
                if (abs(pitch - lastPitchSent) > 2f) {
                    lastPitchSent = pitch
                    socket?.sendConfig(JSONObject().put("type", "config").put("pitch", pitch))
                }
                socket?.send(jpeg)
            }
        ).also { stream ->
            stream.onError = { msg -> runOnUiThread { statusText.text = msg } }
            stream.start(previewView)
        }
    }

    private fun stopStreaming(announce: Boolean = true) {
        running = false
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        KeepAliveService.stop(this)
        streamer?.stop()
        streamer = null
        local?.close()
        local = null
        socket?.close()
        socket = null
        speaker.stop()
        announcer.stopSpeaking()
        updateButton()
        statusText.text = "已停止"
        if (announce) speakUi("已暂停")
    }

    private fun handleResult(json: JSONObject) {
        val type = json.optString("type")

        // “这是什么”的答复（YOLO-World 单帧细看）
        if (type == "describe") {
            val text = json.optString("speech")
            speechText.text = text
            val tokens = tokensOf(json)
            if (tokens.isNotEmpty() && speaker.hasAll(tokens)) {
                speaker.play(tokens)
            } else {
                announcer.say(text)
            }
            statusText.text = "细看完成 · ${json.optInt("latency_ms")}ms"
            return
        }

        if (type != "perception") return
        overlayView.update(json)

        val speech = json.optString("speech")
        // 空表示这一路不用说话：界面上留个状态，免得以为坏了
        speechText.text = if (speech.isBlank()) "前方通畅（不重复播报）" else speech

        val alert = json.optJSONObject("alert")
        val level = alert?.optString("level") ?: "none"
        val pattern = alert?.optString("pattern") ?: "none"

        statusText.text = String.format(
            "%s帧率 %.1f · 耗时 %dms · 俯角 %d° · 风险 %s",
            if (json.optBoolean("local")) "本地 · " else "",
            json.optDouble("fps"), json.optInt("latency_ms"),
            tilt.displayPitch(), level
        )

        announcer.announce(speech, pattern, level, tokensOf(json))
    }

    private fun tokensOf(json: JSONObject): List<String> {
        val tokens = mutableListOf<String>()
        val parts: JSONArray? = json.optJSONArray("speech_parts")
        if (parts != null) {
            for (i in 0 until parts.length()) tokens.add(parts.optString(i))
        }
        return tokens
    }

    /** 说“这是什么”：拿当前这一帧跑一次细看，不加任何按钮 */
    private fun requestDescribe() {
        if (!running) {
            // 还没开始就先开始，等首帧到了再细看，省得让用户再摸一次按钮
            ensurePermission()
            main.postDelayed({ if (running) requestDescribe() }, 2600)
            return
        }
        val now = System.currentTimeMillis()
        if (now - lastDescribeAt < 4000) return
        lastDescribeAt = now
        statusText.text = "细看中…"
        reportClient("describe_request", "rotation=$lastRotation")

        val perception = local
        if (perception != null) {
            // 本地细看：门槛放低一点再跑一次；认不出就把这一帧交给云端
            Thread {
                val json = try {
                    perception.describe()
                } catch (e: Exception) {
                    null
                }
                if (json == null) return@Thread
                val found = json.optJSONArray("objects")?.length() ?: 0
                if (found > 0) {
                    runOnUiThread { handleResult(json) }
                } else {
                    // 本地认不出（眼镜、门这类）：不先念"没看清"，直接问云端
                    askCloud()
                }
            }.start()
            return
        }
        socket?.sendConfig(JSONObject().put("type", "describe"))
    }

    /** 云端细看：手机上填了 Key 就直连，不填就走电脑端转发 */
    private fun askCloud(question: String = "这是什么") {
        val key = prefs.getString("cloud_key", "")?.trim().orEmpty()
        if (key.isNotEmpty()) {
            askCloudDirect(key, question)
            return
        }
        statusText.text = "问云端中…"
        reportClient("cloud_ask", question)
        val base = serverUrl().replace("ws://", "http://").substringBefore("/ws")
        Thread {
            try {
                val body = JSONObject().put("question", question).toString()
                    .toRequestBody("application/json".toMediaType())
                val request = Request.Builder().url("$base/api/ask").post(body).build()
                val client = OkHttpClient.Builder()
                    .callTimeout(60, java.util.concurrent.TimeUnit.SECONDS).build()
                val response = client.newCall(request).execute()
                val text = response.body?.string() ?: ""
                response.close()
                val json = JSONObject(text)
                runOnUiThread { handleCloudAnswer(json) }
            } catch (e: Exception) {
                runOnUiThread {
                    statusText.text = "云端连不上（电脑端没开或没联网）"
                    speakUi("没看清前面的东西")
                }
            }
        }.start()
    }

    /** 手机直连云端：电脑开不开都不影响，语音由云端一起返回 */
    private fun askCloudDirect(key: String, question: String) {
        val frame = local?.snapshotForCloud()
        if (frame == null) {
            speakUi("没看清前面的东西")
            return
        }
        statusText.text = "手机直连云端…"
        reportClient("cloud_ask_direct", question)
        Thread {
            val answer = CloudClient(key).ask(frame, question)
            runOnUiThread {
                if (answer.error.isNotEmpty()) {
                    statusText.text = "云端失败"
                    speechText.text = answer.error
                    speakUi("没看清前面的东西")
                    return@runOnUiThread
                }
                statusText.text = "云端回答（手机直连）"
                if (answer.text.isNotBlank()) speechText.text = answer.text
                if (answer.audio != null) {
                    speaker.playWav(answer.audio)
                } else if (answer.text.isNotBlank()) {
                    // 云端没给语音就试系统引擎；这台机器没有引擎时至少文字还在
                    announcer.say(answer.text)
                }
            }
        }.start()
    }

    private fun handleCloudAnswer(json: JSONObject) {
        val text = json.optString("speech")
        if (text.isNotBlank()) speechText.text = text
        statusText.text = if (json.optBoolean("cloud")) "云端回答" else "云端不可用"
        val audio = json.optString("audio")
        if (audio.isNotEmpty()) {
            speaker.playWav(android.util.Base64.decode(audio, android.util.Base64.DEFAULT))
        } else {
            // 没合成出声音（多半是还没填 Key）：至少给一句能出声的反馈，原因写在界面上
            speakUi("没看清前面的东西")
        }
    }

    private fun showSettings() {
        speaker.stop()
        announcer.stopSpeaking()

        val input = EditText(this).apply {
            setText(serverUrl())
            hint = "ws://192.168.1.10:8765/ws/stream"
            setPadding(48, 36, 48, 36)
        }
        val usePc = android.widget.CheckBox(this).apply {
            text = "用电脑识别（更准，需要连上电脑）"
            isChecked = useComputer()
            setPadding(48, 24, 48, 12)
        }
        val keyInput = EditText(this).apply {
            setText(prefs.getString("cloud_key", ""))
            hint = "云端 API Key（可留空；填了手机不连电脑也能问云端）"
            setPadding(48, 24, 48, 36)
        }
        val box = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            addView(usePc)
            addView(input)
            addView(keyInput)
        }

        AlertDialog.Builder(this)
            .setTitle("赛博导盲犬 ${BuildConfig.VERSION_NAME} · 感知方式")
            .setView(box)
            .setPositiveButton("保存") { _, _ ->
                prefs.edit()
                    .putString("server", input.text.toString().trim())
                    .putString("cloud_key", keyInput.text.toString().trim())
                    .putBoolean("use_pc", usePc.isChecked)
                    .apply()
                speakUi("已暂停")
                if (running) {
                    stopStreaming(false)
                    startStreaming()
                }
            }
            .setNegativeButton("取消", null)
            .setNeutralButton("试听语音") { _, _ -> speaker.play(listOf("前方暂时没有障碍")) }
            .show()
    }

    companion object {
        private const val DEFAULT_SERVER = "ws://192.168.1.100:8765/ws/stream"
        /** 装的是哪个包（赛博导盲犬 1.0 连电脑 / 2.0 离线），服务端日志里一眼能看出来 */
        private val BUILD_TAG = "v" + BuildConfig.VERSION_NAME
    }
}
