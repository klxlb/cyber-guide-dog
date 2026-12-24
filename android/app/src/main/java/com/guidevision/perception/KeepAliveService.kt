package com.guidevision.perception

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat

/**
 * 只干一件事：让系统把本应用当成“前台服务”，这样按电源键熄屏后
 * 相机和推流不会被系统收走。里面不放业务逻辑，出问题也不影响识别本身。
 */
class KeepAliveService : Service() {

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        try {
            val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                manager.createNotificationChannel(
                    NotificationChannel(CHANNEL, "感知服务", NotificationManager.IMPORTANCE_LOW)
                        .apply { setShowBadge(false) }
                )
            }
            val notification = NotificationCompat.Builder(this, CHANNEL)
                .setContentTitle("导盲感知运行中")
                .setContentText("正在识别前方，可以熄屏")
                .setSmallIcon(R.mipmap.ic_launcher)
                .setOngoing(true)
                .setSilent(true)
                .build()
            val type = when {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.R -> {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA or
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                }
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q ->
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
                else -> 0
            }
            ServiceCompat.startForeground(this, NOTIFY_ID, notification, type)
        } catch (e: Exception) {
            // 个别机型不让起前台服务，那就退回普通后台，至少不影响当前会话
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int = START_STICKY

    override fun onDestroy() {
        try {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        } catch (e: Exception) {
            // 已经停了就忽略
        }
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "guidevision-live"
        private const val NOTIFY_ID = 8771

        fun start(context: Context) {
            try {
                val intent = Intent(context, KeepAliveService::class.java)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(intent)
                } else {
                    context.startService(intent)
                }
            } catch (e: Exception) {
                // 起不来就算了，主流程继续
            }
        }

        fun stop(context: Context) {
            try {
                context.stopService(Intent(context, KeepAliveService::class.java))
            } catch (e: Exception) {
                // 忽略
            }
        }
    }
}
