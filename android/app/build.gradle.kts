plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.guidevision.perception"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.guidevision.perception"
        minSdk = 26
        targetSdk = 35
        versionCode = 6
        versionName = "4.2"

        // 现在只有一个版本：手机上自己算。设置里仍可切到"用电脑识别"，
        // 但不用再单独出一个连电脑的包——两个包代码完全一样。
        buildConfigField("boolean", "DEFAULT_USE_PC", "false")
        resValue("string", "app_name", "赛博导盲犬 4.2")

        // onnxruntime 带四种架构的动态库，只留手机用的 arm64，包体小一半多
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildFeatures {
        buildConfig = true
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    // 模型要以原始大小打进包，压缩后再解压会拖慢启动
    androidResources {
        noCompress += "onnx"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-ktx:1.9.3")

    val cameraX = "1.4.0"
    implementation("androidx.camera:camera-core:$cameraX")
    implementation("androidx.camera:camera-camera2:$cameraX")
    implementation("androidx.camera:camera-lifecycle:$cameraX")
    implementation("androidx.camera:camera-view:$cameraX")

    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    // 手机上自己跑检测，不连电脑
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
