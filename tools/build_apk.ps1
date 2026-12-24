# 打 APK。放在 tools 下，路径全部按脚本位置推出来，换台电脑也能直接用。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File tools\build_apk.ps1
#
# 需要的东西（放在项目同级目录的 gv-build 里，或用 GV_BUILD_HOME 指过去）：
#   gv-build\jdk     JDK 17
#   gv-build\sdk     Android SDK（platforms\android-35、build-tools、platform-tools）
#   gv-build\gradle  Gradle 8.9
param(
    [string]$ToolHome = $env:GV_BUILD_HOME
)

$ErrorActionPreference = "Continue"
$projRoot = Split-Path -Parent $PSScriptRoot
if (-not $ToolHome) { $ToolHome = Join-Path (Split-Path -Parent $projRoot) "gv-build" }

function Say($m) { Write-Output ("[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m) }

if (-not (Test-Path (Join-Path $ToolHome "sdk"))) {
    Write-Output "找不到 Android SDK：$ToolHome\sdk"
    Write-Output "要么把它放到项目同级的 gv-build 目录下，要么设置环境变量 GV_BUILD_HOME"
    exit 1
}

$work = Join-Path $ToolHome "android"
$src = Join-Path $projRoot "android"

if (Test-Path $work) { Remove-Item $work -Recurse -Force }
Say "同步源码"
Copy-Item -Path $src -Destination $work -Recurse -Force
$stale = Join-Path $work "app\build"
if (Test-Path $stale) { Remove-Item $stale -Recurse -Force }

# local.properties 里的路径要写成用正斜杠转义过的，冒号前加反斜杠
$sdkPath = (Join-Path $ToolHome "sdk") -replace "\\", "/"
$sdkLine = "sdk.dir=" + ($sdkPath -replace ":", "\:")
Set-Content -Path (Join-Path $work "local.properties") -Value $sdkLine -Encoding ASCII

# JDK / Gradle 的版本号不写死，按目录实际内容找，别人装的版本不一样也能跑
$jdkDir = Get-ChildItem (Join-Path $ToolHome "jdk") -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName "bin\javac.exe") } |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $jdkDir) {
    Write-Output "找不到 JDK：$ToolHome\jdk 下没有带 bin\javac.exe 的目录"
    exit 1
}
$env:JAVA_HOME = $jdkDir.FullName
$env:ANDROID_HOME = Join-Path $ToolHome "sdk"
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME

$gradleBat = Get-ChildItem (Join-Path $ToolHome "gradle") -Recurse -Filter "gradle.bat" -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not $gradleBat) {
    Write-Output "找不到 gradle.bat：$ToolHome\gradle 下没有"
    exit 1
}
$gradle = $gradleBat.FullName

Say "开始构建"
$log = Join-Path $env:TEMP "gv_gradle.log"
& $gradle -p $work assembleDebug --no-daemon --console=plain > $log 2>&1
Say "gradle exit=$LASTEXITCODE"
if ($LASTEXITCODE -ne 0) {
    Get-Content $log | Select-String -Pattern "error:|e: |FAILURE|Exception" |
        Select-Object -First 25 | ForEach-Object { Say "  $_" }
    exit 1
}

# 版本号从 build.gradle.kts 里读，改版本时不用同时改两个地方
$ver = (Select-String -Path (Join-Path $src "app\build.gradle.kts") -Pattern 'versionName\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
$apk = Join-Path $work "app\build\outputs\apk\debug\app-debug.apk"
if (-not (Test-Path $apk)) {
    Say "没有产物：$apk"
    exit 1
}
$dst = Join-Path $projRoot ("赛博导盲犬-{0}.apk" -f $ver)
Copy-Item $apk $dst -Force
Say ("已生成 {0}  {1:N1} MB" -f (Split-Path -Leaf $dst), ((Get-Item $dst).Length / 1MB))
