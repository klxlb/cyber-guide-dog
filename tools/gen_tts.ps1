# 用系统中文语音（Microsoft Huihui）把播报词合成成小音频，打进 APK。
# 这样盲人手机上没装任何语音引擎时，App 也能自己念出来。
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech

$root = Split-Path -Parent $PSScriptRoot
$tokenFile = Join-Path $root "tools\tts_tokens.json"
$outDir = Join-Path $root "android\app\src\main\assets\tts"
if (Test-Path $outDir) { Remove-Item $outDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$data = Get-Content $tokenFile -Raw -Encoding UTF8 | ConvertFrom-Json
$all = @()
$all += $data.tokens
$all += $data.ui

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$zh = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like "zh-*" } | Select-Object -First 1
if (-not $zh) { throw "系统里没有中文语音，无法生成离线语音包" }
$synth.SelectVoice($zh.VoiceInfo.Name)
# 语速：-10~+10，0 是正常。走路时听的人没有余裕等，6 接近正常语速的 1.6 倍。
# 片段首尾的静音由 tools\trim_tts.py 再裁一遍，拼接时才不会一顿一顿的。
$synth.Rate = 6

$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$manifest = @{}
$i = 0
foreach ($t in $all) {
    $name = "t{0:d3}.wav" -f $i
    $path = Join-Path $outDir $name
    $synth.SetOutputToWaveFile($path, $fmt)
    $synth.Speak($t)
    $synth.SetOutputToNull()
    $manifest[$t] = $name
    $i++
}
$synth.Dispose()

$manifest | ConvertTo-Json -Compress | Set-Content -Path (Join-Path $outDir "manifest.json") -Encoding UTF8

$size = (Get-ChildItem $outDir | Measure-Object Length -Sum).Sum
Write-Output ("生成 {0} 段, 共 {1:N1} MB" -f $i, ($size / 1MB))
