# 编译「赛博导盲犬-训练.exe」。不需要装 Visual Studio，用系统自带 csc。
# 用法：powershell -ExecutionPolicy Bypass -File tools\build_train.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $csc)) { throw "找不到 csc.exe，这台机器可能没装 .NET Framework 4.x" }

$src = Join-Path $PSScriptRoot "TrainConsole.cs"
$icon = Join-Path $PSScriptRoot "train.ico"
$tmp = Join-Path $root "GuideVisionTrain.exe"
$dst = Join-Path $root "赛博导盲犬-训练.exe"

& $csc /nologo /target:winexe /codepage:65001 /optimize+ /out:"$tmp" `
    /win32icon:"$icon" `
    /r:System.dll /r:System.Core.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll "$src"
if ($LASTEXITCODE -ne 0) { throw "编译失败，退出码 $LASTEXITCODE" }

if (Test-Path $dst) { Remove-Item $dst -Force }
Move-Item $tmp $dst -Force
Write-Output ("已生成 " + $dst)
