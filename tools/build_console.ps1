# 重新编译「赛博导盲犬-服务.exe」。不需要装 Visual Studio，用系统自带的 csc。
# 用法：在 guide-vision 目录里执行 powershell -ExecutionPolicy Bypass -File tools\build_console.ps1
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $csc)) { throw "找不到 csc.exe，这台机器可能没装 .NET Framework 4.x" }

$src = Join-Path $PSScriptRoot "ServiceConsole.cs"
$tmp = Join-Path $root "GuideVisionService.exe"
$dst = Join-Path $root "赛博导盲犬-服务.exe"

& $csc /nologo /target:winexe /codepage:65001 /optimize+ /out:"$tmp" `
    /r:System.dll /r:System.Core.dll /r:System.Windows.Forms.dll /r:System.Drawing.dll "$src"
if ($LASTEXITCODE -ne 0) { throw "编译失败，退出码 $LASTEXITCODE" }

if (Test-Path $dst) { Remove-Item $dst -Force }
Move-Item $tmp $dst -Force
Write-Output ("已生成 " + $dst)
