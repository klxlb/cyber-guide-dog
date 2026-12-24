# 启动赛博导盲犬电脑端服务（局域网内手机可访问）
# 用法：右键“使用 PowerShell 运行”，或直接双击 启动服务.bat
param(
    [int]$Port = 8765
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "找不到虚拟环境，请先创建 .venv 并安装依赖"
    exit 1
}

$logs = Join-Path $root "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$logFile = Join-Path $logs ("service-{0}.log" -f (Get-Date -Format "yyyyMMdd"))

$ip = (Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1).IPAddress

Write-Host "本机访问: http://127.0.0.1:$Port"
Write-Host "手机访问: http://${ip}:$Port  (需同一局域网)"
Write-Host "推流地址: ws://${ip}:$Port/ws/stream"
Write-Host "日志文件: $logFile"
Write-Host ""

# 已经有一个在跑就直接说清楚，免得再起一个撞端口报一堆看不懂的错
try {
    $alive = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -TimeoutSec 3
    Write-Host "服务已经在运行中（已处理 $($alive.frames) 帧，帧率 $([math]::Round($alive.fps,1))）"
    Write-Host "不需要再启动一次。要重启请先运行 停止服务.bat。"
    Read-Host "按回车关闭这个窗口"
    exit 0
} catch {
    # 没在跑，继续正常启动
}

Set-Location $root
# uvicorn 的日志是从 stderr 出来的，PowerShell 默认会把它们当“错误”画成红色，
# 其实服务是好的。这里统一转成普通文字显示，同时写进日志文件。
& $py -m uvicorn app.main:app --host 0.0.0.0 --port $Port 2>&1 |
    ForEach-Object {
        $line = [string]$_
        Write-Host $line
        Add-Content -Path $logFile -Value $line
    }
