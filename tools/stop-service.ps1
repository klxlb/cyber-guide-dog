$ErrorActionPreference = "Continue"
$conns = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
if (-not $conns) {
  Write-Host "no service on port 8765."
  exit 0
}
$pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
foreach ($procId in $pids) {
  try {
    Stop-Process -Id $procId -Force -ErrorAction Stop
    Write-Host "stopped process $procId"
  }
  catch {
    Write-Host "failed to stop $procId : $($_.Exception.Message)"
  }
}
Start-Sleep -Milliseconds 500
if (Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue) {
  Write-Host "warning: port 8765 is still in use"
} else {
  Write-Host "service stopped."
}
