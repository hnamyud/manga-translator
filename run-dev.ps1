[CmdletBinding()]
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
$FrontendRoot = Join-Path $ProjectRoot "frontend"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $FrontendRoot)) {
    throw "Không tìm thấy thư mục frontend: $FrontendRoot"
}

if (-not (Test-Path (Join-Path $FrontendRoot "package.json"))) {
    throw "Không tìm thấy frontend/package.json"
}

if (-not (Test-Path (Join-Path $FrontendRoot "node_modules"))) {
    throw "Chưa có frontend/node_modules. Hãy chạy 'npm install' trong thư mục frontend trước."
}

if (Test-Path $VenvPython) {
    $PythonCommand = "& '$VenvPython' -m uvicorn backend.main:app"
} else {
    $PythonCommand = "py -3.11 -m uvicorn backend.main:app"
}

$BackendCommand = @"
Set-Location -LiteralPath '$ProjectRoot'
`$env:MANGA_BACKEND_PORT = '$BackendPort'
`$env:MANGA_FRONTEND_ORIGIN = 'http://localhost:$FrontendPort'
Write-Host 'Starting MangaTranslator backend on http://127.0.0.1:$BackendPort ...' -ForegroundColor Cyan
$PythonCommand --reload --host 127.0.0.1 --port $BackendPort
Write-Host 'Backend stopped. Press Enter to close this window.' -ForegroundColor Yellow
Read-Host
"@

$FrontendCommand = @"
Set-Location -LiteralPath '$FrontendRoot'
`$env:NEXT_PUBLIC_API_URL = 'http://127.0.0.1:$BackendPort'
Write-Host 'Starting MangaTranslator frontend on http://localhost:$FrontendPort ...' -ForegroundColor Green
npm run dev -- --hostname localhost --port $FrontendPort
Write-Host 'Frontend stopped. Press Enter to close this window.' -ForegroundColor Yellow
Read-Host
"@

Start-Process powershell.exe -WorkingDirectory $ProjectRoot -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy",
    "Bypass",
    "-Command",
    $BackendCommand
)

Start-Process powershell.exe -WorkingDirectory $FrontendRoot -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy",
    "Bypass",
    "-Command",
    $FrontendCommand
)

Write-Host "Đã khởi động BE và FE trong hai cửa sổ PowerShell riêng." -ForegroundColor Green
Write-Host "Backend:  http://127.0.0.1:$BackendPort/docs"
Write-Host "Frontend: http://localhost:$FrontendPort"

$BackendHealthUrl = "http://127.0.0.1:$BackendPort/api/health"
$FrontendUrl = "http://localhost:$FrontendPort"
$Deadline = (Get-Date).AddSeconds(60)
$BackendReady = $false
$FrontendReady = $false

Write-Host "Đang chờ backend và frontend sẵn sàng..." -ForegroundColor Cyan
while ((-not $BackendReady -or -not $FrontendReady) -and (Get-Date) -lt $Deadline) {
    if (-not $BackendReady) {
        try {
            $BackendReady = (Invoke-WebRequest -Uri $BackendHealthUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200
        } catch {
            $BackendReady = $false
        }
    }
    if (-not $FrontendReady) {
        try {
            $FrontendReady = (Invoke-WebRequest -Uri $FrontendUrl -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200
        } catch {
            $FrontendReady = $false
        }
    }
    if (-not $BackendReady -or -not $FrontendReady) {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $BackendReady -or -not $FrontendReady) {
    $Unavailable = @()
    if (-not $BackendReady) { $Unavailable += $BackendHealthUrl }
    if (-not $FrontendReady) { $Unavailable += $FrontendUrl }
    throw "Không thể mở trình duyệt: server chưa sẵn sàng sau 60 giây: $($Unavailable -join ', '). Xem log trong hai cửa sổ PowerShell."
}

Start-Process $FrontendUrl
Write-Host "Đã mở $FrontendUrl trong trình duyệt mặc định." -ForegroundColor Green
