$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$backendDir = Join-Path $projectRoot "backend"
$frontendDir = Join-Path $projectRoot "frontend"

$pythonCandidates = @(Get-Command python -All -CommandType Application -ErrorAction SilentlyContinue | Where-Object { $_.Source -and (Test-Path -LiteralPath $_.Source -PathType Leaf) } | Sort-Object { $_.Source -like '*\Microsoft\WindowsApps\*' })
$pythonCommand = $null
foreach ($candidate in $pythonCandidates) {
    & $candidate.Source --version *> $null
    if ($LASTEXITCODE -eq 0) {
        $pythonCommand = $candidate
        break
    }
}
if (-not $pythonCommand) {
    throw "Python tidak ditemukan atau tidak dapat dijalankan. Periksa instalasi Python dan PATH."
}
$npmCandidates = @(Get-Command npm -All -CommandType Application -ErrorAction SilentlyContinue | Where-Object { $_.Source -and (Test-Path -LiteralPath $_.Source -PathType Leaf) })
$npmCommand = $null
foreach ($candidate in $npmCandidates) {
    & $candidate.Source --version *> $null
    if ($LASTEXITCODE -eq 0) {
        $npmCommand = $candidate
        break
    }
}
if (-not $npmCommand) {
    throw "npm tidak ditemukan atau tidak dapat dijalankan. Install Node.js LTS lalu periksa PATH."
}

$env:TF_NUM_INTRAOP_THREADS = "2"
$env:TF_NUM_INTEROP_THREADS = "2"
$env:TF_CPP_MIN_LOG_LEVEL = "2"

Write-Host "Memeriksa dependency backend..."
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $pythonCommand.Source -c "import fastapi, uvicorn, sqlalchemy, faiss, tensorflow" *> $null
$dependencyCheckExitCode = $LASTEXITCODE
$ErrorActionPreference = $previousErrorActionPreference
if ($dependencyCheckExitCode -ne 0) {
    Write-Host "Menginstall dependency backend (proses pertama bisa memerlukan waktu)..."
    & $pythonCommand.Source -m pip install -r (Join-Path $backendDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Instalasi dependency backend gagal. Periksa pesan error di atas."
    }
}

if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
    Write-Host "Menginstall dependency frontend..."
    Push-Location $frontendDir
    try {
        & $npmCommand.Source install
        if ($LASTEXITCODE -ne 0) {
            throw "Instalasi dependency frontend gagal."
        }
    }
    finally {
        Pop-Location
    }
}

Start-Process -FilePath $pythonCommand.Source -ArgumentList @("-m", "uvicorn", "app.main:app", "--app-dir", $backendDir, "--host", "127.0.0.1", "--port", "8000") -WorkingDirectory $projectRoot
$npmLauncher = if ($npmCommand.Source -match '\.(cmd|bat)$') { $env:ComSpec } else { $npmCommand.Source }
$npmArguments = if ($npmCommand.Source -match '\.(cmd|bat)$') { @("/c", "`"$($npmCommand.Source)`" run dev --host 127.0.0.1") } else { @("run", "dev", "--", "--host", "127.0.0.1") }
Start-Process -FilePath $npmLauncher -ArgumentList $npmArguments -WorkingDirectory $frontendDir
Write-Host "Backend dan frontend sedang dijalankan."
Write-Host "Tampilan aplikasi: http://localhost:5173"
Write-Host "Dokumentasi API:   http://localhost:8000/docs"
Start-Sleep -Seconds 4
Start-Process "http://localhost:5173"
