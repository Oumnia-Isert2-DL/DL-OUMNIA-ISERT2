[CmdletBinding()]
param([ValidateRange(1,65535)][int]$Port = 8769)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$frontend = Join-Path $PSScriptRoot 'app\frontend'
if (!(Test-Path -LiteralPath $python)) { throw 'Create the project .venv first. See app/README.md.' }
Push-Location $PSScriptRoot
try {
    & $python -c 'import fastapi, uvicorn, pydantic, torchvision, PIL, scipy.ndimage, numba'
    if ($LASTEXITCODE -ne 0) { throw 'Missing Python dependencies. Follow the initial installation in app/README.md.' }
    $builtIndex = Join-Path $frontend 'dist\index.html'
    $currentUi = (Test-Path -LiteralPath $builtIndex) -and
        (Select-String -LiteralPath $builtIndex -Pattern 'name="studio-version" content="3.0.5"' -SimpleMatch -Quiet)
    if (!$currentUi) {
        if (!(Test-Path -LiteralPath (Join-Path $frontend 'node_modules\vite'))) {
            throw 'Install frontend dependencies with npm.cmd ci --prefix app/frontend.'
        }
        & npm.cmd --prefix $frontend run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    }
    Write-Host "5G Planning Studio | http://127.0.0.1:$Port | Ctrl+C to shut down"
    & $python -m uvicorn app.backend.main:app --host 127.0.0.1 --port $Port --workers 1
    if ($LASTEXITCODE -notin @(0, 130, -1073741510)) { throw "Studio stopped with an error. Check the server output and whether port $Port is in use." }
} finally {
    Pop-Location
}
