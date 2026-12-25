$ErrorActionPreference = "Stop"

$python = $null

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $python = "py -3.12"
    }
}

if (-not $python -and (Get-Command python -ErrorAction SilentlyContinue)) {
    & python --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        $python = "python"
    }
}

if (-not $python) {
    throw "Python 3.12 was not found. Install it with: winget install --id Python.Python.3.12 -e"
}

if ($python -eq "py -3.12") {
    py -3.12 -m pip install --upgrade pip
    py -3.12 -m pip install -r requirements.txt
    py -3.12 -m PyInstaller --noconfirm --clean MicroplasticAnalyzer.spec
}
else {
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m PyInstaller --noconfirm --clean MicroplasticAnalyzer.spec
}

Write-Host ""
Write-Host "Desktop build completed:"
Write-Host "dist\MicroplasticAnalyzer.exe"
