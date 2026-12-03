# One-shot reproducible pipeline for the XAUUSD M5 dataset.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1

# Native tools sometimes print warnings to stderr; do not treat that as fatal.
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $PSScriptRoot          # xauusd_dataset
$repo = Split-Path -Parent $here                  # dukas
$py = Join-Path $repo ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) { throw "venv not found at $py" }
Push-Location $here
try {
    Write-Host "== 1/6 acquire raw pages ==" -ForegroundColor Cyan
    & $py scripts\acquire_dukascopy.py --workers 6
    if ($LASTEXITCODE -ne 0) { throw "acquisition failed ($LASTEXITCODE)" }

    Write-Host "== 2/6 build parquet/csv/sqlite ==" -ForegroundColor Cyan
    & $py scripts\build_dataset.py
    if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }

    Write-Host "== 3/6 validate ==" -ForegroundColor Cyan
    & $py scripts\validate.py
    if ($LASTEXITCODE -ne 0) { throw "validation failed ($LASTEXITCODE)" }

    Write-Host "== 4/6 metadata ==" -ForegroundColor Cyan
    & $py scripts\make_metadata.py
    if ($LASTEXITCODE -ne 0) { throw "metadata failed ($LASTEXITCODE)" }

    Write-Host "== 5/6 reports ==" -ForegroundColor Cyan
    & $py scripts\make_reports.py
    if ($LASTEXITCODE -ne 0) { throw "reports failed ($LASTEXITCODE)" }

    Write-Host "== 6/6 independent verification ==" -ForegroundColor Cyan
    & $py scripts\verify_outputs.py
    if ($LASTEXITCODE -ne 0) { throw "verification failed ($LASTEXITCODE)" }

    if (Get-Command py -ErrorAction SilentlyContinue) {
        $versions = (py -0 2>$null) -join "`n"
        if ($versions -match "3\.13") {
            Write-Host "== optional MT5 cross-check ==" -ForegroundColor Cyan
            py -3.13 scripts\mt5_dump.py
            if ($LASTEXITCODE -eq 0) {
                & $py scripts\crosscheck_mt5.py
                if ($LASTEXITCODE -ne 0) { throw "cross-check failed ($LASTEXITCODE)" }
            }
        }
    }

    Write-Host "done" -ForegroundColor Green
    exit 0
}
catch {
    Write-Host "PIPELINE FAILED: $_" -ForegroundColor Red
    exit 1
}
finally {
    Pop-Location
}
