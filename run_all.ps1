# Assignment 4: full pipeline in one command (timing benchmark -> 18 trainings -> testing -> efficiency).
#
#   powershell -ExecutionPolicy Bypass -File D:\AML_assignment4\run_all.ps1
#
# Safe to re-run at any time: the benchmark is skipped once configs\budget.json exists, finished trainings are
# skipped, an interrupted training continues from its resume checkpoint, and testing is repeated (overwrites results).
# Progress: logs\queue.log (one line per run), logs\train\<model>_<dataset>.log (details), logs\queue_status.json.

$ErrorActionPreference = "Stop"
$py = "D:\Programs\MiniConda\envs\aml4\python.exe"
Set-Location D:\AML_assignment4
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Step($title, $script) {
    Write-Host ""
    Write-Host "=== $title  ($(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))" -ForegroundColor Cyan
    & $py $script @args
    if ($LASTEXITCODE -ne 0) { throw "$title failed (exit code $LASTEXITCODE)" }
}

if (-not (Test-Path configs\budget.json)) {
    Step "1/4 Timing benchmark (~1 h)" scripts\benchmark.py
} else {
    Write-Host "=== 1/4 Timing benchmark: already done (configs\budget.json)" -ForegroundColor Cyan
    & $py scripts\benchmark.py --reuse
}
Step "2/4 Training queue: 18 runs (~3 days)" scripts\run_queue.py
Step "3/4 Testing on the official test sets" scripts\test_models.py
Step "4/4 Parameters, FLOPs, runtime" scripts\measure_complexity.py
Write-Host ""
Write-Host "=== ALL DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): results\test_summary.csv, results\complexity.csv" -ForegroundColor Green
