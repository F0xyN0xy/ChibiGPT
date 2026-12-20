param(
    [string]$ModelConfig = "configs/small.json",
    [string]$DataDir = "data/processed",
    [int]$EffectiveBatchSize = 64,
    [int]$WarmupSteps = 3,
    [int]$BenchmarkSteps = 10,
    [string]$CandidateBatchSizes = "",
    [string]$Device = "auto",
    [string]$MaxVramFraction = "0.90"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    $Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Python)) {
        $Python = (Get-Command python -ErrorAction Stop).Source
    }

    $Arguments = @(
        "-m", "src.benchmark",
        "--model-config", $ModelConfig,
        "--data-dir", $DataDir,
        "--effective-batch-size", "$EffectiveBatchSize",
        "--warmup-steps", "$WarmupSteps",
        "--benchmark-steps", "$BenchmarkSteps",
        "--device", $Device,
        "--max-vram-fraction", "$MaxVramFraction"
    )
    if ($CandidateBatchSizes) {
        $Arguments += @("--candidate-batch-sizes", $CandidateBatchSizes)
    }

    Write-Host "Starting ChibiGPT hardware benchmark..." -ForegroundColor Cyan
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Benchmark failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
