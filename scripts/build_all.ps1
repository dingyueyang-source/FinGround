# Full build on Windows: SEC dev index first (fast), then the main index (SEC + FinanceBench).
# Both share the embedding cache, so the second build only embeds the FinanceBench chunks.
# Run it alone: embedding ~54k chunks on CPU takes ~1 h and needs a few GB of free RAM.
# Usage (from the FinGround_rag folder):
#   powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1            # both indexes
#   powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1 -MainOnly  # main index only
param([switch]$MainOnly)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONIOENCODING = "utf-8"
$env:TQDM_DISABLE = "1"
$env:HF_HUB_OFFLINE = "1"
if (-not $env:FINGROUND_TORCH_THREADS) { $env:FINGROUND_TORCH_THREADS = "6" }
New-Item -ItemType Directory -Force logs | Out-Null

if (-not $MainOnly) {
    $env:FINGROUND_INDEX_NAME = "finground_sec_dev"
    .venv\Scripts\python.exe -I scripts\build_index.py --datasets sec_edgar *> logs\build_sec_dev.log
    "sec_dev exit=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append logs\build_status.txt
}
$env:FINGROUND_INDEX_NAME = "finground_main"
.venv\Scripts\python.exe -I scripts\build_index.py --datasets sec_edgar financebench *> logs\build_main.log
"main exit=$LASTEXITCODE $(Get-Date -Format s)" | Out-File -Append logs\build_status.txt
