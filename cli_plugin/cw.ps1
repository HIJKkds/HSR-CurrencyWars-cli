param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CliArgs
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$pluginDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:CW_APP_DIR) {
    $env:CW_APP_DIR = Join-Path (Split-Path -Parent $pluginDir) "autochess"
}
$pyBin = if ($env:CW_PYTHON) { $env:CW_PYTHON } else { Join-Path (Split-Path -Parent $pluginDir) "YOLO\.venv\Scripts\python.exe" }
if (-not (Test-Path $pyBin)) { $pyBin = "python" }
$bridgePy = Join-Path $pluginDir "bridge.py"
& $pyBin $bridgePy @CliArgs
exit $LASTEXITCODE
