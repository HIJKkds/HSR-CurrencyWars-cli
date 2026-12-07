$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$pluginDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:CW_APP_DIR) {
    $env:CW_APP_DIR = Join-Path (Split-Path -Parent $pluginDir) "autochess"
}
$pyBin = if ($env:CW_PYTHON) { $env:CW_PYTHON } else { Join-Path (Split-Path -Parent $pluginDir) "YOLO\.venv\Scripts\python.exe" }
if (-not (Test-Path $pyBin)) { $pyBin = "python" }
$bridgePy = Join-Path $pluginDir "bridge.py"
$needsStdin = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq "--stdin" -or ($args[$i] -eq "--json" -and ($i + 1) -lt $args.Count -and $args[$i + 1] -eq "-")) {
        $needsStdin = $true
        break
    }
}
if ($needsStdin) {
    $input | & $pyBin $bridgePy @args
} else {
    & $pyBin $bridgePy @args
}
exit $LASTEXITCODE
