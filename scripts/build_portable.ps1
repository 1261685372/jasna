# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

# Builds the fully offline portable jasna package for Windows 10 + NVIDIA V100 (sm_70).
#
# Source-mode layout (no Nuitka): python.exe + Lib\ at the package root, site-packages
# copied from the dev venv, the jasna source package beside the interpreter, assets/ and
# tools/ next to it, and six runtime weights in model_weights/. The launcher .bat files
# cd to the package root first: in non-frozen mode model_weights/ resolves CWD-relative
# (engine_paths.model_weights_dir) and ffmpeg/ffprobe are found via shutil.which, so the
# root must be the working directory and tools/ must be on PATH.
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\build_portable.ps1 [-Staging <dir>]
[CmdletBinding()]
param(
    [string]$Repo = "d:\src\jasna",
    [string]$PythonBase = "C:\Users\12616\AppData\Local\Programs\Python\Python312",
    [string]$Staging = "D:\src\jasna-portable\jasna-portable"
)

$ErrorActionPreference = "Stop"

function Invoke-Robocopy {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [string[]]$ExtraArgs = @()
    )
    if (-not (Test-Path $Source)) { throw "Missing source: $Source" }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $arguments = @($Source, $Destination, "/E", "/NFL", "/NDL", "/NJH", "/NP", "/R:1", "/W:1") + $ExtraArgs
    & robocopy.exe @arguments | Out-Null
    # robocopy exit codes 0-7 are success (files copied / extras present); >= 8 is failure.
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed (exit $LASTEXITCODE): $Source -> $Destination" }
}

function Copy-File {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    if (-not (Test-Path $Source)) { throw "Missing file: $Source" }
    Copy-Item -LiteralPath $Source -Destination $Destination -Force
}

Write-Host "== Validating sources =="
foreach ($required in @(
        (Join-Path $PythonBase "python.exe"),
        (Join-Path $PythonBase "pythonw.exe"),
        (Join-Path $PythonBase "python312.dll"),
        (Join-Path $Repo ".venv\Lib\site-packages"),
        (Join-Path $Repo "jasna\__main__.py"),
        (Join-Path $Repo "tools\ffmpeg.exe")
    )) {
    if (-not (Test-Path $required)) { throw "Required source missing: $required" }
}

$weights = @(
    "lada_mosaic_detection_model_v4_fast.pt",
    "lada_mosaic_restoration_model_generic_v1.2.pth",
    "realplksr-nomoswebphoto-4x.safetensors",
    "span-nomosuni-2x.safetensors",
    "rfdetr-v6.pt",
    "rfdetr-vr-v1.pt"
)
foreach ($name in $weights) {
    $path = Join-Path $Repo "model_weights\$name"
    if (-not (Test-Path $path)) { throw "Missing model weight: $path" }
}

Write-Host "== Preparing staging dir: $Staging =="
if (Test-Path $Staging) { Remove-Item -LiteralPath $Staging -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Staging | Out-Null

Write-Host "== Python runtime root =="
foreach ($name in @("python.exe", "pythonw.exe", "python3.dll", "python312.dll",
        "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt")) {
    Copy-File (Join-Path $PythonBase $name) (Join-Path $Staging $name)
}
# Tcl/Tk helper DLLs (tcl86t.dll, tk86t.dll, _tkinter.pyd, ...) live in DLLs\.
Invoke-Robocopy (Join-Path $PythonBase "DLLs") (Join-Path $Staging "DLLs")
# Tcl/Tk scripts (tcl8.6, tk8.6); the *.lib / *Config.sh dev files come along, they are tiny.
Invoke-Robocopy (Join-Path $PythonBase "tcl") (Join-Path $Staging "tcl")

# Triton (torch.compile) compiles helper C extensions at runtime with its bundled
# tcc.exe. triton.windows_utils.find_python and the include paths resolve relative
# to the interpreter root, so the CPython headers (Include\) and the python312
# import library (libs\) must ship inside the package; they live in the base
# install, not the venv. Without them the first torch.compile on a clean machine
# fails with "Failed to find Python libs" and a tcc exit 1.
Invoke-Robocopy (Join-Path $PythonBase "Include") (Join-Path $Staging "Include")
Invoke-Robocopy (Join-Path $PythonBase "libs") (Join-Path $Staging "libs")

Write-Host "== Stdlib (base Lib without its global site-packages) =="
Invoke-Robocopy (Join-Path $PythonBase "Lib") (Join-Path $Staging "Lib") @("/XD", "site-packages")

Write-Host "== site-packages from the venv =="
# Excluded: the editable-install hooks for the dev repo (jasna ships at the package root
# instead), coverage and virtualenv bootstrap files, and the venv Scripts directory.
Invoke-Robocopy (Join-Path $Repo ".venv\Lib\site-packages") (Join-Path $Staging "Lib\site-packages") @(
    "/XD", "Scripts",
    "/XF", "__editable__.jasna-0.13.1.pth",
    "/XF", "__editable___jasna_0_13_1_finder.py",
    "/XF", "a1_coverage.pth",
    "/XF", "_virtualenv.pth",
    "/XF", "_virtualenv.py"
)

Write-Host "== jasna package, assets, tools =="
Invoke-Robocopy (Join-Path $Repo "jasna") (Join-Path $Staging "jasna") @("/XD", "__pycache__")
Invoke-Robocopy (Join-Path $Repo "assets") (Join-Path $Staging "assets")
Invoke-Robocopy (Join-Path $Repo "tools") (Join-Path $Staging "tools")

Write-Host "== model_weights (six runtime files only) =="
New-Item -ItemType Directory -Force -Path (Join-Path $Staging "model_weights") | Out-Null
foreach ($name in $weights) {
    Copy-File (Join-Path $Repo "model_weights\$name") (Join-Path $Staging "model_weights\$name")
}

Write-Host "== VC runtime (torch needs msvcp140; the base Python has no copy) =="
foreach ($name in @("msvcp140.dll", "msvcp140_1.dll", "msvcp140_atomic_wait.dll")) {
    Copy-File (Join-Path $env:SystemRoot "System32\$name") (Join-Path $Staging $name)
}

Write-Host "== Launchers =="
$guiBat = @"
@echo off
rem Launch the Jasna GUI (offline portable build).
cd /d "%~dp0"
set "PATH=%~dp0tools;%PATH%"
set "PYTHONNOUSERSITE=1"
"%~dp0pythonw.exe" -m jasna
"@
$cliBat = @"
@echo off
rem Launch the Jasna command line (offline portable build); pass CLI arguments as usual.
cd /d "%~dp0"
set "PATH=%~dp0tools;%PATH%"
set "PYTHONNOUSERSITE=1"
"%~dp0python.exe" -m jasna %*
"@
# ASCII only: cmd.exe reads .bat files in the OEM code page, UTF-8 Chinese would garble.
Set-Content -LiteralPath (Join-Path $Staging "Jasna.bat") -Value $guiBat -Encoding ASCII
Set-Content -LiteralPath (Join-Path $Staging "Jasna-cli.bat") -Value $cliBat -Encoding ASCII

$sizeBytes = (Get-ChildItem $Staging -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("== Done. Staging: {0}  ({1:N0} MB) ==" -f $Staging, ($sizeBytes / 1MB))