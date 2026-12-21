# Installs (or updates) Voicely for Windows: Python + app + models in ~/.voicely,
# `voicely` on PATH via ~/.local/bin, and a Start Menu shortcut. Transcripts stay in Documents\Voicely.
# -Cuda: run the models on an NVIDIA GPU (sherpa-onnx CUDA 12 build + CUDA runtime and cuDNN 9, about 1.5 GB more).
param([switch]$Cuda)
$ErrorActionPreference = 'Stop'
$root = Join-Path $HOME '.voicely'
$scripts = Join-Path $root 'env\Scripts'
$bin = Join-Path $HOME '.local\bin'

# A running copy locks its files.
Get-Process | Where-Object { $_.Path -like "$root\*" } | Stop-Process -Force

$env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
uv venv (Join-Path $root 'env') --python 3.12 --managed-python --allow-existing
if ($LASTEXITCODE) { throw 'uv venv failed' }
uv pip install --python (Join-Path $scripts 'python.exe') --link-mode copy --reinstall-package voicely $PSScriptRoot
if ($LASTEXITCODE) { throw 'uv pip install failed' }
if ($Cuda) {
    # The newest sherpa-onnx with a Windows CUDA wheel; the nvidia-* wheels bring the DLLs, no CUDA toolkit needed.
    # The CPU build ships the same files in sherpa-onnx-core, so it goes first or would delete them later.
    uv pip uninstall --python (Join-Path $scripts 'python.exe') sherpa-onnx sherpa-onnx-core
    uv pip install --python (Join-Path $scripts 'python.exe') --link-mode copy `
        --find-links https://k2-fsa.github.io/sherpa/onnx/cuda.html 'sherpa-onnx==2.0.1+cuda12.cudnn9' `
        'nvidia-cuda-runtime-cu12' 'nvidia-cublas-cu12' 'nvidia-cufft-cu12' 'nvidia-cudnn-cu12>=9,<10'
    if ($LASTEXITCODE) { throw 'CUDA install failed' }
}

New-Item -ItemType Directory -Force $bin | Out-Null
Copy-Item (Join-Path $scripts 'voicely.exe') $bin -Force

& (Join-Path $scripts 'voicely.exe') download
if ($LASTEXITCODE) { throw 'model download failed' }

$ico = Join-Path $root 'voicely.ico'
& (Join-Path $scripts 'python.exe') -c "import sys, pathlib, voicely; from PIL import Image; Image.open(pathlib.Path(voicely.__file__).with_name('icon.png')).save(sys.argv[1], sizes=[(16, 16), (32, 32), (48, 48), (256, 256)])" $ico
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Programs')) 'Voicely.lnk'))
$shortcut.TargetPath = Join-Path $scripts 'voicely-app.exe'
$shortcut.IconLocation = $ico
$shortcut.Description = 'Offline dictation and transcription'
$shortcut.Save()

if (($env:Path -split ';') -notcontains $bin) { Write-Warning "$bin is not on PATH; add it to use the voicely command." }
Write-Host 'Voicely installed. Start it from the Start Menu (Voicely); dictate with Alt+Space.'
