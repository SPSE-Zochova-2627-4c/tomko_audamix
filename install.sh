#!/usr/bin/env bash
# One-step setup for Audamix on Linux/macOS: virtual environment, all packages, the AI model sources
# and the Dereverb checkpoint. Run it from anywhere:  ./install.sh [--skip-checkpoint]
# Safe to run again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"

SKIP_CHECKPOINT=0
[ "${1:-}" = "--skip-checkpoint" ] && SKIP_CHECKPOINT=1   # the checkpoint is 1.3 GB

step() { printf '\n==> %s\n' "$1"; }
fail() { printf 'Error: %s\n' "$1" >&2; exit 1; }

# Python 3.11 is required: VoiceFixer and AudioSR need numpy 1.26, which has no build for 3.13.
PY=$(command -v python3.11 || true)
[ -z "$PY" ] && PY=$(ls "$HOME"/.local/share/uv/python/cpython-3.11*/bin/python3.11 2>/dev/null | head -n1 || true)
[ -n "$PY" ] || fail "Python 3.11 was not found. Install it (for example: sudo apt install python3.11 python3.11-venv) and run this again."

step "Virtual environment (.venv, Python 3.11)"
if [ -x .venv/bin/python ]; then
    .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' \
        || fail ".venv exists but is not Python 3.11. Delete it (rm -rf .venv) and run this again."
else
    "$PY" -m venv .venv
fi
PIP=".venv/bin/python -m pip"
$PIP install --quiet --upgrade pip

step "PyTorch"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU found: using the standard build."
else
    echo "No NVIDIA GPU found: installing the smaller CPU build (the AI effects will be slow)."
    $PIP install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

step "Packages from audamix/requirements.txt (several GB, this takes a while)"
$PIP install -r audamix/requirements.txt

step "AI Declip and AI Bandwidth (installed without their conflicting dependencies)"
$PIP install --no-deps voicefixer==0.1.3 audiosr==0.0.7
# "numpy<2" is repeated here: without it pip upgrades numpy and breaks DeepFilterNet.
$PIP install "numpy<2" progressbar2 timm einops torchlibrosa librosa pandas pyyaml unidecode phonemizer ftfy \
    transformers matplotlib chardet
echo "Note: pip may list conflicts of voicefixer, audiosr and sgmse above. That is expected; the check at the end decides."

step "AI Dereverb: sgmse source"
SGMSE="$HOME/.cache/audamix/src/sgmse"
if [ ! -d "$SGMSE/.git" ]; then
    command -v git >/dev/null || fail "git is needed to download sgmse."
    mkdir -p "$(dirname "$SGMSE")"
    git clone --quiet https://github.com/sp-uhh/sgmse "$SGMSE"
fi
$PIP install --no-deps "$SGMSE"
$PIP install "numpy<2" pytorch-lightning torch-ema pesq pystoi torch-pesq

step "AI Dereverb: checkpoint"
CKPT="$HOME/.cache/audamix/models/sgmse_ears_reverb.ckpt"
if [ -f "$CKPT" ]; then
    echo "Already downloaded."
elif [ "$SKIP_CHECKPOINT" = 1 ]; then
    echo "Skipped. AI Dereverb will not work until the file is at $CKPT."
else
    mkdir -p "$(dirname "$CKPT")"
    .venv/bin/gdown 1PunXuLbuyGkknQCn_y-RCV2dTZBhyE3V -O "$CKPT"   # link from the sgmse README
fi

step "Checking"
.venv/bin/python -W ignore - <<'PYTHON' || fail "Some packages do not work, see PROBLEM above."
import importlib
import importlib.util
import sys

import numpy

problems = []
if int(numpy.__version__.split(".")[0]) >= 2:
    problems.append(f"numpy {numpy.__version__} is too new, DeepFilterNet needs numpy<2")
try:
    from audamix.ai.audio_ai import AudioAI
    AudioAI._install_torchaudio_metadata_compat()  # DeepFilterNet needs it with a new torchaudio
except Exception as exc:
    problems.append(f"audamix.ai.audio_ai: {exc}")
for name in ("PySide6", "soundfile", "scipy", "torch", "df.enhance", "silero_vad", "demucs.apply",
             "sgmse.model", "matplotlib", "progressbar", "torchlibrosa", "audiosr"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        problems.append(f"{name}: {exc}")
# Importing voicefixer would download about 490 MB of weights, so only check that it is installed.
if importlib.util.find_spec("voicefixer") is None:
    problems.append("voicefixer is not installed")
for problem in problems:
    print("PROBLEM:", problem)
if problems:
    sys.exit(1)
print("Core and AI packages import fine.")
PYTHON
command -v ffmpeg >/dev/null || echo "Note: FFmpeg was not found. Custom export (M4A, WMA, AC-3 ...) stays disabled until you install it."

printf '\nDone. Start Audamix with:  .venv/bin/python audamix.py\n'
printf 'The other AI models (denoise, speech gate, isolation, declip) download themselves the first time you use them.\n'
