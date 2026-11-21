#!/usr/bin/env bash
# Install iris-voice (OmniVoice) as a user service. Safe to run again.
#
#   ./install.sh
#   VOICE_HOSTS="127.0.0.1 <vpn address>" ./install.sh   # also listen on the VPN
#
# Needs Linux, an NVIDIA GPU with ~5 GB free, uv and git. Takes ~8 GB of disk:
# OmniVoice's code and venv (VOICE_CODE) and the model in the Hugging Face cache.
# Every request needs the bearer token in VOICE_TOKEN_FILE; the first install makes one.
set -euo pipefail
PORT=${VOICE_PORT:-7860}
HOST_ARGS=$(printf -- '--host %s ' ${VOICE_HOSTS:-127.0.0.1})
CODE=${VOICE_CODE:-$HOME/.local/share/omnivoice}
TOKEN_FILE=${VOICE_TOKEN_FILE:-$HOME/.config/iris-voice/token}
# Named voices: <name>/<language>.flac + <language>.txt (its exact words). VOICE_DEFAULT names the one
# text alone is spoken in; empty = OmniVoice picks a voice.
VOICES_DIR=${VOICE_VOICES_DIR:-$HOME/.config/iris-voice/voices}
DEFAULT=${VOICE_DEFAULT:-}
HERE="$(dirname "$(readlink -f "$0")")"

if [ ! -s "$TOKEN_FILE" ]; then
  mkdir -p "$(dirname "$TOKEN_FILE")"
  (umask 077 && python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$TOKEN_FILE")
  echo "Made a token in $TOKEN_FILE"
fi
mkdir -p "$VOICES_DIR"

[ -d "$CODE/.git" ] || git clone -q https://github.com/k2-fsa/OmniVoice.git "$CODE"
(cd "$CODE" && uv sync -q)
# FlashInfer, about twice as fast per sentence: its prebuilt kernels for the venv's CUDA, so no
# CUDA compiler is needed. uv sync above removes it (it is not in OmniVoice's lock), so it goes in after.
FLASHINFER=0.6.17
CUDA_TAG=cu$("$CODE/.venv/bin/python" -c 'import torch; print(torch.version.cuda.replace(".", ""))')
uv pip install -q --python "$CODE/.venv/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url "https://flashinfer.ai/whl/$CUDA_TAG" \
    "flashinfer-python==$FLASHINFER" "flashinfer-jit-cache==$FLASHINFER+$CUDA_TAG"

mkdir -p ~/.config/systemd/user
sed -e "s|CODE_DIR|$CODE|g" -e "s|SERVER_PY|$HERE/server.py|g" -e "s|VOICE_PORT|$PORT|g" -e "s|HOST_ARGS|${HOST_ARGS% }|g" -e "s|TOKEN_FILE|$TOKEN_FILE|g" \
    -e "s|VOICES_DIR|$VOICES_DIR|g" -e "s|DEFAULT_VOICE|\"$DEFAULT\"|g" \
    "$HERE/iris-voice.service" > ~/.config/systemd/user/iris-voice.service
systemctl --user daemon-reload
systemctl --user enable --now iris-voice.service
systemctl --user restart iris-voice.service
echo "Starting: ~30 s, plus the model download (~3 GB) the first time. Logs: journalctl --user -u iris-voice -f"
echo "Callers send: Authorization: Bearer \$(cat $TOKEN_FILE)  to http://127.0.0.1:$PORT"
