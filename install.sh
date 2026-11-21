#!/usr/bin/env bash
# Install Claudia voice (ZONOS3-Mini) as two user services. Safe to run again.
#
#   VOICE_DEFAULT=wyatt ./install.sh
#   VOICE_HOSTS="127.0.0.1 <vpn address>" VOICE_DEFAULT=wyatt ./install.sh   # also listen on the VPN
#
# Needs Linux, an NVIDIA GPU with ~3 GB free, the CUDA toolkit (nvcc; CUDA_HOME, default
# /opt/cuda), CMake, a C++ compiler, Rust >= 1.85 (cargo), uv and git. Takes ~3 GB of disk
# in VOICE_HOME. Every request needs the bearer token in VOICE_TOKEN_FILE; the first install
# makes one.
set -euo pipefail
PORT=${VOICE_PORT:-7864}
ENGINE_PORT=${VOICE_ENGINE_PORT:-7865}
HOST_ARGS=$(printf -- '--host %s ' ${VOICE_HOSTS:-127.0.0.1})
HOME_DIR=${VOICE_HOME:-$HOME/Work/claudia-voice}
TOKEN_FILE=${VOICE_TOKEN_FILE:-$HOME/.config/claudia-voice/token}
DEFAULT=${VOICE_DEFAULT:?set VOICE_DEFAULT to the voice for text alone (GET /v1/voices lists them; wyatt, savannah...)}
CUDA_HOME=${CUDA_HOME:-/opt/cuda}
# Pinned: the engine's source and the weights it was built and tested with.
ZONOS_COMMIT=a50e14117d99181ba7f28047b451ba03ba1a09a9
WEIGHTS_REVISION=2921b8821772b0bd10a04456863d21abf9d2f283
HERE="$(dirname "$(readlink -f "$0")")"
ENGINE_SRC=$HOME_DIR/zonos3
MODELS=$HOME_DIR/models
VOICES=$HOME_DIR/voices

if [ ! -s "$TOKEN_FILE" ]; then
  mkdir -p "$(dirname "$TOKEN_FILE")"
  (umask 077 && python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$TOKEN_FILE")
  echo "Made a token in $TOKEN_FILE"
fi

# The engine: Zyphra's C++/CUDA server, built for this machine's GPU.
mkdir -p "$ENGINE_SRC"
if [ "$(git -C "$ENGINE_SRC" rev-parse HEAD 2>/dev/null)" != "$ZONOS_COMMIT" ]; then
  git -C "$ENGINE_SRC" init -q
  git -C "$ENGINE_SRC" fetch -q --depth 1 https://github.com/Zyphra/ZONOS3-Mini.git "$ZONOS_COMMIT"
  git -C "$ENGINE_SRC" checkout -q FETCH_HEAD
fi
git -C "$ENGINE_SRC" submodule update -q --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm
# The GPU's architecture (12.0 → 120). nvcc accepts host compilers only up to a version, so the
# newest g++-10..15 is used when one is installed (Arch's GCC 16 is too new for CUDA 13.2).
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
HOST_CXX=${VOICE_CUDA_HOST_CXX:-$(ls /usr/bin/g++-1[0-5] 2>/dev/null | sort -V | tail -1 || true)}
(cd "$ENGINE_SRC/servers/ggml" &&
  PATH=$CUDA_HOME/bin:$PATH cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    ${HOST_CXX:+-DCMAKE_CUDA_HOST_COMPILER=$HOST_CXX} -DCMAKE_BUILD_TYPE=Release >/dev/null &&
  cmake --build build-cuda -j"$(nproc)" --target zonos3-server >/dev/null)
ENGINE_BIN=$ENGINE_SRC/servers/ggml/build-cuda/zonos3-server

# The weights (~1.1 GB) and the built-in voices.
HF="uv tool run --from huggingface_hub hf download Zyphra/ZONOS3-Mini --revision $WEIGHTS_REVISION --local-dir $MODELS"
$HF gguf/backbone-ptq.gguf gguf/zac-keep2.gguf gguf/spk-encoder.gguf gguf/steer.gguf >/dev/null
$HF --include 'gguf/voices/*' >/dev/null
for f in backbone-ptq zac-keep2 spk-encoder steer; do
  [ -s "$MODELS/gguf/$f.gguf" ] || { echo "missing $MODELS/gguf/$f.gguf after the download" >&2; exit 1; }
done

# Built-in voices laid out as named voices: gguf/voices/English/Wyatt_en-American_M_1.ogg
# (+ .embedding.npy, .codes.npy) → voices/wyatt/en.ogg (+ en.embedding.npy, en.codes.npy).
# Your own voices go in the same folder: <name>/<language>.<flac|wav|mp3|ogg>.
python3 - "$MODELS/gguf/voices" "$VOICES" <<'EOF'
import shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
codes = {"English": "en", "French": "fr", "German": "de", "Hindi": "hi", "Italian": "it", "Korean": "ko",
         "Mandarin Chinese": "zh", "Portuguese": "pt", "Spanish": "es", "Telugu": "te"}
for lang_dir in sorted(p for p in src.iterdir() if p.is_dir()):
    code = codes[lang_dir.name]
    for clip in sorted(p for p in lang_dir.iterdir() if p.suffix in (".wav", ".mp3", ".ogg", ".flac")):
        name = clip.stem.split("_")[0].lower()
        out = dst / name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clip, out / f"{code}{clip.suffix}")
        for extra in (".embedding.npy", ".codes.npy"):
            side = clip.with_name(clip.stem + extra)
            if side.is_file():
                shutil.copyfile(side, out / f"{code}{extra}")
EOF

# The speech API in front of the engine.
(cd "$HERE" && UV_PROJECT_ENVIRONMENT="$HOME_DIR/.venv" uv sync -q --locked)

mkdir -p ~/.config/systemd/user
sed -e "s|ENGINE_BIN|$ENGINE_BIN|g" -e "s|MODELS_DIR|$MODELS|g" -e "s|VOICES_DIR|$VOICES|g" \
    -e "s|ENGINE_PORT|$ENGINE_PORT|g" \
    "$HERE/claudia-voice-engine.service" > ~/.config/systemd/user/claudia-voice-engine.service
sed -e "s|VENV|$HOME_DIR/.venv|g" -e "s|SERVER_PY|$HERE/server.py|g" -e "s|VOICE_PORT|$PORT|g" \
    -e "s|HOST_ARGS|${HOST_ARGS% }|g" -e "s|ENGINE_PORT|$ENGINE_PORT|g" -e "s|TOKEN_FILE|$TOKEN_FILE|g" \
    -e "s|LANGUAGES_FILE|$ENGINE_SRC/model/src/zonos3/registries/languages.json|g" \
    -e "s|VOICES_DIR|$VOICES|g" -e "s|DEFAULT_VOICE|$DEFAULT|g" \
    "$HERE/claudia-voice.service" > ~/.config/systemd/user/claudia-voice.service
systemctl --user daemon-reload
systemctl --user enable claudia-voice-engine.service claudia-voice.service
systemctl --user restart claudia-voice-engine.service claudia-voice.service
echo "Starting: the engine warms up for ~15 s. Logs: journalctl --user -u claudia-voice-engine -u claudia-voice -f"
echo "Callers send: Authorization: Bearer \$(cat $TOKEN_FILE)  to http://127.0.0.1:$PORT"
