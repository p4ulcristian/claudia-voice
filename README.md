# claudia-voice

Text to speech on your own GPU: [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)
by Zyphra (800M parameters, ~100M active per step, 43 languages, Apache 2.0)
behind a bearer token and the speech API Claudia and Iris already speak. Its
ears are [claudia-listen](https://github.com/p4ulcristian/claudia-listen).

## How it fits

```
any program ── Bearer token, text (+ a voice) ──▶ claudia-voice (server.py)
            ◀── 24 kHz 16-bit PCM, streamed ────     │ /v2/generate, localhost
                                                     ▼
                                     claudia-voice-engine (zonos3-server, C++/CUDA, GPU)
```

Two user services:

- **claudia-voice-engine**: Zyphra's `zonos3-server`, built from source for
  the machine's GPU, on `127.0.0.1:7865`. It holds the model (~2.2 GB of GPU
  memory) and stays loaded.
- **claudia-voice**: `server.py`, on `127.0.0.1:7864`. It checks the token,
  turns a request into the engine's call and the engine's float32 44.1 kHz
  stream into 16-bit 24 kHz. It holds no model.

What makes the voice steady:

- **One pass.** A whole text (up to 10 minutes of audio) is made in one
  generation, not sentence by sentence, so nothing restarts between sentences.
- **Stored voices.** A named voice is a 192-number speaker vector, not a clip
  imitated anew each time.

## Voices

- **Named voices**: folders in `~/Work/claudia-voice/voices/`, one per voice:
  `<language>.<flac|wav|mp3|ogg>`, one clip per language, optionally with
  `<language>.embedding.npy` beside it. `install.sh` puts ZONOS's 27 built-in
  voices there (`wyatt`, `savannah`, `rupert`, `imogen`, `cillian`, `thaddeus`,
  ...). Add your own the same way and restart the engine. A request names one
  with `voice`; text alone is spoken in the default voice (`VOICE_DEFAULT`).
- **A clip**: `ref_audio` clones the voice in it (no transcript needed;
  `ref_text` is accepted and unused).
- **A description**: `instruction` ("a calm older man with a deep British
  voice") picks a built-in voice by gender and accent (American, British,
  Irish) and moves it with the engine's voice controls: age, pitch, pitch
  range and texture (deep, husky, raspy, soft, authoritative, shrill), each
  kept in the range the engine calls safe.

## Speed and memory

On an RTX 5060 Ti, with the engine loaded: a 24-second text in 1.1 s
streamed (22× real time), first sound after 40–50 ms; a short sentence in
0.3 s. About 2.2 GB of GPU memory and 0.9 GB of RAM for the engine.

## Install

```bash
git clone https://github.com/p4ulcristian/claudia-voice && VOICE_DEFAULT=wyatt claudia-voice/install.sh
```

Needs Linux, an NVIDIA GPU, the CUDA toolkit (`CUDA_HOME`, default
`/opt/cuda`), CMake, a C++ compiler, Rust ≥ 1.85, uv and git. It makes the
token (`~/.config/claudia-voice/token`, or `VOICE_TOKEN_FILE`), builds the
engine at a pinned commit, downloads the pinned weights (~1.1 GB) and the
built-in voices into `~/Work/claudia-voice` (`VOICE_HOME`), syncs the API's
venv and starts both services. `VOICE_HOSTS="127.0.0.1 <address>"` makes the
API listen on more addresses; one that is not up yet is bound anyway and
answers once it is. `VOICE_PORT` / `VOICE_ENGINE_PORT` move the ports.

## API

`POST /v1/audio/speech`, multipart form, returns raw 16-bit mono PCM at 24 kHz
while it is made:

| fields | does |
|---|---|
| `text`, `voice` (optional), `seed` | a named voice; without `voice`, the default one |
| `text`, `ref_audio`, `seed` | clone the voice in a clip |
| `text`, `instruction`, `seed` | a voice from a description |
| `language` (optional: `en`, `hu`, `en_gb`, `German`...) | the text's language; default US English |

`voice`, `ref_audio` and `instruction` exclude each other. `GET /v1/voices`
lists the named voices and their languages, and the default:
`{"default": "wyatt", "voices": {"wyatt": ["en"], ...}}`.

`cfg_scale` is accepted and ignored. Every request needs
`Authorization: Bearer <token>`, or the answer is 401. `GET /health` answers
`ok` once the engine answers.

```bash
curl -s -H "Authorization: Bearer $(cat ~/.config/claudia-voice/token)" \
  -F text="Hello there." \
  http://127.0.0.1:7864/v1/audio/speech | aplay -f S16_LE -r 24000 -c 1
```

## License

This code: Apache 2.0. ZONOS3-Mini's code and weights: Apache 2.0.
