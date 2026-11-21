"""Claudia voice: ZONOS3-Mini (Zyphra) behind the speech API Claudia and Iris already speak.

    POST /v1/audio/speech   multipart form → raw 16-bit mono PCM at 24 kHz, streamed
        text [+ voice, seed, language]                     a named voice (below)
        text + ref_audio [+ ref_text, seed, language]      clone a voice from a clip
        text + instruction [+ seed, language]              describe one in words
    GET  /v1/voices         the named voices and their languages, and the default
    GET  /health            "ok" once the engine answers

This process holds no model. The engine is Zyphra's C++/CUDA zonos3-server on
--engine-url (localhost), started by its own unit with the same --voices-dir as
its --tts-default-voices-dir. This process checks the token, turns the request
into the engine's /v2/generate call, and turns the engine's float32 44.1 kHz
stream into 16-bit 24 kHz on the way out.

A whole text is made in one pass (up to 10 minutes of audio), not sentence by
sentence, and a voice is a stored speaker vector, so the speaker stays the
same from the first word to the last.

Named voices are folders in --voices-dir: <name>/<language>.<flac|wav|mp3|ogg>,
one clip per language (en.ogg, hu.flac...), each optionally with a
<language>.embedding.npy beside it (else the engine makes one from the clip).
The engine names a clip "default_" + the first 16 hex digits of the SHA-1 of
its path relative to the folder; that is how a name finds its speaker id.
Text alone is spoken in --default-voice.

A description ("a calm older man with a deep British voice") picks a built-in
voice by gender and accent and moves it with the engine's voice controls (age,
pitch, pitch range, texture), each kept inside the range the engine calls safe.

Every request needs `Authorization: Bearer <token>`, the token in --token-file;
without it the answer is 401. So it is safe on any address, behind a proxy or not.

It listens on 127.0.0.1 by default. Each --host adds an address; one that is
not up yet (a VPN's) is bound anyway and starts answering when it comes up.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import re
import secrets
import socket
from pathlib import Path

import httpx
import numpy as np
import soxr
import uvicorn
from fastapi import Depends, FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

log = logging.getLogger("claudia-voice")
RATE = 24000                # what callers get
ENGINE_RATE = 44100         # what the engine makes (float32 mono)
MAX_CHARS = 5000
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
CLIPS = (".flac", ".wav", ".mp3", ".ogg")

token = b""                 # from --token-file, before the first request
voices_dir = Path()         # from --voices-dir
default_voice = ""          # from --default-voice
engine: httpx.AsyncClient | None = None
languages: dict[str, str] = {}   # "en", "en_us", "english", "hungarian"... → engine code
bearer = HTTPBearer(auto_error=False)


def authorized(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
    if cred is None or not secrets.compare_digest(cred.credentials.encode(), token):
        raise HTTPException(401, "a bearer token is needed", headers={"WWW-Authenticate": "Bearer"})


# No /docs or /openapi.json: the API is in this docstring and the README.
app = FastAPI(dependencies=[Depends(authorized)], docs_url=None, redoc_url=None, openapi_url=None)


# ── voices ──────────────────────────────────────────────────────────────────

def voice_clips(name: str) -> dict[str, Path]:
    """A named voice's clips by language code: <code>.<flac|wav|mp3|ogg>."""
    folder = voices_dir / name
    return {p.stem: p for p in sorted(folder.iterdir()) if p.suffix in CLIPS} if folder.is_dir() else {}


def speaker_id(clip: Path) -> str:
    """The id the engine gives a clip of --voices-dir (its --tts-default-voices-dir)."""
    rel = clip.relative_to(voices_dir).as_posix()
    return "default_" + hashlib.sha1(rel.encode()).hexdigest()[:16]


def named_speaker(name: str, language: str) -> str:
    """The engine speaker id that speaks `language` in voice `name`."""
    if not NAME.match(name):
        raise HTTPException(400, "voice: lowercase letters, digits, - and _")
    clips = voice_clips(name)
    if not clips:
        raise HTTPException(400, f"no voice named {name!r}; GET /v1/voices lists them")
    speech = language.split("_")[0] if language else ""
    clip = clips.get(speech) or clips.get("en") or next(iter(clips.values()))
    return speaker_id(clip)


@app.get("/v1/voices")
def voices():
    names = sorted(d.name for d in voices_dir.iterdir() if d.is_dir() and NAME.match(d.name)) \
        if voices_dir.is_dir() else []
    listed = {n: sorted(voice_clips(n)) for n in names}
    return {"default": default_voice or None, "voices": {n: langs for n, langs in listed.items() if langs}}


# ── described voices ────────────────────────────────────────────────────────

# Built-in voices to start from, by (gender, accent); the controls then move it.
BASES = {("male", "american"): "wyatt", ("male", "british"): "rupert", ("male", "irish"): "cillian",
         ("female", "american"): "savannah", ("female", "british"): "imogen"}
# (pattern, control, dose). The first match per control wins. Doses stay inside the
# engine's "safe" ranges: ±2 for age, pitch and range; 0..4 for texture.
CONTROLS = [
    (r"\b(child|kid)\b", "identity.age", -2.0),
    (r"\b(teen\w*|young|twenties)\b", "identity.age", -1.0),
    (r"\b(thirties|forties|fifties|middle-aged)\b", "identity.age", 1.0),
    (r"\b(older|elderly|old|aged)\b", "identity.age", 2.0),
    (r"\b(very deep|very low)\b", "pitch.pitch", -2.0),
    (r"\b(deep|low)\b", "pitch.pitch", -1.0),
    (r"\b(high|bright)\b", "pitch.pitch", 1.0),
    (r"\b(monotone|flat)\b", "pitch.pitch_range", -1.5),
    (r"\b(expressive|lively|animated|energetic)\b", "pitch.pitch_range", 1.5),
    (r"\bdeep\b", "texture.deep", 2.0),
    (r"\bhusky\b", "texture.husky", 2.0),
    (r"\b(raspy|gravelly)\b", "texture.raspy", 2.0),
    (r"\b(soft|gentle|whisper\w*)\b", "texture.soft", 2.0),
    (r"\b(authoritative|commanding|confident)\b", "texture.authoritative", 2.0),
    (r"\bshrill\b", "texture.shrill", 2.0),
]


def described(description: str) -> tuple[str, dict[str, float]]:
    """ "A calm older man with a deep British voice" → ("rupert", {age: 2, pitch: -1, deep: 2}).
    "woman" is looked for before "man", so it wins; no gender word means a woman."""
    words = description.lower()
    gender = "female" if re.search(r"\b(woman|female|girl|lady|she)\b", words) else \
        "male" if re.search(r"\b(man|male|boy|guy|he)\b", words) else "female"
    accent = next((a for a in ("british", "irish") if re.search(rf"\b{a}\b", words)), "american")
    base = BASES.get((gender, accent)) or BASES[(gender, "american")]
    controls: dict[str, float] = {}
    for pattern, control, dose in CONTROLS:
        if control not in controls and re.search(pattern, words):
            controls[control] = dose
    return base, controls


# ── speech ──────────────────────────────────────────────────────────────────

def language_code(language: str) -> str:
    """ "hu", "Hungarian", "en_gb" → the engine's code; "" → US English."""
    key = language.strip().lower()
    if not key:
        return "en_us"
    if key not in languages:
        raise HTTPException(400, f"unknown language {language!r}")
    return languages[key]


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


async def engine_stream(body: dict) -> httpx.Response:
    """Opens the engine's stream; a refusal becomes the same status here, before any sound."""
    req = engine.build_request("POST", "/v2/generate", json=body)
    resp = await engine.send(req, stream=True)
    if resp.status_code != 200:
        detail = (await resp.aread()).decode(errors="replace")[:300]
        await resp.aclose()
        raise HTTPException(resp.status_code if resp.status_code < 500 else 502, f"engine: {detail}")
    return resp


async def resampled(resp: httpx.Response):
    """float32 44.1 kHz chunks in, 16-bit 24 kHz chunks out. A chunk can end inside a
    sample, so the odd bytes wait for the next one."""
    stream, rest = soxr.ResampleStream(ENGINE_RATE, RATE, 1, dtype="float32", quality="HQ"), b""
    try:
        async for chunk in resp.aiter_raw():
            data = rest + chunk
            whole = len(data) - len(data) % 4
            rest = data[whole:]
            if whole:
                yield to_pcm16(stream.resample_chunk(np.frombuffer(data[:whole], "<f4")))
        yield to_pcm16(stream.resample_chunk(np.zeros(0, np.float32), last=True))
    finally:
        await resp.aclose()


@app.post("/v1/audio/speech")
async def speech(
    text: str = Form(...),
    ref_audio: UploadFile | None = None,
    ref_text: str = Form(""),      # OmniVoice needed the clip's words; ZONOS does not
    instruction: str = Form(""),
    cfg_scale: str = Form(""),     # Breeze's; accepted and ignored
    seed: int = Form(7),
    language: str = Form(""),
    voice: str = Form(""),
):
    words = text.strip()[:MAX_CHARS]
    if not words:
        raise HTTPException(400, "no text")
    has_ref = ref_audio is not None and bool(ref_audio.filename)
    if sum([has_ref, bool(instruction.strip()), bool(voice.strip())]) > 1:
        raise HTTPException(400, "one of voice, ref_audio, or instruction")
    code = language_code(language)
    # Embedding mode: the voice is one stored speaker vector (what keeps it steady, and what
    # the voice controls move); the engine's other mode prefixes raw codes of the clip.
    body: dict = {"text": words, "language": code, "stream": True, "seed": seed, "speaker_mode": "embedding"}
    if has_ref:
        body["speaker_audio_base64"] = base64.b64encode(await ref_audio.read()).decode()
    elif instruction.strip():
        base, controls = described(instruction)
        body["speaker_embedding_id"] = named_speaker(base, code)
        if controls:
            body["controls"] = controls
    else:
        name = voice.strip() or default_voice
        if not name:
            raise HTTPException(400, "no voice given and no --default-voice")
        body["speaker_embedding_id"] = named_speaker(name, code)
    resp = await engine_stream(body)
    return StreamingResponse(resampled(resp), media_type="application/octet-stream")


@app.get("/health")
async def health():
    try:
        r = await engine.get("/v2/speakers", timeout=5)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"engine unreachable: {e}")
    if r.status_code != 200:
        raise HTTPException(503, f"engine answered {r.status_code}")
    return PlainTextResponse("ok")


# ── start ───────────────────────────────────────────────────────────────────

def load_languages(path: Path) -> dict[str, str]:
    """The engine's languages registry → every way a caller may name one. The registry
    lists en_us before en_gb, so plain "en" means US English."""
    out: dict[str, str] = {}
    for lang in json.loads(path.read_text())["server"]:
        for key in (lang["code"], lang.get("speech"), lang.get("label")):
            if key:
                out.setdefault(key.lower(), lang["code"])
    return out


def listen(host: str, port: int) -> socket.socket:
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    # A VPN address may come up after this service; bind it now and serve it once it does.
    sock.setsockopt(socket.IPPROTO_IP, getattr(socket, "IP_FREEBIND", 15), 1)   # 15 on Linux
    sock.bind((host, port))
    return sock


def main() -> None:
    global token, voices_dir, default_voice, engine, languages
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", action="append", help="address to listen on; repeat for more (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7864)
    ap.add_argument("--engine-url", default="http://127.0.0.1:7865", help="zonos3-server")
    ap.add_argument("--languages-file", required=True, type=Path,
                    help="the engine's model/src/zonos3/registries/languages.json")
    ap.add_argument("--token-file", required=True, type=Path,
                    help="file holding the bearer token every request must carry")
    ap.add_argument("--voices-dir", required=True, type=Path,
                    help="named voices: <name>/<language>.<clip>; the engine's --tts-default-voices-dir")
    ap.add_argument("--default-voice", required=True, help="the named voice for text alone")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = args.token_file.expanduser().read_text().strip().encode()
    if not token:
        ap.error(f"{args.token_file} is empty")
    voices_dir = args.voices_dir.expanduser()
    default_voice = args.default_voice
    if not voice_clips(default_voice):
        ap.error(f"--default-voice {default_voice}: no clips in {voices_dir / default_voice}")
    languages = load_languages(args.languages_file.expanduser())
    # No read timeout: a long text streams for as long as it takes.
    engine = httpx.AsyncClient(base_url=args.engine_url, timeout=httpx.Timeout(10, read=None))
    hosts = args.host or ["127.0.0.1"]
    log.info("ready on %s, port %d, engine %s, default voice %s", ", ".join(hosts), args.port,
             args.engine_url, default_voice)
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listen(h, args.port) for h in hosts])


if __name__ == "__main__":
    main()
