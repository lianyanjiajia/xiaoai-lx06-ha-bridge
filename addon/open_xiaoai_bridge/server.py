import asyncio
import ctypes
import json
import logging
import os
import re
import socket
import threading
import time
import unicodedata
import uuid
from collections import deque

import aiohttp
import numpy as np
import sherpa_onnx
import websockets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("open-xiaoai-bridge")


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"


with open("/data/options.json", "r", encoding="utf-8") as f:
    OPTS = json.load(f)

HA_URL = OPTS["ha_url"].rstrip("/")
_raw_pub = (OPTS.get("ha_public_url") or "").strip().rstrip("/")
if _raw_pub:
    HA_PUBLIC_URL = _raw_pub
elif "127.0.0.1" in HA_URL or "localhost" in HA_URL:
    _lan_ip = _detect_lan_ip()
    HA_PUBLIC_URL = HA_URL.replace("127.0.0.1", _lan_ip).replace("localhost", _lan_ip)
else:
    HA_PUBLIC_URL = HA_URL

HA_WS = HA_URL.replace("http://", "ws://").replace("https://", "wss://") + "/api/websocket"
HA_TOKEN = OPTS["ha_token"]
PIPELINE_NAME = OPTS.get("pipeline_name", "哈基米")
LOCAL_STT = OPTS.get("local_stt", True)
WAKE_VERIFY = OPTS.get("wake_verify", False)

_speex = ctypes.CDLL("libspeexdsp.so.1")
_speex.speex_echo_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
_speex.speex_echo_state_init.restype = ctypes.c_void_p
_speex.speex_echo_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_speex.speex_echo_cancellation.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_speex.speex_echo_state_destroy.argtypes = [ctypes.c_void_p]
_speex.speex_preprocess_state_init.argtypes = [ctypes.c_int, ctypes.c_int]
_speex.speex_preprocess_state_init.restype = ctypes.c_void_p
_speex.speex_preprocess_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_speex.speex_preprocess_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_speex.speex_preprocess_state_destroy.argtypes = [ctypes.c_void_p]

SAMPLE_RATE = 16000
AEC_FRAME = 160

WAKE_VERIFY_RE = re.compile(
    r"(?:[你您泥尼拟里]?[好号豪浩]|哈)[啊呀]?"
    r"(?:[基吉鸡机几极姬济积季计记技即及级集寄急挤寂激击肌迹籍绩祭剂际继纪奇齐其期七漆起气企弃器汽杰]"
    r"[米密蜜迷谜觅秘咪弥靡幂敏明民]|jimmy|jimi|kimi|gimi|jim)",
    re.IGNORECASE,
)


class Beamformer6Mic:
    """Wake-word-locked GCC-PHAT delay-and-sum beamformer across 6 PDM mics (channels 0..5)."""

    def __init__(self, max_lag: int = 4, ring_len: int = 9600):
        self.max_lag = max_lag
        self.ring_len = ring_len
        self.lags = [0] * 6
        self.hist = np.zeros((max_lag * 2, 6), dtype=np.float32)
        self.wake_ring = deque()
        self.wake_samples = 0

    def push_ring(self, frames_6ch: np.ndarray):
        self.wake_ring.append(frames_6ch)
        self.wake_samples += len(frames_6ch)
        while self.wake_samples > self.ring_len and len(self.wake_ring) > 1:
            removed = self.wake_ring.popleft()
            self.wake_samples -= len(removed)

    def snapshot_ring(self) -> np.ndarray | None:
        if not self.wake_ring or self.wake_samples < 1600:
            return None
        return np.concatenate(list(self.wake_ring), axis=0)[-self.ring_len :].copy()

    def lock_doa_from(self, buf_6ch: np.ndarray | None) -> list[int]:
        """Estimate 6-mic integer delays once from a snapshot buffer via 300-3500Hz GCC-PHAT."""
        if buf_6ch is None or len(buf_6ch) < 1600:
            self.lags = [0] * 6
            return self.lags

        buf = buf_6ch.astype(np.float32)
        buf -= np.mean(buf, axis=0, keepdims=True)
        hp = buf[1:] - 0.95 * buf[:-1]
        if len(hp) < 512:
            self.lags = [0] * 6
            return self.lags

        nfft = 1 << (len(hp) - 1).bit_length()
        freqs = np.fft.rfftfreq(nfft, 1.0 / SAMPLE_RATE)
        band = (freqs >= 300.0) & (freqs <= 3500.0)
        R0 = np.fft.rfft(hp[:, 0], n=nfft)

        new_lags = [0] * 6
        m = self.max_lag
        for ch in range(1, 6):
            Rc = np.fft.rfft(hp[:, ch], n=nfft)
            G = Rc * np.conj(R0)
            G_phat = np.zeros_like(G)
            G_phat[band] = G[band] / (np.abs(G[band]) + 1e-8)
            cc = np.fft.irfft(G_phat, n=nfft)
            vals = [float(cc[d % nfft]) for d in range(-m, m + 1)]
            best_idx = int(np.argmax(vals))
            best_val = vals[best_idx]
            sorted_vals = sorted(vals, reverse=True)
            if best_val > 0.0 and best_val > 1.15 * max(sorted_vals[1], 1e-6):
                new_lags[ch] = best_idx - m
            else:
                new_lags[ch] = 0

        self.lags = new_lags
        return self.lags

    def unlock_doa(self):
        self.lags = [0] * 6

    def process(self, frames_6ch: np.ndarray) -> np.ndarray:
        n = len(frames_6ch)
        if n == 0:
            return np.empty(0, dtype=np.int16)

        cur = frames_6ch.astype(np.float32)
        m = self.max_lag
        padded = np.vstack((self.hist, cur))
        if len(padded) < 2 * m + n:
            pad_len = len(padded) - 2 * m
            if pad_len <= 0:
                self.hist = padded[-2 * m :]
                return frames_6ch[:, 0]
            out_n = pad_len
        else:
            out_n = n

        acc = np.zeros(out_n, dtype=np.float32)
        for ch in range(6):
            start = m + self.lags[ch]
            acc += padded[start : start + out_n, ch]

        self.hist = padded[-2 * m :]
        beam = acc / 6.0
        return np.clip(beam, -32768.0, 32767.0).astype(np.int16)


class SpeexAEC:
    def __init__(self, frame_size: int = AEC_FRAME, filter_length: int = 2048, sample_rate: int = SAMPLE_RATE):
        self.frame_size = frame_size
        self.echo = _speex.speex_echo_state_init(frame_size, filter_length)
        sr = ctypes.c_int(sample_rate)
        _speex.speex_echo_ctl(self.echo, 24, ctypes.byref(sr))
        self.prep = _speex.speex_preprocess_state_init(frame_size, sample_rate)
        _speex.speex_preprocess_ctl(self.prep, 24, ctypes.c_void_p(self.echo))
        self.mic_buf = np.empty(0, dtype=np.int16)
        self.ref_buf = np.empty(0, dtype=np.int16)

    def process(self, mic_i16: np.ndarray, ref_i16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (kws_denoised_i16, stt_linear_echo_only_i16)."""
        self.mic_buf = np.concatenate((self.mic_buf, mic_i16))
        self.ref_buf = np.concatenate((self.ref_buf, ref_i16))
        kws_frames = []
        stt_frames = []
        fs = self.frame_size
        while len(self.mic_buf) >= fs:
            m = np.ascontiguousarray(self.mic_buf[:fs], dtype=np.int16)
            r = np.ascontiguousarray(self.ref_buf[:fs], dtype=np.int16)
            o_echo = np.empty(fs, dtype=np.int16)
            _speex.speex_echo_cancellation(self.echo, m.ctypes.data, r.ctypes.data, o_echo.ctypes.data)
            stt_frames.append(o_echo.copy())
            _speex.speex_preprocess_run(self.prep, o_echo.ctypes.data)
            kws_frames.append(o_echo)
            self.mic_buf = self.mic_buf[fs:]
            self.ref_buf = self.ref_buf[fs:]
        if not kws_frames:
            empty = np.empty(0, dtype=np.int16)
            return empty, empty
        return np.concatenate(kws_frames), np.concatenate(stt_frames)

    def close(self):
        if self.prep:
            _speex.speex_preprocess_state_destroy(self.prep)
            self.prep = None
        if self.echo:
            _speex.speex_echo_state_destroy(self.echo)
            self.echo = None


class MovingAvgHPF:
    """Zero-drift ~100 Hz moving-average high-pass filter outputting float32 in [-1, 1]."""

    def __init__(self, window: int = 161):
        self.window = window
        self.tail = np.zeros(window - 1, dtype=np.float32)

    def reset(self):
        self.tail.fill(0.0)

    def process(self, pcm_i16: np.ndarray) -> np.ndarray:
        x = pcm_i16.astype(np.float32) / 32768.0
        buf = np.concatenate((self.tail, x))
        csum = np.empty(len(buf) + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(buf, dtype=np.float64, out=csum[1:])
        m = self.window
        ma = ((csum[m:] - csum[:-m]) / m).astype(np.float32)
        self.tail = buf[-(m - 1) :]
        return x - ma


class KwsEnhancer:
    """Dedicated 100Hz HPF + smooth dynamic AGC (up to 25x) for far-field wake-word spotting."""

    def __init__(self, target_rms: float = 0.06, max_gain: float = 25.0):
        self.hpf = MovingAvgHPF()
        self.target_rms = target_rms
        self.max_gain = max_gain
        self.gain = 4.0

    def reset(self):
        self.hpf.reset()
        self.gain = 4.0

    def process(self, pcm_i16: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (boosted_kws_f32, unboosted_hp_f32, unboosted_hp_rms)."""
        hp = self.hpf.process(pcm_i16)
        hp_rms = float(np.sqrt(np.mean(hp ** 2)))
        if hp_rms < 0.0005:
            self.gain = 0.85 * self.gain + 0.15 * 4.0
        else:
            desired = min(self.max_gain, max(2.0, self.target_rms / max(hp_rms, 1e-5)))
            alpha = 0.35 if desired < self.gain else 0.25
            self.gain = (1.0 - alpha) * self.gain + alpha * desired
        boosted = (np.tanh(hp * self.gain * 1.1) / 1.1).astype(np.float32)
        return boosted, hp, hp_rms


def normalize_utterance(audio_f32: np.ndarray, target_rms: float = 0.12, max_gain: float = 50.0) -> tuple[np.ndarray, float, float]:
    """Uniformly normalize utterance based on active speech frames (top 30% RMS) with soft limiter."""
    frame_len = 320
    n_frames = len(audio_f32) // frame_len
    if n_frames > 0:
        framed = audio_f32[: n_frames * frame_len].reshape(n_frames, frame_len)
        frm_rms = np.sqrt(np.mean(framed ** 2, axis=1))
        k_top = max(min(5, n_frames), int(np.ceil(n_frames * 0.3)))
        top_rms = np.sort(frm_rms)[-k_top:]
        active_rms = float(np.sqrt(np.mean(top_rms ** 2)))
    else:
        active_rms = float(np.sqrt(np.mean(audio_f32 ** 2)))

    gain = min(max_gain, max(2.0, target_rms / max(active_rms, 1e-5)))
    norm = (np.tanh(audio_f32 * gain * 1.1) / 1.1).astype(np.float32)
    return norm, active_rms, gain


def verify_wake_text(text: str) -> bool:
    cleaned = "".join(ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith("P")).lower()
    if not cleaned:
        return False
    return bool(WAKE_VERIFY_RE.search(cleaned))


def has_meaningful_text(text: str) -> bool:
    for ch in text:
        if not ch.isspace() and not unicodedata.category(ch).startswith("P"):
            return True
    return False


KEYWORDS_TEXT = (
    "n ǐ h ǎo j ī m ǐ :1.5 #0.30 @你好基米\n"
    "n í h ǎo j ī m ǐ :1.5 #0.30 @你好基米\n"
    "n ǐ h ǎo j í m ǐ :1.2 #0.34 @你好基米\n"
    "n í h ǎo j í m ǐ :1.2 #0.34 @你好基米\n"
)

with open("/models/keywords.txt", "w", encoding="utf-8") as kf:
    kf.write(KEYWORDS_TEXT)

kws = sherpa_onnx.KeywordSpotter(
    tokens="/models/tokens.txt",
    encoder="/models/encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    decoder="/models/decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    joiner="/models/joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
    keywords_file="/models/keywords.txt",
    provider="cpu",
    num_threads=1,
    max_active_paths=8,
    keywords_score=1.5,
    keywords_threshold=0.32,
    num_trailing_blanks=1,
)
log.info("Loaded KWS model (num_threads=1, 4 tone-sandhi variants)")

asr = None
_asr_lock = threading.Lock()
if LOCAL_STT:
    sv_int8 = "/models/sensevoice/model.int8.onnx"
    sv_fp32 = "/models/sensevoice/model.onnx"
    sv_model = sv_int8 if os.path.exists(sv_int8) else sv_fp32
    asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=sv_model,
        tokens="/models/sensevoice/tokens.txt",
        num_threads=2,
        sample_rate=SAMPLE_RATE,
        language="zh",
        use_itn=True,
        provider="cpu",
    )
    log.info("Loaded local SenseVoice ASR: %s", sv_model)


def create_vad():
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = "/models/silero_vad.onnx"
    cfg.silero_vad.threshold = 0.35
    cfg.silero_vad.min_silence_duration = 0.45
    cfg.silero_vad.min_speech_duration = 0.15
    cfg.silero_vad.max_speech_duration = 8.0
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = SAMPLE_RATE
    cfg.num_threads = 1
    cfg.provider = "cpu"
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=15.0)


def recognize_local(audio_f32: np.ndarray) -> str:
    if asr is None:
        return ""
    pad = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    padded = np.concatenate((pad, audio_f32.astype(np.float32, copy=False), pad))
    with _asr_lock:
        s = asr.create_stream()
        s.accept_waveform(SAMPLE_RATE, padded)
        asr.decode_stream(s)
        return s.result.text.strip()


class HAAssistClient:
    """Persistent Home Assistant WebSocket client with cached pipeline_id."""

    def __init__(self):
        self.ws = None
        self.pipeline_id = None
        self.msg_id = 1
        self.lock = asyncio.Lock()

    async def _ensure_connected(self):
        if self.ws is not None and getattr(self.ws, "close_code", None) is None:
            return
        self.ws = await websockets.connect(HA_WS, max_size=None, ping_interval=30, ping_timeout=10)
        msg = json.loads(await self.ws.recv())
        if msg.get("type") != "auth_required":
            raise RuntimeError(f"Unexpected HA greeting: {msg}")
        await self.ws.send(json.dumps({"type": "auth", "access_token": HA_TOKEN}))
        auth_res = json.loads(await self.ws.recv())
        if auth_res.get("type") != "auth_ok":
            raise RuntimeError(f"HA auth failed: {auth_res}")

        if not self.pipeline_id:
            req_id = self._next_id()
            await self.ws.send(json.dumps({"id": req_id, "type": "assist_pipeline/pipeline/list"}))
            res = json.loads(await self.ws.recv())
            for p in res.get("result", {}).get("pipelines", []):
                if p.get("name") == PIPELINE_NAME:
                    self.pipeline_id = p.get("id")
                    break
            if not self.pipeline_id and res.get("result", {}).get("pipelines"):
                self.pipeline_id = res["result"]["pipelines"][0]["id"]
            log.info("HA WS connected, cached pipeline '%s' -> %s", PIPELINE_NAME, self.pipeline_id)

    def _next_id(self) -> int:
        self.msg_id += 1
        return self.msg_id

    async def run_text(self, text: str) -> tuple[str | None, str]:
        """Run HA Assist pipeline starting at intent stage (intent -> tts) with 1 retry on stale WS."""
        async with self.lock:
            for attempt in range(2):
                try:
                    await self._ensure_connected()
                    req_id = self._next_id()
                    run_req = {
                        "id": req_id,
                        "type": "assist_pipeline/run",
                        "start_stage": "intent",
                        "end_stage": "tts",
                        "input": {"text": text},
                    }
                    if self.pipeline_id:
                        run_req["pipeline"] = self.pipeline_id
                    await self.ws.send(json.dumps(run_req))

                    tts_url = None
                    reply_text = ""
                    while True:
                        raw = await self.ws.recv()
                        if isinstance(raw, bytes):
                            continue
                        ev = json.loads(raw)
                        if ev.get("id") != req_id:
                            continue
                        if ev.get("type") == "event":
                            etype = ev["event"]["type"]
                            edata = ev["event"].get("data", {})
                            if etype == "intent-end":
                                reply_text = (
                                    edata.get("intent_output", {})
                                    .get("response", {})
                                    .get("speech", {})
                                    .get("plain", {})
                                    .get("speech")
                                    or ""
                                )
                                log.info("Assist reply: %s", reply_text)
                            elif etype == "tts-end":
                                tts_url = edata.get("tts_output", {}).get("url")
                            elif etype == "run-end":
                                break
                            elif etype == "error":
                                log.error("HA Assist error: %s", edata)
                                break
                        elif ev.get("type") == "result" and not ev.get("success", True):
                            log.error("HA Assist request failed: %s", ev)
                            break
                    return tts_url, reply_text
                except websockets.ConnectionClosed:
                    self.ws = None
                    if attempt == 0:
                        log.warning("HA WS stale during run_text, reconnecting once")
                        continue
                    log.warning("HA WS closed unexpectedly during run_text")
                    return None, ""
                except Exception as e:
                    log.exception("Assist text error: %s", e)
                    if self.ws:
                        try:
                            await self.ws.close()
                        except Exception:
                            pass
                        self.ws = None
                    return None, ""
        return None, ""

    async def run_audio_bytes(self, pcm_bytes: bytes) -> tuple[str | None, str]:
        """Fallback cloud STT -> TTS path when local_stt is disabled."""
        async with self.lock:
            for attempt in range(2):
                try:
                    await self._ensure_connected()
                    req_id = self._next_id()
                    run_req = {
                        "id": req_id,
                        "type": "assist_pipeline/run",
                        "start_stage": "stt",
                        "end_stage": "tts",
                        "input": {"sample_rate": SAMPLE_RATE},
                    }
                    if self.pipeline_id:
                        run_req["pipeline"] = self.pipeline_id
                    await self.ws.send(json.dumps(run_req))

                    tts_url = None
                    reply_text = ""
                    while True:
                        raw = await self.ws.recv()
                        if isinstance(raw, bytes):
                            continue
                        ev = json.loads(raw)
                        if ev.get("id") != req_id:
                            continue
                        if ev.get("type") == "event":
                            etype = ev["event"]["type"]
                            edata = ev["event"].get("data", {})
                            if etype == "run-start":
                                hid = edata.get("runner_data", {}).get("stt_binary_handler_id")
                                if hid is not None:
                                    prefix = bytes([hid])
                                    for i in range(0, len(pcm_bytes), 4096):
                                        await self.ws.send(prefix + pcm_bytes[i : i + 4096])
                                    await self.ws.send(prefix)
                            elif etype == "stt-end":
                                log.info("Cloud STT recognized: %s", edata.get("stt_output", {}).get("text"))
                            elif etype == "intent-end":
                                reply_text = (
                                    edata.get("intent_output", {})
                                    .get("response", {})
                                    .get("speech", {})
                                    .get("plain", {})
                                    .get("speech")
                                    or ""
                                )
                                log.info("Assist reply: %s", reply_text)
                            elif etype == "tts-end":
                                tts_url = edata.get("tts_output", {}).get("url")
                            elif etype == "run-end":
                                break
                            elif etype == "error":
                                log.error("HA Assist error: %s", edata)
                                break
                        elif ev.get("type") == "result" and not ev.get("success", True):
                            log.error("HA Assist request failed: %s", ev)
                            break
                    return tts_url, reply_text
                except websockets.ConnectionClosed:
                    self.ws = None
                    if attempt == 0:
                        log.warning("HA WS stale during run_audio_bytes, reconnecting once")
                        continue
                    log.warning("HA WS closed unexpectedly during run_audio_bytes")
                    return None, ""
                except Exception as e:
                    log.exception("Assist stream error: %s", e)
                    if self.ws:
                        try:
                            await self.ws.close()
                        except Exception:
                            pass
                        self.ws = None
                    return None, ""
        return None, ""


ha_client = HAAssistClient()


async def duck_ma_player(duck: bool, saved_state: dict):
    """Temporarily lower Xiaoai-LX06 media_player volume during voice interaction."""
    headers = {"Authorization": f"Bearer {HA_TOKEN}", "Content-Type": "application/json"}
    try:
        async with aiohttp.ClientSession() as session:
            if duck:
                async with session.get(f"{HA_URL}/api/states", headers=headers) as resp:
                    if resp.status != 200:
                        return
                    states = await resp.json()
                    for st in states:
                        eid = st.get("entity_id", "")
                        fn = st.get("attributes", {}).get("friendly_name", "")
                        if eid.startswith("media_player.") and ("xiaoai" in eid.lower() or "xiaoai" in fn.lower()):
                            if st.get("state") == "playing":
                                vol = st.get("attributes", {}).get("volume_level", 0.5)
                                saved_state["entity_id"] = eid
                                saved_state["volume"] = vol
                                await session.post(
                                    f"{HA_URL}/api/services/media_player/volume_set",
                                    headers=headers,
                                    json={"entity_id": eid, "volume_level": min(vol, 0.05)},
                                )
                                break
            elif saved_state.get("entity_id"):
                eid = saved_state.pop("entity_id")
                vol = saved_state.pop("volume", 0.5)
                await session.post(
                    f"{HA_URL}/api/services/media_player/volume_set",
                    headers=headers,
                    json={"entity_id": eid, "volume_level": vol},
                )
    except Exception as e:
        log.debug("Duck player skipped: %s", e)


async def set_wake_led(speaker_ws, on: bool):
    cmd = "/bin/show_led 1 >/dev/null 2>&1 &" if on else "/bin/shut_led 1 >/dev/null 2>&1 &"
    try:
        await speaker_ws.send(json.dumps({
            "Request": {
                "id": str(uuid.uuid4()),
                "command": "run_shell",
                "payload": cmd,
            }
        }))
    except Exception as e:
        log.debug("LED toggle skipped: %s", e)


async def play_tts(speaker_ws, tts_url: str, reply_text: str):
    full_url = tts_url if tts_url.startswith("http") else f"{HA_PUBLIC_URL}{tts_url}"
    full_url = full_url.replace("http://127.0.0.1:8123", HA_PUBLIC_URL)
    log.info("Playing HA TTS: %s", full_url)
    await speaker_ws.send(json.dumps({
        "Request": {
            "id": str(uuid.uuid4()),
            "command": "run_shell",
            "payload": f"ubus call mediaplayer player_play_url '{{\"url\":\"{full_url}\",\"type\":1}}' >/dev/null 2>&1 || true",
        }
    }))
    await asyncio.sleep(max(1.8, min(8.0, len(reply_text) * 0.22)))


async def process_utterance(norm: np.ndarray, active_rms: float, gain: float, speaker_ws, saved_state: dict, state: dict, wake_seq: int):
    dur = len(norm) / SAMPLE_RATE
    try:
        tts_url = None
        reply_text = ""
        if LOCAL_STT and asr is not None:
            t0 = time.monotonic()
            text = await asyncio.to_thread(recognize_local, norm)
            dt = time.monotonic() - t0
            log.info("Local ASR (%.2fs, active_rms=%.4f, gain=%.1fx, %.2fs): %s", dur, active_rms, gain, dt, text)
            if has_meaningful_text(text):
                tts_url, reply_text = await ha_client.run_text(text)
            else:
                log.info("Ignored empty/punctuation-only ASR output")
        else:
            pcm_i16 = np.clip(norm * 32767.0, -32768.0, 32767.0).astype(np.int16)
            log.info("Streaming normalized audio to cloud STT (%.2fs, active_rms=%.4f, gain=%.1fx)", dur, active_rms, gain)
            tts_url, reply_text = await ha_client.run_audio_bytes(pcm_i16.tobytes())

        if tts_url:
            await play_tts(speaker_ws, tts_url, reply_text)
    finally:
        await duck_ma_player(False, saved_state)
        if state.get("wake_seq") == wake_seq:
            await set_wake_led(speaker_ws, False)


async def handle_speaker(ws):
    peer = ws.remote_address
    log.info("Speaker connected: %s", peer)
    await ws.send(json.dumps({
        "Request": {
            "id": str(uuid.uuid4()),
            "command": "start_recording",
            "payload": {
                "pcm": "noop",
                "channels": 8,
                "bits_per_sample": 16,
                "sample_rate": SAMPLE_RATE,
                "period_size": 640,
                "buffer_size": 3200,
            },
        }
    }))

    beamformer = Beamformer6Mic()
    aec = SpeexAEC()
    hpf = MovingAvgHPF()
    kws_enhancer = KwsEnhancer()
    vad = create_vad()
    stream = kws.create_stream()

    state = {
        "recording": False,
        "verifying_wake": False,
        "speech_started": False,
        "pending_speech": False,
        "pending_last_voice_ts": 0.0,
        "wake_ts": 0.0,
        "wake_seq": 0,
        "last_voice_ts": 0.0,
        "utt_chunks": [],
        "utt_samples": 0,
    }
    last_ref_active_ts = 0.0
    got_audio = False
    recent_raw_rms = 0.0
    saved_state = {}
    raw_beam_buf = np.empty(0, dtype=np.int16)

    kws_verify_ring = deque()
    kws_verify_samples = 0
    max_verify_samples = int(1.4 * SAMPLE_RATE)

    pre_roll = deque()
    pre_roll_samples = 0
    max_pre_roll = int(0.80 * SAMPLE_RATE)

    async def activate_wake(doa_buf: np.ndarray | None, ref_low: bool, trigger_ts: float, from_verify: bool = False):
        nonlocal pre_roll_samples
        if ref_low:
            lags = beamformer.lock_doa_from(doa_buf)
            log.info("Locked 6-mic DOA lags: %s", lags)
        else:
            beamformer.unlock_doa()

        state["wake_seq"] += 1
        asyncio.create_task(duck_ma_player(True, saved_state))
        await ws.send(json.dumps({
            "Request": {
                "id": str(uuid.uuid4()),
                "command": "run_shell",
                "payload": "/bin/show_led 1 >/dev/null 2>&1 & aplay -D notify /data/audio/ding.wav >/dev/null 2>&1 & ubus call mediaplayer player_play_operation '{\"action\":\"pause\"}' >/dev/null 2>&1 &",
            }
        }))
        if from_verify and state["pending_speech"]:
            state["speech_started"] = True
            state["last_voice_ts"] = state["pending_last_voice_ts"]
            state["utt_chunks"] = list(pre_roll)
            state["utt_samples"] = pre_roll_samples
            pre_roll.clear()
            pre_roll_samples = 0
        else:
            if not from_verify:
                vad.reset()
            state["speech_started"] = False
            state["last_voice_ts"] = time.monotonic()
            state["utt_chunks"] = []
            state["utt_samples"] = 0
        state["wake_ts"] = trigger_ts
        state["pending_speech"] = False
        state["recording"] = True

    async def _verify_and_trigger(
        verify_audio: np.ndarray,
        doa_buf: np.ndarray | None,
        ref_low: bool,
        trigger_ts: float,
        trig_rms: float,
    ):
        nonlocal pre_roll_samples
        try:
            t0 = time.monotonic()
            norm_v, _, _ = normalize_utterance(verify_audio, target_rms=0.12, max_gain=45.0)
            text = await asyncio.to_thread(recognize_local, norm_v)
            dt = time.monotonic() - t0
            if verify_wake_text(text):
                log.info("Wake verified by SenseVoice (%.2fs, recent_rms=%.4f): %s", dt, trig_rms, text)
                await activate_wake(doa_buf, ref_low, trigger_ts, from_verify=True)
            else:
                log.info("Wake rejected by SenseVoice (%.2fs, recent_rms=%.4f): %s", dt, trig_rms, text)
                pre_roll.clear()
                pre_roll_samples = 0
                state["pending_speech"] = False
                vad.reset()
                kws.reset_stream(stream)
        except Exception as e:
            log.warning("Wake verification error (fallback allow): %s", e)
            await activate_wake(doa_buf, ref_low, trigger_ts, from_verify=True)
        finally:
            state["verifying_wake"] = False

    try:
        async for msg in ws:
            if not isinstance(msg, bytes):
                if '"Response"' in msg:
                    log.info("RX: %s", msg)
                continue

            try:
                obj = json.loads(msg.decode("utf-8"))
                pcm_chunk = bytes(obj.get("bytes", []))
            except Exception:
                pcm_chunk = msg

            usable = len(pcm_chunk) - (len(pcm_chunk) % 16)
            if usable < 16:
                continue

            frames_8ch = np.frombuffer(pcm_chunk[:usable], dtype=np.int16).reshape(-1, 8)
            mics_6ch = frames_8ch[:, 0:6]
            ref_i16 = ((frames_8ch[:, 6].astype(np.int32) + frames_8ch[:, 7].astype(np.int32)) // 2).astype(np.int16)
            ref_rms = float(np.sqrt(np.mean((ref_i16.astype(np.float32) / 32768.0) ** 2)))

            now = time.monotonic()
            if ref_rms > 0.003:
                last_ref_active_ts = now

            if not state["recording"]:
                beamformer.push_ring(mics_6ch)

            beam_i16 = beamformer.process(mics_6ch)
            raw_beam_buf = np.concatenate((raw_beam_buf, beam_i16))

            kws_i16, stt_echo_i16 = aec.process(beam_i16, ref_i16)
            if len(kws_i16) == 0:
                continue

            n_out = len(kws_i16)
            raw_chunk_i16 = raw_beam_buf[:n_out]
            raw_beam_buf = raw_beam_buf[n_out:]

            ref_active = (now - last_ref_active_ts) < 0.35
            kws_src = kws_i16 if ref_active else raw_chunk_i16
            stt_src = stt_echo_i16 if ref_active else raw_chunk_i16

            if not got_audio:
                got_audio = True
                beam_rms = float(np.sqrt(np.mean((beam_i16.astype(np.float32) / 32768.0) ** 2)))
                log.info(
                    "6-Mic Beamforming + 8ch AEC active (%d frames, beam=%.4f, ref=%.4f, local_stt=%s, wake_verify=%s)",
                    n_out, beam_rms, ref_rms, LOCAL_STT, WAKE_VERIFY,
                )

            if state["recording"]:
                if now - state["wake_ts"] > 0.20:
                    hp_f32 = hpf.process(stt_src)
                    hp_rms = float(np.sqrt(np.mean(hp_f32 ** 2)))

                    if ref_rms < 0.004:
                        vad_in = np.tanh(hp_f32 * 25.0).astype(np.float32)
                        vad.accept_waveform(vad_in)

                    vad_speaking = vad.is_speech_detected() or (hp_rms > 0.0025 and ref_rms < 0.003)
                    while not vad.empty():
                        vad.pop()

                    if not state["speech_started"]:
                        pre_roll.append(hp_f32)
                        pre_roll_samples += len(hp_f32)
                        while pre_roll_samples > max_pre_roll and len(pre_roll) > 1:
                            dropped = pre_roll.popleft()
                            pre_roll_samples -= len(dropped)

                        if vad_speaking and (now - state["wake_ts"] > 0.25):
                            state["speech_started"] = True
                            state["last_voice_ts"] = now
                            state["utt_chunks"] = list(pre_roll)
                            state["utt_samples"] = pre_roll_samples
                            pre_roll.clear()
                            pre_roll_samples = 0
                    else:
                        state["utt_chunks"].append(hp_f32)
                        state["utt_samples"] += len(hp_f32)
                        if vad_speaking:
                            state["last_voice_ts"] = now

                    if (
                        (state["speech_started"] and now - state["last_voice_ts"] > 0.35)
                        or (not state["speech_started"] and now - state["wake_ts"] > 4.0)
                        or (now - state["wake_ts"] > 8.0)
                    ):
                        state["recording"] = False
                        beamformer.unlock_doa()
                        kws.reset_stream(stream)
                        vad.reset()
                        pre_roll.clear()
                        pre_roll_samples = 0
                        kws_verify_ring.clear()
                        kws_verify_samples = 0

                        if not state["speech_started"] or state["utt_samples"] < 3200:
                            log.info(
                                "Recording skipped (speech=%s, samples=%d, dur=%.1fs)",
                                state["speech_started"], state["utt_samples"], now - state["wake_ts"],
                            )
                            state["utt_chunks"] = []
                            state["utt_samples"] = 0
                            asyncio.create_task(duck_ma_player(False, saved_state))
                            asyncio.create_task(set_wake_led(ws, False))
                        else:
                            utt = np.concatenate(state["utt_chunks"])
                            state["utt_chunks"] = []
                            state["utt_samples"] = 0
                            norm, active_rms, gain = normalize_utterance(utt)
                            asyncio.create_task(process_utterance(norm, active_rms, gain, ws, saved_state, state, state["wake_seq"]))
                continue

            if state["verifying_wake"]:
                if now - state["wake_ts"] > 0.20:
                    hp_f32 = hpf.process(stt_src)
                    hp_rms = float(np.sqrt(np.mean(hp_f32 ** 2)))
                    if ref_rms < 0.004:
                        vad.accept_waveform(np.tanh(hp_f32 * 25.0).astype(np.float32))
                    if vad.is_speech_detected() or (hp_rms > 0.0025 and ref_rms < 0.003):
                        if now - state["wake_ts"] > 0.25:
                            state["pending_speech"] = True
                            state["pending_last_voice_ts"] = now
                    while not vad.empty():
                        vad.pop()
                    pre_roll.append(hp_f32)
                    pre_roll_samples += len(hp_f32)
                    while pre_roll_samples > max_pre_roll and len(pre_roll) > 1:
                        dropped = pre_roll.popleft()
                        pre_roll_samples -= len(dropped)
                continue

            boosted_kws, raw_hp_f32, raw_hp_rms = kws_enhancer.process(kws_src)
            recent_raw_rms = max(recent_raw_rms * 0.96, raw_hp_rms)

            kws_verify_ring.append(raw_hp_f32)
            kws_verify_samples += len(raw_hp_f32)
            while kws_verify_samples > max_verify_samples and len(kws_verify_ring) > 1:
                dropped = kws_verify_ring.popleft()
                kws_verify_samples -= len(dropped)

            stream.accept_waveform(SAMPLE_RATE, boosted_kws)
            woke = False
            while kws.is_ready(stream):
                kws.decode_stream(stream)
                res = kws.get_result(stream)
                if res:
                    if recent_raw_rms > 0.0006:
                        log.info("KWS candidate: %s (recent_rms=%.4f, kws_gain=%.1fx)", res, recent_raw_rms, kws_enhancer.gain)
                        woke = True
                    else:
                        log.info("Ignored quiet wake (%s, recent_rms=%.4f)", res, recent_raw_rms)
                    kws.reset_stream(stream)
                    break

            if woke:
                doa_buf = beamformer.snapshot_ring()
                ref_low = ref_rms <= 0.004
                hpf.reset()
                pre_roll.clear()
                pre_roll_samples = 0

                if WAKE_VERIFY and LOCAL_STT and asr is not None and kws_verify_ring:
                    verify_audio = np.concatenate(list(kws_verify_ring))[-max_verify_samples:].copy()
                    kws_verify_ring.clear()
                    kws_verify_samples = 0
                    vad.reset()
                    state["wake_ts"] = now
                    state["pending_speech"] = False
                    state["verifying_wake"] = True
                    asyncio.create_task(_verify_and_trigger(verify_audio, doa_buf, ref_low, now, recent_raw_rms))
                else:
                    kws_verify_ring.clear()
                    kws_verify_samples = 0
                    await activate_wake(doa_buf, ref_low, now)
    except websockets.ConnectionClosed:
        log.info("Speaker disconnected: %s", peer)
    except Exception as e:
        log.exception("Error handling speaker: %s", e)
    finally:
        aec.close()


async def main():
    log.info(
        "Starting Open-XiaoAI Bridge (SenseVoice=%s, WakeVerify=%s, HA_PUBLIC_URL=%s) on 0.0.0.0:4399 (Pipeline: %s)",
        LOCAL_STT,
        WAKE_VERIFY,
        HA_PUBLIC_URL,
        PIPELINE_NAME,
    )
    try:
        await ha_client._ensure_connected()
    except Exception as e:
        log.warning("Initial HA WS pre-connect failed (will retry on demand): %s", e)
    async with websockets.serve(handle_speaker, "0.0.0.0", 4399, max_size=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
