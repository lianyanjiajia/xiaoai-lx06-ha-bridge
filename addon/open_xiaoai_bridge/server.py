import asyncio
import ctypes
import json
import logging
import os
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

with open("/data/options.json", "r", encoding="utf-8") as f:
    OPTS = json.load(f)

HA_URL = OPTS["ha_url"].rstrip("/")
HA_PUBLIC_URL = (OPTS.get("ha_public_url") or HA_URL).rstrip("/")
HA_WS = HA_URL.replace("http://", "ws://").replace("https://", "wss://") + "/api/websocket"
HA_TOKEN = OPTS["ha_token"]
PIPELINE_NAME = OPTS.get("pipeline_name", "哈基米")
LOCAL_STT = OPTS.get("local_stt", True)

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

    def lock_doa(self) -> list[int]:
        """Estimate 6-mic integer delays once from wake-word ring buffer via 300-3500Hz GCC-PHAT."""
        if not self.wake_ring or self.wake_samples < 1600:
            self.lags = [0] * 6
            return self.lags

        buf = np.concatenate(list(self.wake_ring), axis=0)[-self.ring_len :].astype(np.float32)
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


with open("/models/keywords.txt", "w", encoding="utf-8") as kf:
    kf.write("n ǐ h ǎo j ī m ǐ @你好基米\n")

kws = sherpa_onnx.KeywordSpotter(
    tokens="/models/tokens.txt",
    encoder="/models/encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    decoder="/models/decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    joiner="/models/joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
    keywords_file="/models/keywords.txt",
    provider="cpu",
    num_threads=1,
    max_active_paths=8,
    keywords_score=1.2,
    keywords_threshold=0.38,
    num_trailing_blanks=1,
)
log.info("Loaded KWS model (num_threads=1)")

asr = None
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
    s = asr.create_stream()
    s.accept_waveform(SAMPLE_RATE, padded)
    asr.decode_stream(s)
    return s.result.text.strip()


def has_meaningful_text(text: str) -> bool:
    for ch in text:
        if not ch.isspace() and not unicodedata.category(ch).startswith("P"):
            return True
    return False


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


async def process_utterance(norm: np.ndarray, active_rms: float, gain: float, speaker_ws, saved_state: dict):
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
    vad = create_vad()
    stream = kws.create_stream()

    recording = False
    speech_started = False
    last_voice_ts = 0.0
    wake_ts = 0.0
    last_ref_active_ts = 0.0
    got_audio = False
    recent_rms = 0.0
    saved_state = {}
    raw_beam_buf = np.empty(0, dtype=np.int16)

    pre_roll = deque()
    pre_roll_samples = 0
    max_pre_roll = int(0.35 * SAMPLE_RATE)
    utt_chunks = []
    utt_samples = 0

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

            if not recording:
                beamformer.push_ring(mics_6ch)

            beam_i16 = beamformer.process(mics_6ch)
            raw_beam_buf = np.concatenate((raw_beam_buf, beam_i16))

            kws_i16, stt_echo_i16 = aec.process(beam_i16, ref_i16)
            if len(kws_i16) == 0:
                continue

            n_out = len(kws_i16)
            raw_chunk_i16 = raw_beam_buf[:n_out]
            raw_beam_buf = raw_beam_buf[n_out:]

            kws_samples = kws_i16.astype(np.float32) / 32768.0
            kws_rms = float(np.sqrt(np.mean(kws_samples ** 2)))
            recent_rms = max(recent_rms * 0.96, kws_rms)

            if not got_audio:
                got_audio = True
                beam_rms = float(np.sqrt(np.mean((beam_i16.astype(np.float32) / 32768.0) ** 2)))
                log.info(
                    "6-Mic Beamforming + 8ch AEC active (%d frames, beam=%.4f, ref=%.4f, kws=%.4f, local_stt=%s)",
                    n_out, beam_rms, ref_rms, kws_rms, LOCAL_STT,
                )

            if recording:
                if now - wake_ts > 0.20:
                    stt_src = stt_echo_i16 if (now - last_ref_active_ts) < 0.35 else raw_chunk_i16
                    hp_f32 = hpf.process(stt_src)
                    hp_rms = float(np.sqrt(np.mean(hp_f32 ** 2)))

                    if ref_rms < 0.004:
                        vad_in = np.tanh(hp_f32 * 25.0).astype(np.float32)
                        vad.accept_waveform(vad_in)

                    vad_speaking = vad.is_speech_detected() or (hp_rms > 0.0025 and ref_rms < 0.003)
                    while not vad.empty():
                        vad.pop()

                    if not speech_started:
                        pre_roll.append(hp_f32)
                        pre_roll_samples += len(hp_f32)
                        while pre_roll_samples > max_pre_roll and len(pre_roll) > 1:
                            dropped = pre_roll.popleft()
                            pre_roll_samples -= len(dropped)

                        if vad_speaking and (now - wake_ts > 0.25):
                            speech_started = True
                            last_voice_ts = now
                            utt_chunks = list(pre_roll)
                            utt_samples = pre_roll_samples
                            pre_roll.clear()
                            pre_roll_samples = 0
                    else:
                        utt_chunks.append(hp_f32)
                        utt_samples += len(hp_f32)
                        if vad_speaking:
                            last_voice_ts = now

                    if (
                        (speech_started and now - last_voice_ts > 0.35)
                        or (not speech_started and now - wake_ts > 4.0)
                        or (now - wake_ts > 8.0)
                    ):
                        recording = False
                        beamformer.unlock_doa()
                        kws.reset_stream(stream)
                        vad.reset()

                        if not speech_started or utt_samples < 3200:
                            log.info("Recording skipped (speech=%s, samples=%d, dur=%.1fs)", speech_started, utt_samples, now - wake_ts)
                            utt_chunks = []
                            utt_samples = 0
                            asyncio.create_task(duck_ma_player(False, saved_state))
                        else:
                            utt = np.concatenate(utt_chunks)
                            utt_chunks = []
                            utt_samples = 0
                            frame_len = 320
                            n_frames = len(utt) // frame_len
                            if n_frames > 0:
                                framed = utt[: n_frames * frame_len].reshape(n_frames, frame_len)
                                frm_rms = np.sqrt(np.mean(framed ** 2, axis=1))
                                k_top = max(min(5, n_frames), int(np.ceil(n_frames * 0.3)))
                                top_rms = np.sort(frm_rms)[-k_top:]
                                active_rms = float(np.sqrt(np.mean(top_rms ** 2)))
                            else:
                                active_rms = float(np.sqrt(np.mean(utt ** 2)))

                            gain = min(50.0, max(2.0, 0.12 / max(active_rms, 1e-5)))
                            norm = (np.tanh(utt * gain * 1.1) / 1.1).astype(np.float32)
                            asyncio.create_task(process_utterance(norm, active_rms, gain, ws, saved_state))
                continue

            stream.accept_waveform(SAMPLE_RATE, kws_samples)
            woke = False
            while kws.is_ready(stream):
                kws.decode_stream(stream)
                res = kws.get_result(stream)
                if res:
                    if recent_rms > 0.0006:
                        log.info("Wake word detected: %s (recent_rms=%.4f)", res, recent_rms)
                        woke = True
                    else:
                        log.info("Ignored quiet wake (%s, recent_rms=%.4f)", res, recent_rms)
                    kws.reset_stream(stream)
                    break

            if woke:
                if ref_rms <= 0.004:
                    lags = beamformer.lock_doa()
                    log.info("Locked 6-mic DOA lags: %s", lags)
                else:
                    beamformer.unlock_doa()

                asyncio.create_task(duck_ma_player(True, saved_state))
                await ws.send(json.dumps({
                    "Request": {
                        "id": str(uuid.uuid4()),
                        "command": "run_shell",
                        "payload": "aplay -D notify /data/audio/ding.wav >/dev/null 2>&1 & ubus call mediaplayer player_play_operation '{\"action\":\"pause\"}' >/dev/null 2>&1 &",
                    }
                }))
                vad.reset()
                hpf.reset()
                pre_roll.clear()
                pre_roll_samples = 0
                utt_chunks = []
                utt_samples = 0
                recording = True
                speech_started = False
                wake_ts = now
                last_voice_ts = now
    except websockets.ConnectionClosed:
        log.info("Speaker disconnected: %s", peer)
    except Exception as e:
        log.exception("Error handling speaker: %s", e)
    finally:
        aec.close()


async def main():
    log.info(
        "Starting Open-XiaoAI Bridge (SenseVoice=%s + SileroVAD + GCC-PHAT DOA + 8ch AEC) on 0.0.0.0:4399 (Pipeline: %s)",
        LOCAL_STT,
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
