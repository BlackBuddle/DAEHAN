# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: CPU-only resident ONNX / loopback server STT & streaming sentence TTS ladder,
plus idempotent PID-tracked PipeWire WebRTC AEC module manager.

GPU VRAM INVARIANT:
- Hard-enforces `CUDA_VISIBLE_DEVICES=""` and `HIP_VISIBLE_DEVICES=""` (`0 MiB` GPU VRAM).
- STT ladder: (1) in-process `sherpa_onnx.OfflineRecognizer` (raw float32 PCM, 0 disk .wav),
  (2) persistent loopback `whisper-server` HTTP in-memory WAV,
  (3) bounded `whisper-cli` fallback (temp inside `<repo>/.tmp/` with guaranteed cleanup).
- TTS ladder: (1) in-process `piper.voice.PiperVoice` (CPU ONNX, 22.05 kHz, 0 disk .wav),
  (2) in-process `sherpa_onnx.OfflineTts` (sentence-split, epoch abort < 20 ms,
  stdin PCM pipe to `pw-play`/`paplay`), (3) streaming `piper`/`espeak-ng --stdout` pipe.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import threading
import time
from typing import Any, Callable
from urllib import request as urlrequest
import uuid
import wave

from .audio_dsp import PCM_SAMPLE_RATE, pcm16_to_floats

PCM_CHANNELS: int = 1
PCM_SAMPLE_WIDTH: int = 2
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？\n])\s+")
_ARABIC_INT_RE = re.compile(r"\d+")
_SINO_DIGITS: tuple[str, ...] = ("", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_SINO_UNITS: tuple[tuple[int, str], ...] = ((1000, "천"), (100, "백"), (10, "십"))
_KO_NUM_CHARS: frozenset[str] = frozenset("영일이삼사오육칠팔구십백천")
_KO_CHOSUNG: tuple[str, ...] = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_KO_JUNGSUNG: tuple[str, ...] = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ",
    "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
_KO_JONGSUNG: tuple[str, ...] = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ",
    "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_LIAISON_JONG_TO_CHO: dict[int, int] = {
    1: 0, 2: 1, 4: 2, 7: 3, 8: 5, 16: 6, 17: 7, 19: 9,
    20: 10, 22: 12, 23: 14, 24: 15, 25: 16, 26: 17, 27: 18,
}


def cpu_only_env() -> dict[str, str]:
    """Return environment forcing 0 GPU VRAM allocation for any audio/ASR/TTS child process."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ORT_DISABLE_CUDA"] = "1"
    env.pop("GTK_THEME", None)
    return env


def split_sentences(text: str) -> list[str]:
    """Split Korean/English utterance into short streamable TTS clauses."""
    clean = text.strip()
    if not clean:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
    return parts if parts else [clean]


def pcm16_to_wav_bytes(pcm_s16le: bytes, sample_rate: int = PCM_SAMPLE_RATE) -> bytes:
    """Wrap raw 16 kHz mono s16le PCM into in-memory WAV bytes (0 disk writes)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(PCM_CHANNELS)
        wf.setsampwidth(PCM_SAMPLE_WIDTH)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


def _project_tmp_dir() -> Path:
    repo_root = Path(__file__).resolve().parent.parent.parent
    tmp_dir = repo_root / ".tmp" / "voice_scratch"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir


class ResidentSttAdapter:
    """3-tier CPU-only STT ladder: sherpa-onnx -> loopback whisper-server -> bounded whisper-cli."""

    def __init__(
        self,
        *,
        whisper_server_url: str | None = None,
        sherpa_recognizer: Any | None = None,
        opener: Any | None = None,
    ) -> None:
        self._server_url = (whisper_server_url or os.environ.get("DAEHAN_WHISPER_SERVER_URL", "")).strip()
        self._opener = opener if opener is not None else urlrequest.build_opener(urlrequest.ProxyHandler({}))
        self._recognizer = sherpa_recognizer
        self._sherpa_checked = sherpa_recognizer is not None
        self.last_tier: str = "none"

    def diagnostics_snapshot(self) -> dict[str, Any]:
        return {"last_tier": self.last_tier, "whisper_server_configured": bool(self._server_url)}

    def _ensure_sherpa(self) -> Any | None:
        if self._sherpa_checked:
            return self._recognizer
        self._sherpa_checked = True
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model_dir = os.environ.get("DAEHAN_SHERPA_STT_DIR", "").strip()
        if not model_dir or not os.path.isdir(model_dir):
            return None
        try:
            sherpa_onnx = importlib.import_module("sherpa_onnx")
        except ImportError:
            return None
        sense_model = Path(model_dir) / "model.int8.onnx"
        tokens = Path(model_dir) / "tokens.txt"
        try:
            if sense_model.is_file() and tokens.is_file() and hasattr(sherpa_onnx.OfflineRecognizer, "from_sense_voice"):
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(sense_model), tokens=str(tokens), num_threads=4, provider="cpu", use_itn=True
                )
            else:
                enc = Path(model_dir) / "encoder.int8.onnx"
                dec = Path(model_dir) / "decoder.int8.onnx"
                if enc.is_file() and dec.is_file() and tokens.is_file() and hasattr(sherpa_onnx.OfflineRecognizer, "from_whisper"):
                    self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
                        encoder=str(enc), decoder=str(dec), tokens=str(tokens), num_threads=4, provider="cpu"
                    )
        except Exception:
            self._recognizer = None
        return self._recognizer

    def _transcribe_sherpa(self, pcm_s16le: bytes, sample_rate: int) -> str | None:
        rec = self._ensure_sherpa()
        if rec is None:
            return None
        samples = pcm16_to_floats(pcm_s16le)
        if not samples:
            return ""
        try:
            stream = rec.create_stream()
            stream.accept_waveform(sample_rate, samples)
            rec.decode_stream(stream)
            text = str(getattr(stream.result, "text", "") or "").strip()
            self.last_tier = "sherpa_onnx"
            return text
        except Exception:
            return None

    def _transcribe_whisper_server(self, pcm_s16le: bytes, sample_rate: int) -> str | None:
        if not self._server_url:
            return None
        if not (self._server_url.startswith("http://127.0.0.1") or self._server_url.startswith("http://localhost")):
            return None
        wav_bytes = pcm16_to_wav_bytes(pcm_s16le, sample_rate=sample_rate)
        boundary = f"----DaehanBoundary{uuid.uuid4().hex}"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("ascii") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
        req = urlrequest.Request(
            f"{self._server_url.rstrip('/')}/inference",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=8.0) as resp:
                raw = resp.read(262_144).decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                text = str(parsed.get("text", "")).strip() if isinstance(parsed, dict) else ""
                self.last_tier = "whisper_server"
                return text
        except Exception:
            return None

    def _transcribe_whisper_cli(self, pcm_s16le: bytes, sample_rate: int) -> str:
        asr_bin = shutil.which("whisper-cli") or shutil.which("whisper")
        if not asr_bin:
            return ""
        scratch = _project_tmp_dir() / f"asr_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        scratch.mkdir(parents=True, exist_ok=True)
        wav_path = scratch / "capture.wav"
        try:
            wav_path.write_bytes(pcm16_to_wav_bytes(pcm_s16le, sample_rate=sample_rate))
            base = os.path.basename(asr_bin).lower()
            if base == "whisper":
                cmd = [asr_bin, str(wav_path), "--device", "cpu", "--output_format", "txt", "--output_dir", str(scratch)]
            else:
                cmd = [asr_bin, "-f", str(wav_path), "--no-timestamps"]
                model_path = os.environ.get("DAEHAN_WHISPER_MODEL", "").strip()
                if model_path and os.path.isfile(model_path):
                    cmd.extend(["-m", model_path])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0, env=cpu_only_env(), check=False)
            if res.returncode == 0:
                self.last_tier = "whisper_cli"
                txt_path = scratch / "capture.txt"
                if txt_path.is_file():
                    txt = txt_path.read_text(encoding="utf-8", errors="replace").strip()
                    if txt:
                        return txt
                return res.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return ""

    def transcribe(self, pcm_s16le: bytes, sample_rate: int = PCM_SAMPLE_RATE) -> str:
        if not pcm_s16le:
            return ""
        out = self._transcribe_sherpa(pcm_s16le, sample_rate)
        if out is not None:
            return out
        out = self._transcribe_whisper_server(pcm_s16le, sample_rate)
        if out is not None:
            return out
        return self._transcribe_whisper_cli(pcm_s16le, sample_rate)


def _int_to_sino_ko(n: int) -> str:
    if n == 0:
        return "영"
    out: list[str] = []
    rem = n
    for unit_val, unit_ch in _SINO_UNITS:
        d, rem = divmod(rem, unit_val)
        if d > 0:
            out.append(("" if d == 1 else _SINO_DIGITS[d]) + unit_ch)
    if rem > 0:
        out.append(_SINO_DIGITS[rem])
    return "".join(out)


def _apply_ko_liaison(word: str) -> str:
    chars = list(word)
    for i in range(len(chars) - 1):
        c1, c2 = ord(chars[i]), ord(chars[i + 1])
        if not (0xAC00 <= c1 <= 0xD7A3 and 0xAC00 <= c2 <= 0xD7A3):
            continue
        o1, o2 = c1 - 0xAC00, c2 - 0xAC00
        jong1 = o1 % 28
        cho2 = o2 // 588
        new_cho2 = _LIAISON_JONG_TO_CHO.get(jong1)
        if new_cho2 is not None and cho2 == 11:
            chars[i] = chr(0xAC00 + (o1 - jong1))
            chars[i + 1] = chr(0xAC00 + (new_cho2 * 588) + (o2 % 588))
    return "".join(chars)


def encode_snap_korean_tokens(text: str, tok_map: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Offline Korean prosody/phoneme + POS encoder for `has_pos_input: true` 22.05 kHz ONNX voices."""
    normalized = _ARABIC_INT_RE.sub(
        lambda m: _int_to_sino_ko(int(m.group(0))) if int(m.group(0)) <= 9999 else m.group(0),
        text.strip(),
    )
    token_stream: list[tuple[str, int]] = [("^", 1)]
    words = normalized.split()
    for idx, raw_word in enumerate(words):
        pause_tok: tuple[str, int] | None = None
        trimmed = raw_word
        while trimmed and trimmed[-1] in ".,?!~":
            ch = trimmed[-1]
            if pause_tok is None:
                pause_tok = (".", 6) if ch in ".?!" else (",", 5)
            trimmed = trimmed[:-1]
        if trimmed:
            if all(c in _KO_NUM_CHARS for c in trimmed):
                pos_id = 11
            elif any(("a" <= c <= "z") or ("A" <= c <= "Z") for c in trimmed):
                pos_id = 9
            elif trimmed.endswith(("다", "요", "죠", "까")):
                pos_id = 32
            else:
                pos_id = 8
            for ch in _apply_ko_liaison(trimmed):
                cp = ord(ch)
                if 0xAC00 <= cp <= 0xD7A3:
                    off = cp - 0xAC00
                    cho, rem = divmod(off, 588)
                    jung, jong = divmod(rem, 28)
                    token_stream.append((_KO_CHOSUNG[cho], pos_id))
                    token_stream.append((_KO_JUNGSUNG[jung], pos_id))
                    if jong > 0:
                        token_stream.append((_KO_JONGSUNG[jong], pos_id))
                elif ch in tok_map:
                    token_stream.append((ch, pos_id))
        if pause_tok is not None:
            token_stream.append(pause_tok)
        if idx + 1 < len(words):
            token_stream.append((" ", 3))
    token_stream.append(("$", 2))
    inter_tokens: list[int] = [0]
    inter_pos: list[int] = [0]
    for sym, pid in token_stream:
        val = tok_map.get(sym)
        if val is None:
            continue
        tids = val if isinstance(val, (list, tuple)) else (val,)
        for tid in tids:
            inter_tokens.extend((int(tid), 0))
            inter_pos.extend((pid, 0))
    return inter_tokens, inter_pos


def _flatten_audio_to_s16le(audio: Any) -> bytes:
    if hasattr(audio, "dtype") and hasattr(audio, "reshape") and hasattr(audio, "tobytes"):
        np = importlib.import_module("numpy")
        clipped = np.clip(np.nan_to_num(audio.astype(np.float32).reshape(-1)), -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()
    flat: list[int] = []

    def _walk(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for sub in item:
                _walk(sub)
        else:
            v = float(item)
            if not math.isfinite(v):
                v = 0.0
            flat.append(int(max(-1.0, min(1.0, v)) * 32767.0))

    _walk(audio)
    return struct.pack(f"<{len(flat)}h", *flat) if flat else b""


class SnapKoreanOnnxVoice:
    """100% offline CPU-only resident ONNX runner for `has_pos_input: true` 22.05 kHz Korean voices."""

    def __init__(self, session: Any, config: dict[str, Any], speaker_id: int | None = None) -> None:
        self._session = session
        self._tok_map: dict[str, Any] = dict(config.get("phoneme_id_map") or {})
        audio_cfg = config.get("audio") or {}
        self.sample_rate: int = int(audio_cfg.get("sample_rate", 22_050) or 22_050)
        self.config = type("_Cfg", (), {"sample_rate": self.sample_rate})()
        inf_cfg = config.get("inference") or {}
        self._scales: tuple[float, float, float] = (
            float(inf_cfg.get("noise_scale", 0.20)),
            float(inf_cfg.get("length_scale", 1.0)),
            float(inf_cfg.get("noise_w", 0.40)),
        )
        num_speakers = max(1, int(config.get("num_speakers", 1) or 1))
        if speaker_id is None:
            try:
                speaker_id = int(os.environ.get("DAEHAN_PIPER_SPEAKER_ID", "3").strip() or "3")
            except ValueError:
                speaker_id = 3
        self.speaker_id: int = max(0, min(num_speakers - 1, int(speaker_id)))

    @classmethod
    def load(cls, model_path: str, config_path: str) -> SnapKoreanOnnxVoice:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["HIP_VISIBLE_DEVICES"] = ""
        os.environ["ORT_DISABLE_CUDA"] = "1"
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        ort = importlib.import_module("onnxruntime")
        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        return cls(session, cfg)

    def synthesize_pcm(self, clause: str) -> tuple[bytes, int]:
        inter_tokens, inter_pos = encode_snap_korean_tokens(clause, self._tok_map)
        if len(inter_tokens) <= 3:
            return b"", self.sample_rate
        try:
            np = importlib.import_module("numpy")
            feeds: dict[str, Any] = {
                "input": np.asarray([inter_tokens], dtype=np.int64),
                "pos": np.asarray([inter_pos], dtype=np.int64),
                "input_lengths": np.asarray([len(inter_tokens)], dtype=np.int64),
                "scales": np.asarray(self._scales, dtype=np.float32),
                "sid": np.asarray([self.speaker_id], dtype=np.int64),
            }
        except ImportError:
            feeds = {
                "input": [inter_tokens],
                "pos": [inter_pos],
                "input_lengths": [len(inter_tokens)],
                "scales": list(self._scales),
                "sid": [self.speaker_id],
            }
        outputs = self._session.run(None, feeds)
        return (_flatten_audio_to_s16le(outputs[0]) if outputs else b""), self.sample_rate


def _synthesize_piper_pcm(voice: Any, clause: str) -> tuple[bytes, int]:
    """Synthesize a single clause into raw mono s16le PCM via SnapKorean or piper-tts 1.2/1.3/1.4+."""
    if hasattr(voice, "synthesize_pcm"):
        return voice.synthesize_pcm(clause)
    sample_rate = int(getattr(getattr(voice, "config", None), "sample_rate", 22_050) or 22_050)
    if hasattr(voice, "synthesize_stream_raw"):
        return b"".join(bytes(c) for c in voice.synthesize_stream_raw(clause)), sample_rate
    if hasattr(voice, "synthesize"):
        parts: list[bytes] = []
        for chunk in voice.synthesize(clause):
            if isinstance(chunk, (bytes, bytearray)):
                parts.append(bytes(chunk))
            else:
                raw = getattr(chunk, "audio_int16_bytes", b"")
                if raw:
                    parts.append(bytes(raw))
        return b"".join(parts), sample_rate
    if hasattr(voice, "synthesize_wav"):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(clause, wf)
        buf.seek(0)
        with wave.open(buf, "rb") as rf:
            sr = int(rf.getframerate() or sample_rate)
            return rf.readframes(rf.getnframes()), sr
    return b"", sample_rate


class StreamingTtsAdapter:
    """3-tier CPU-only streaming sentence TTS with epoch abort (< 20 ms) and 0 temp .wav files."""

    def __init__(
        self,
        *,
        piper_voice: Any | None = None,
        sherpa_tts: Any | None = None,
        pcm_sink: Callable[[bytes, int], bool] | None = None,
    ) -> None:
        self._piper_voice = piper_voice
        self._piper_checked = piper_voice is not None
        self._tts = sherpa_tts
        self._sherpa_checked = sherpa_tts is not None
        self._pcm_sink = pcm_sink
        self._lock = threading.Lock()
        self._epoch: int = 0
        self._active_proc: subprocess.Popen[bytes] | None = None
        self._active_text: str = ""
        self._speaking: bool = False
        self.last_tier: str = "none"

    def diagnostics_snapshot(self) -> dict[str, Any]:
        return {"last_tier": self.last_tier, "speaking": self._speaking, "epoch": self._epoch}

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def active_text(self) -> str:
        with self._lock:
            return self._active_text if self._speaking else ""

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def bump_epoch(self) -> int:
        """Abort current streaming playback immediately (< 20 ms) by incrementing epoch."""
        with self._lock:
            self._epoch += 1
            new_epoch = self._epoch
            proc = self._active_proc
            self._active_proc = None
            self._speaking = False
            self._active_text = ""
        if proc is not None:
            self._kill_proc(proc)
        return new_epoch

    @staticmethod
    def _kill_proc(proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.02)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except OSError:
            pass

    def _ensure_piper_voice(self) -> Any | None:
        if self._piper_checked:
            return self._piper_voice
        self._piper_checked = True
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["HIP_VISIBLE_DEVICES"] = ""
        os.environ["ORT_DISABLE_CUDA"] = "1"
        model_path = os.environ.get("DAEHAN_PIPER_MODEL", "").strip()
        if not model_path or not os.path.isfile(model_path):
            return None
        env_cfg = os.environ.get("DAEHAN_PIPER_CONFIG", "").strip()
        if env_cfg and os.path.isfile(env_cfg):
            config_path: str | None = env_cfg
        elif os.path.isfile(f"{model_path}.json"):
            config_path = f"{model_path}.json"
        else:
            config_path = None
        try:
            if config_path is not None:
                cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
                if isinstance(cfg, dict) and cfg.get("has_pos_input") is True:
                    self._piper_voice = SnapKoreanOnnxVoice.load(model_path, config_path)
                    return self._piper_voice
            piper_voice_cls = importlib.import_module("piper.voice").PiperVoice
            self._piper_voice = piper_voice_cls.load(model_path, config_path=config_path, use_cuda=False)
        except Exception:
            self._piper_voice = None
        return self._piper_voice

    def _ensure_sherpa_tts(self) -> Any | None:
        if self._sherpa_checked:
            return self._tts
        self._sherpa_checked = True
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model_path = os.environ.get("DAEHAN_SHERPA_TTS_MODEL", "").strip()
        tokens_path = os.environ.get("DAEHAN_SHERPA_TTS_TOKENS", "").strip()
        if not (model_path and os.path.isfile(model_path) and tokens_path and os.path.isfile(tokens_path)):
            return None
        try:
            sherpa_onnx = importlib.import_module("sherpa_onnx")
            espeak_dir = Path(model_path).parent / "espeak-ng-data"
            data_dir = str(espeak_dir) if espeak_dir.is_dir() else ""
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=model_path, tokens=tokens_path, data_dir=data_dir
                    ),
                    provider="cpu",
                    num_threads=2,
                )
            )
            self._tts = sherpa_onnx.OfflineTts(cfg)
        except Exception:
            self._tts = None
        return self._tts

    def _play_pcm_stream(self, pcm_bytes: bytes, sample_rate: int, my_epoch: int) -> bool:
        if self.epoch != my_epoch:
            return False
        if self._pcm_sink is not None:
            return bool(self._pcm_sink(pcm_bytes, sample_rate))
        player = shutil.which("pw-play") or shutil.which("paplay")
        if not player:
            return False
        cmd = (
            [player, "--raw", "--rate", str(sample_rate), "--channels", "1", "--format", "s16", "-"]
            if os.path.basename(player) == "pw-play"
            else [player, "--raw", f"--rate={sample_rate}", "--channels=1", "--format=s16le"]
        )
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=cpu_only_env())
        with self._lock:
            if self._epoch != my_epoch:
                self._kill_proc(proc)
                return False
            self._active_proc = proc
        try:
            assert proc.stdin is not None
            chunk_sz = 3200
            for off in range(0, len(pcm_bytes), chunk_sz):
                if self.epoch != my_epoch:
                    self._kill_proc(proc)
                    return False
                proc.stdin.write(pcm_bytes[off : off + chunk_sz])
            proc.stdin.close()
            proc.wait(timeout=10.0)
            return proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            self._kill_proc(proc)
            return False
        finally:
            with self._lock:
                if self._active_proc is proc:
                    self._active_proc = None

    def speak_streaming(self, text: str) -> bool:
        """Synthesize and stream sentence-by-sentence; stops immediately when epoch changes."""
        clauses = split_sentences(text)
        if not clauses:
            return False
        with self._lock:
            my_epoch = self._epoch
            self._speaking = True
            self._active_text = text.strip()
        ok_any = False
        try:
            piper_voice = self._ensure_piper_voice()
            if piper_voice is not None:
                for clause in clauses:
                    if self.epoch != my_epoch:
                        return False
                    pcm, sr = _synthesize_piper_pcm(piper_voice, clause)
                    if not pcm:
                        return False
                    self.last_tier = "piper_onnx_resident"
                    if not self._play_pcm_stream(pcm, sr, my_epoch):
                        return False
                    ok_any = True
                return ok_any
            tts = self._ensure_sherpa_tts()
            for clause in clauses:
                if self.epoch != my_epoch:
                    return False
                if tts is not None:
                    audio = tts.generate(clause)
                    samples = getattr(audio, "samples", [])
                    sr = int(getattr(audio, "sample_rate", PCM_SAMPLE_RATE))
                    pcm = struct.pack(f"<{len(samples)}h", *[max(-32768, min(32767, int(s * 32767.0))) for s in samples])
                    self.last_tier = "sherpa_onnx_tts"
                    if not self._play_pcm_stream(pcm, sr, my_epoch):
                        return False
                    ok_any = True
                else:
                    ok_clause = self._speak_pipe_fallback(clause, my_epoch)
                    if not ok_clause:
                        return ok_any
                    ok_any = True
            return ok_any
        finally:
            with self._lock:
                if self._epoch == my_epoch:
                    self._speaking = False
                    self._active_text = ""

    def _speak_pipe_fallback(self, clause: str, my_epoch: int) -> bool:
        piper = shutil.which("piper")
        piper_model = os.environ.get("DAEHAN_PIPER_MODEL", "").strip()
        if piper and piper_model and os.path.isfile(piper_model):
            res = subprocess.run(
                [piper, "--model", piper_model, "--output-raw"],
                input=clause.encode("utf-8"),
                capture_output=True,
                timeout=8.0,
                env=cpu_only_env(),
                check=False,
            )
            if res.returncode == 0 and res.stdout:
                self.last_tier = "piper_pipe"
                return self._play_pcm_stream(res.stdout, 22_050, my_epoch)
        espeak = shutil.which("espeak-ng")
        if espeak:
            res = subprocess.run(
                [espeak, "-v", "ko", "--stdout", "--", clause],
                capture_output=True,
                timeout=8.0,
                env=cpu_only_env(),
                check=False,
            )
            if res.returncode == 0 and len(res.stdout) > 44:
                self.last_tier = "espeak_pipe"
                return self._play_pcm_stream(res.stdout[44:], 22_050, my_epoch)
        return False


@dataclass
class PipeWireWebRtcAec:
    """Idempotent PID-tracked PipeWire/Pulse `module-echo-cancel` (aec_method=webrtc) guard."""

    module_id: int | None = None
    owner_pid: int = 0

    def load(self) -> int | None:
        if self.module_id is not None:
            return self.module_id
        pactl = shutil.which("pactl")
        if not pactl:
            return None
        try:
            res = subprocess.run(
                [pactl, "load-module", "module-echo-cancel", "aec_method=webrtc", f"source_name=daehan_aec_{os.getpid()}"],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=cpu_only_env(),
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip().isdigit():
                self.module_id = int(res.stdout.strip())
                self.owner_pid = os.getpid()
                atexit.register(self.unload)
                return self.module_id
        except (OSError, subprocess.SubprocessError):
            return None
        return None

    def unload(self) -> bool:
        mod_id = self.module_id
        if mod_id is None:
            return False
        self.module_id = None
        atexit.unregister(self.unload)
        pactl = shutil.which("pactl")
        if not pactl:
            return False
        try:
            res = subprocess.run(
                [pactl, "unload-module", str(mod_id)],
                capture_output=True,
                timeout=3.0,
                env=cpu_only_env(),
                check=False,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
