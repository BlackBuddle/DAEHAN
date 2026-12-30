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
import io
import json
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
            import sherpa_onnx  # type: ignore[import-not-found]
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


def _synthesize_piper_pcm(voice: Any, clause: str) -> tuple[bytes, int]:
    """Synthesize a single clause into raw mono s16le PCM via piper-tts 1.2/1.3/1.4+ APIs."""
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
            from piper.voice import PiperVoice  # type: ignore[import-not-found]

            self._piper_voice = PiperVoice.load(model_path, config_path=config_path, use_cuda=False)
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
            import sherpa_onnx  # type: ignore[import-not-found]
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
