# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""CPU-only PipeWire voice pipeline with pure-Python RMS/ZCR VAD, pluggable local ASR/TTS,
and instant barge-in cancellation.

GPU VRAM INVARIANT:
- Every audio/ASR/TTS subprocess runs with `CUDA_VISIBLE_DEVICES=""` so 0 B GPU VRAM is ever used.
- Gracefully degrades to text-first operation when PipeWire or ASR/TTS binaries are absent.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import math
import os
import selectors
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from typing import Callable

PCM_SAMPLE_RATE: int = 16_000
PCM_CHANNELS: int = 1
PCM_SAMPLE_WIDTH: int = 2  # s16le
MAX_CAPTURE_SECONDS: float = 15.0


def cpu_only_env() -> dict[str, str]:
    """Return environment forcing 0 GPU VRAM allocation for any audio/ASR/TTS child process."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env.pop("GTK_THEME", None)
    return env


@dataclass(frozen=True)
class VadFrameResult:
    rms: float
    zcr: float
    is_speech: bool
    barge_in_triggered: bool


class VoiceActivityDetector:
    """Pure-Python 16 kHz mono s16le RMS + Zero-Crossing Rate (ZCR) VAD with barge-in trigger."""

    def __init__(
        self,
        rms_threshold: float = 0.025,
        zcr_min: float = 0.015,
        zcr_max: float = 0.45,
        speech_frames_to_trigger: int = 2,
        silence_frames_to_end: int = 10,
    ) -> None:
        self._rms_threshold = float(rms_threshold)
        self._zcr_min = float(zcr_min)
        self._zcr_max = float(zcr_max)
        self._speech_frames_to_trigger = max(1, int(speech_frames_to_trigger))
        self._silence_frames_to_end = max(1, int(silence_frames_to_end))
        self._consec_speech: int = 0
        self._consec_silence: int = 0
        self._in_speech: bool = False

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._consec_speech = 0
        self._consec_silence = 0
        self._in_speech = False

    @staticmethod
    def compute_rms_and_zcr(pcm_s16le: bytes) -> tuple[float, float]:
        n_samples = len(pcm_s16le) // 2
        if n_samples == 0:
            return (0.0, 0.0)
        samples = struct.unpack(f"<{n_samples}h", pcm_s16le[: n_samples * 2])
        sq_sum = 0.0
        zero_crossings = 0
        prev = samples[0]
        for s in samples:
            norm = s / 32768.0
            sq_sum += norm * norm
            if (prev >= 0 and s < 0) or (prev < 0 and s >= 0):
                zero_crossings += 1
            prev = s
        rms = math.sqrt(sq_sum / float(n_samples))
        zcr = zero_crossings / float(max(1, n_samples - 1))
        return (rms, zcr)

    def process_frame(self, pcm_s16le: bytes, tts_active: bool = False) -> VadFrameResult:
        rms, zcr = self.compute_rms_and_zcr(pcm_s16le)
        frame_speech = (rms >= self._rms_threshold) and (self._zcr_min <= zcr <= self._zcr_max)
        if frame_speech:
            self._consec_speech += 1
            self._consec_silence = 0
            if self._consec_speech >= self._speech_frames_to_trigger:
                self._in_speech = True
        else:
            self._consec_speech = 0
            self._consec_silence += 1
            if self._consec_silence >= self._silence_frames_to_end:
                self._in_speech = False

        barge_in = bool(tts_active and self._in_speech)
        return VadFrameResult(
            rms=rms,
            zcr=zcr,
            is_speech=self._in_speech,
            barge_in_triggered=barge_in,
        )


@dataclass(frozen=True)
class VoiceCapabilities:
    pw_record: str | None
    pw_play: str | None
    asr_binary: str | None
    tts_binary: str | None
    gpu_vram_mib: int = 0

    @property
    def capture_available(self) -> bool:
        return self.pw_record is not None

    @property
    def playback_available(self) -> bool:
        return self.pw_play is not None

    @property
    def asr_available(self) -> bool:
        return self.asr_binary is not None

    @property
    def tts_available(self) -> bool:
        return self.tts_binary is not None

    @property
    def available(self) -> bool:
        return self.capture_available and (self.asr_available or self.tts_available)

    def status_summary_ko(self) -> str:
        parts: list[str] = []
        parts.append("PipeWire 녹음 가능" if self.capture_available else "PipeWire 미설치")
        parts.append(f"ASR:{os.path.basename(self.asr_binary)}" if self.asr_binary else "ASR 미설치(텍스트 우선)")
        parts.append(f"TTS:{os.path.basename(self.tts_binary)}" if self.tts_binary else "TTS 미설치")
        parts.append("GPU VRAM 점유 0 MiB")
        return " · ".join(parts)


class PipeWireVoicePipeline:
    """CPU-only PipeWire voice capture/playback with pluggable local ASR/TTS and barge-in."""

    def __init__(
        self,
        vad: VoiceActivityDetector | None = None,
        asr_hook: Callable[[bytes], str] | None = None,
        tts_hook: Callable[[str], bytes | None] | None = None,
    ) -> None:
        self.vad = vad if vad is not None else VoiceActivityDetector()
        self._asr_hook = asr_hook
        self._tts_hook = tts_hook
        self._lock = threading.Lock()
        self._active_play_proc: subprocess.Popen[bytes] | None = None
        self._active_record_proc: subprocess.Popen[bytes] | None = None
        self._tts_playing: bool = False
        self._barge_in_count: int = 0
        atexit.register(self.close)

    def close(self) -> None:
        atexit.unregister(self.close)
        self.stop_recording()
        self.barge_in()

    @property
    def tts_playing(self) -> bool:
        with self._lock:
            return self._tts_playing

    @property
    def barge_in_count(self) -> int:
        with self._lock:
            return self._barge_in_count

    @staticmethod
    def probe_capabilities() -> VoiceCapabilities:
        pw_record = shutil.which("pw-record")
        pw_play = shutil.which("pw-play")
        asr = shutil.which("whisper-cli") or shutil.which("whisper")

        # Align TTS capability detection strictly with backends implemented in speak()
        tts: str | None = None
        piper_bin = shutil.which("piper")
        piper_model = os.environ.get("DAEHAN_PIPER_MODEL", "").strip()
        if piper_bin and pw_play and piper_model and os.path.isfile(piper_model):
            tts = piper_bin
        else:
            espeak_bin = shutil.which("espeak-ng")
            if espeak_bin and pw_play:
                tts = espeak_bin
            else:
                tts = shutil.which("spd-say")

        return VoiceCapabilities(
            pw_record=pw_record,
            pw_play=pw_play,
            asr_binary=asr,
            tts_binary=tts,
            gpu_vram_mib=0,
        )

    @staticmethod
    def build_asr_command(asr_binary: str, wav_path: str, out_dir: str) -> list[str]:
        """Build per-binary CPU-only ASR CLI argv without shell."""
        base = os.path.basename(asr_binary).lower()
        if base == "whisper":
            return [
                asr_binary,
                wav_path,
                "--device",
                "cpu",
                "--output_format",
                "txt",
                "--output_dir",
                out_dir,
            ]
        cmd = [asr_binary, "-f", wav_path, "--no-timestamps"]
        model_path = os.environ.get("DAEHAN_WHISPER_MODEL", "").strip()
        if model_path and os.path.isfile(model_path):
            cmd.extend(["-m", model_path])
        return cmd

    def barge_in(self) -> bool:
        """Immediately terminate active TTS / pw-play playback (zero orphan PIDs)."""
        with self._lock:
            proc = self._active_play_proc
            was_playing = self._tts_playing or (proc is not None and proc.poll() is None)
            self._tts_playing = False
            self._active_play_proc = None
            if was_playing:
                self._barge_in_count += 1
        if proc is not None:
            self._terminate_proc(proc)
        return was_playing

    def stop_recording(self) -> None:
        with self._lock:
            proc = self._active_record_proc
            self._active_record_proc = None
        if proc is not None:
            self._terminate_proc(proc)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=0.3)
        except OSError:
            pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

    def check_barge_in_frame(self, pcm_s16le: bytes) -> VadFrameResult:
        """Feed one mic PCM frame; if speech starts while TTS is playing, cancel TTS immediately."""
        res = self.vad.process_frame(pcm_s16le, tts_active=self.tts_playing)
        if res.barge_in_triggered:
            self.barge_in()
        return res

    def record_push_to_talk(self, max_seconds: float = 5.0) -> bytes:
        """Capture bounded 16 kHz mono s16le PCM via `pw-record` (0 shell, 0 VRAM)."""
        caps = self.probe_capabilities()
        if not caps.pw_record:
            return b""
        # Terminate any prior active capture child before spawning a new one
        self.stop_recording()
        duration = max(0.2, min(MAX_CAPTURE_SECONDS, float(max_seconds)))
        target_bytes = int(duration * PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH)
        deadline = time.monotonic() + duration + 1.0
        cmd = [
            caps.pw_record,
            "--rate",
            str(PCM_SAMPLE_RATE),
            "--channels",
            str(PCM_CHANNELS),
            "--format",
            "s16",
            "-",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=cpu_only_env(),
        )
        with self._lock:
            prev = self._active_record_proc
            self._active_record_proc = proc
        if prev is not None and prev is not proc:
            self._terminate_proc(prev)

        chunks: list[bytes] = []
        total = 0
        sel: selectors.BaseSelector | None = None
        try:
            assert proc.stdout is not None
            if os.name == "posix":
                sel = selectors.DefaultSelector()
                fd = proc.stdout.fileno()
                sel.register(fd, selectors.EVENT_READ)
                while total < target_bytes:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    ready = sel.select(timeout=min(0.25, rem))
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    chunk = os.read(fd, min(3200, target_bytes - total))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
            else:
                while total < target_bytes and time.monotonic() < deadline:
                    chunk = proc.stdout.read(min(3200, target_bytes - total))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
        finally:
            if sel is not None:
                try:
                    sel.close()
                except Exception:
                    pass
            with self._lock:
                if self._active_record_proc is proc:
                    self._active_record_proc = None
            self._terminate_proc(proc)
        return b"".join(chunks)

    @staticmethod
    def default_asr_hook(pcm_s16le: bytes) -> str:
        """Default local CPU-only ASR hook delegating to installed whisper binary."""
        caps = PipeWireVoicePipeline.probe_capabilities()
        if not pcm_s16le or not caps.asr_binary:
            return ""
        with tempfile.TemporaryDirectory(prefix="solace-asr-") as tmp_dir:
            wav_path = os.path.join(tmp_dir, "capture.wav")
            try:
                with wave.open(wav_path, "wb") as wf:
                    wf.setnchannels(PCM_CHANNELS)
                    wf.setsampwidth(PCM_SAMPLE_WIDTH)
                    wf.setframerate(PCM_SAMPLE_RATE)
                    wf.writeframes(pcm_s16le)
                cmd = PipeWireVoicePipeline.build_asr_command(caps.asr_binary, wav_path, tmp_dir)
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15.0, env=cpu_only_env(), check=False)
                if res.returncode == 0:
                    txt_path = os.path.join(tmp_dir, "capture.txt")
                    if os.path.isfile(txt_path):
                        with open(txt_path, "r", encoding="utf-8", errors="replace") as fh:
                            text_out = fh.read().strip()
                        if text_out:
                            return text_out
                    return res.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                return ""
        return ""

    @staticmethod
    def default_tts_hook(text: str) -> bytes | None:
        """Default local CPU-only WAV synthesis hook (piper or espeak-ng)."""
        clean = text.strip()
        caps = PipeWireVoicePipeline.probe_capabilities()
        if not clean or not caps.tts_binary or not caps.pw_play:
            return None
        base = os.path.basename(caps.tts_binary).lower()
        try:
            if base == "piper":
                piper_model = os.environ.get("DAEHAN_PIPER_MODEL", "").strip()
                if not piper_model or not os.path.isfile(piper_model):
                    return None
                synth = subprocess.run(
                    [caps.tts_binary, "--model", piper_model, "--output_file", "-"],
                    input=clean.encode("utf-8"),
                    capture_output=True,
                    timeout=10.0,
                    env=cpu_only_env(),
                    check=False,
                )
                return synth.stdout if (synth.returncode == 0 and synth.stdout) else None
            if base == "espeak-ng":
                synth = subprocess.run(
                    [caps.tts_binary, "-v", "ko", "--stdout", "--", clean],
                    capture_output=True,
                    timeout=10.0,
                    env=cpu_only_env(),
                    check=False,
                )
                return synth.stdout if (synth.returncode == 0 and synth.stdout) else None
        except (OSError, subprocess.SubprocessError):
            return None
        return None

    def transcribe_pcm(self, pcm_s16le: bytes) -> str | None:
        """Run optional CPU-only local ASR on 16 kHz mono s16le PCM."""
        if not pcm_s16le:
            return None
        if self._asr_hook is not None:
            out = self._asr_hook(pcm_s16le)
            return out or None
        return self.default_asr_hook(pcm_s16le) or None

    def speak(self, text: str, sim: bool = False) -> bool:
        """Speak short Korean guidance using CPU-only TTS + `pw-play`, interruptible via `barge_in()`."""
        clean = text.strip()
        if not clean:
            return False
        if sim:
            with self._lock:
                self._tts_playing = True
            return True
        if self._tts_hook is not None:
            wav_bytes = self._tts_hook(clean)
            if wav_bytes:
                return self._play_bytes(wav_bytes)
            return False
        caps = self.probe_capabilities()
        if not caps.tts_binary:
            return False
        base = os.path.basename(caps.tts_binary).lower()
        if base == "piper" and caps.pw_play:
            piper_model = os.environ.get("DAEHAN_PIPER_MODEL", "").strip()
            if not piper_model or not os.path.isfile(piper_model):
                return False
            try:
                synth = subprocess.run(
                    [caps.tts_binary, "--model", piper_model, "--output_file", "-"],
                    input=clean.encode("utf-8"),
                    capture_output=True,
                    timeout=10.0,
                    env=cpu_only_env(),
                    check=False,
                )
                if synth.returncode == 0 and synth.stdout:
                    return self._play_bytes(synth.stdout)
            except (OSError, subprocess.SubprocessError):
                return False
        elif base == "espeak-ng" and caps.pw_play:
            try:
                synth = subprocess.run(
                    [caps.tts_binary, "-v", "ko", "--stdout", "--", clean],
                    capture_output=True,
                    timeout=10.0,
                    env=cpu_only_env(),
                    check=False,
                )
                if synth.returncode == 0 and synth.stdout:
                    return self._play_bytes(synth.stdout)
            except (OSError, subprocess.SubprocessError):
                return False
        elif base == "spd-say":
            self._stop_active_play_proc()
            proc = subprocess.Popen(
                [caps.tts_binary, "-l", "ko", "--", clean],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=cpu_only_env(),
            )
            with self._lock:
                prev = self._active_play_proc
                self._active_play_proc = proc
                self._tts_playing = True
            if prev is not None and prev is not proc:
                self._terminate_proc(prev)
            try:
                proc.wait(timeout=15.0)
                return proc.returncode == 0
            except subprocess.TimeoutExpired:
                self._terminate_proc(proc)
                return False
            finally:
                with self._lock:
                    if self._active_play_proc is proc:
                        self._active_play_proc = None
                    self._tts_playing = False
                self._terminate_proc(proc)
        return False

    def _stop_active_play_proc(self) -> None:
        with self._lock:
            prev = self._active_play_proc
            self._active_play_proc = None
            self._tts_playing = False
        if prev is not None:
            self._terminate_proc(prev)

    def _play_bytes(self, audio_bytes: bytes) -> bool:
        caps = self.probe_capabilities()
        if not caps.pw_play:
            return False
        self._stop_active_play_proc()
        proc = subprocess.Popen(
            [caps.pw_play, "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=cpu_only_env(),
        )
        with self._lock:
            prev = self._active_play_proc
            self._active_play_proc = proc
            self._tts_playing = True
        if prev is not None and prev is not proc:
            self._terminate_proc(prev)
        try:
            proc.communicate(input=audio_bytes, timeout=15.0)
            return proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            self._terminate_proc(proc)
            return False
        finally:
            with self._lock:
                if self._active_play_proc is proc:
                    self._active_play_proc = None
                self._tts_playing = False
            self._terminate_proc(proc)
