from __future__ import annotations

import queue
import subprocess
import time
from pathlib import Path

import numpy as np

from voice_llm.config import AppConfig
from voice_llm.vad import create_vad_detector


ALSA_CARD_TO_SD_NAME = {
    "Device": "USB2.0 Device",
    "Device_1": "USB PnP Sound Device",
    "N40": "NewEye 40",
    "sndes8326": "snd-es8326",
}


def resolve_sounddevice_input_device(device):
    if device is None or isinstance(device, int):
        return device

    text = str(device).strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)

    for marker in ("CARD=", "card="):
        if marker in text:
            card = text.split(marker, 1)[1].split(",", 1)[0].split(":", 1)[0]
            text = ALSA_CARD_TO_SD_NAME.get(card, card)
            break

    try:
        import sounddevice as sd

        for index, info in enumerate(sd.query_devices()):
            if info.get("max_input_channels", 0) <= 0:
                continue
            name = str(info.get("name", ""))
            if text in name or name in text:
                return index
    except Exception:
        pass

    return str(device)


def record_until_enter(wav_path: Path, config: AppConfig) -> Path:
    import sounddevice as sd
    import soundfile as sf

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status) -> None:
        chunks.append(indata.copy())

    print("按回车开始录音。", flush=True)
    input()
    print("录音中，再按回车停止。", flush=True)
    with sd.InputStream(
        samplerate=config.record_sample_rate,
        channels=1,
        dtype="float32",
        device=resolve_sounddevice_input_device(config.audio_input_device),
        callback=callback,
    ):
        input()

    if not chunks:
        raise RuntimeError("没有录到音频，请检查麦克风输入设备。")

    audio = np.concatenate(chunks, axis=0)
    audio = resample_audio(audio, config.record_sample_rate, config.sample_rate)
    sf.write(str(wav_path), audio, config.sample_rate)
    return wav_path


def record_with_vad(wav_path: Path, config: AppConfig, wait_for_enter: bool = True) -> Path:
    import sounddevice as sd
    import soundfile as sf

    vad = create_vad_detector(config)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status) -> None:
        audio_queue.put(indata[:, 0].copy())

    if wait_for_enter:
        print("按回车开始监听，说完后会自动识别。", flush=True)
        input()
    print("监听中，请开始说话。", flush=True)

    started_at = time.monotonic()
    speech_started = False
    speech_started_at: float | None = None
    segment_samples: np.ndarray | None = None

    blocksize = max(1, int(512 * config.record_sample_rate / config.sample_rate))
    with sd.InputStream(
        samplerate=config.record_sample_rate,
        channels=1,
        dtype="float32",
        device=resolve_sounddevice_input_device(config.audio_input_device),
        blocksize=blocksize,
        callback=callback,
    ):
        while True:
            if not speech_started and time.monotonic() - started_at > config.vad_start_timeout:
                raise RuntimeError("未检测到语音，请重试。")

            try:
                chunk = audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            chunk = resample_audio(chunk, config.record_sample_rate, config.sample_rate)
            vad.accept_waveform(chunk)
            if vad.is_speech_detected() and not speech_started:
                speech_started_at = time.monotonic()
                speech_started = True

            if (
                speech_started_at is not None
                and time.monotonic() - speech_started_at > config.vad_max_speech_duration + 2.0
            ):
                vad.flush()

            while not vad.empty():
                segment = vad.front
                segment_samples = np.asarray(segment.samples, dtype=np.float32)
                vad.pop()
                break

            if segment_samples is not None:
                break

    if segment_samples is None or len(segment_samples) < int(config.sample_rate * config.vad_min_speech_duration):
        raise RuntimeError("检测到的语音太短，请重试。")

    sf.write(str(wav_path), segment_samples, config.sample_rate)
    return wav_path


def resample_audio(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if source_rate == target_rate:
        return samples
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("采样率必须为正数")
    if samples.size == 0:
        return samples

    target_length = max(1, int(round(samples.shape[0] * target_rate / source_rate)))
    source_positions = np.linspace(0.0, samples.shape[0] - 1, num=samples.shape[0])
    target_positions = np.linspace(0.0, samples.shape[0] - 1, num=target_length)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def play_wav(wav_path: Path, output_device: str | int | None = None) -> None:
    if not wav_path.is_file():
        raise FileNotFoundError(f"播放文件不存在：{wav_path}")

    if isinstance(output_device, str) and output_device.startswith(("hw:", "plughw:")):
        last_error = ""
        result = None
        for _ in range(10):
            result = subprocess.run(
                ["aplay", "-D", output_device, str(wav_path)],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return
            last_error = (result.stderr or result.stdout or "").strip()
            time.sleep(0.2)
        code = result.returncode if result is not None else -1
        raise RuntimeError(last_error or f"aplay failed with code {code}")

    if output_device is None:
        try:
            import winsound

            winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
            return
        except ImportError:
            pass

    import sounddevice as sd
    import soundfile as sf

    data, sample_rate = sf.read(str(wav_path), dtype="float32")
    sd.play(data, sample_rate, device=output_device)
    sd.wait()
