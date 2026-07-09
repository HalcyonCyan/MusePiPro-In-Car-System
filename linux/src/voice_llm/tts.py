from __future__ import annotations

from pathlib import Path
import re

from voice_llm.config import AppConfig


class ChineseTts:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._require_file(config.tts_model, "TTS 模型文件不存在")
        self._require_file(config.tts_tokens, "TTS tokens 文件不存在")
        self._require_file(config.tts_lexicon, "TTS lexicon 文件不存在")

        import sherpa_onnx

        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(config.tts_model),
            lexicon=str(config.tts_lexicon),
            tokens=str(config.tts_tokens),
            data_dir="" if config.tts_data_dir is None else str(config.tts_data_dir),
        )
        model = sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=2, debug=False)
        tts_config = sherpa_onnx.OfflineTtsConfig(model=model)
        self.tts = sherpa_onnx.OfflineTts(tts_config)

    def synthesize_to_file(self, text: str, wav_path: Path) -> Path:
        text = normalize_tts_text(text)
        if not text:
            raise ValueError("TTS 文本不能为空")

        import soundfile as sf

        wav_path.parent.mkdir(parents=True, exist_ok=True)
        audio = self.tts.generate(text, sid=self.config.tts_speaker, speed=1.0)
        sf.write(str(wav_path), audio.samples, audio.sample_rate)
        return wav_path

    @staticmethod
    def _require_file(path: Path, message: str) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"{message}：{path}")


def normalize_tts_text(text: str) -> str:
    text = text.strip()
    for marker in ("\n用户：", "\n用户:", "\n助手：", "\n助手:", "<|im_end|>", "<|endoftext|>"):
        if marker in text:
            text = text.split(marker, 1)[0]

    text = re.sub(r"\bIMU\b", "惯性传感器", text, flags=re.IGNORECASE)
    text = re.sub(r"\bGPS\b", "定位", text, flags=re.IGNORECASE)
    text = text.replace("℃", "摄氏度").replace("°C", "摄氏度").replace("°c", "摄氏度")
    text = re.sub(r"-?\d+(?:\.\d+)?", lambda match: _number_to_chinese(match.group(0)), text)

    translation = str.maketrans(
        {
            "（": " ",
            "）": " ",
            "(": " ",
            ")": " ",
            "：": " ",
            ":": " ",
            "；": " ",
            ";": " ",
            "，": " ",
            ",": " ",
            "。": " ",
            "？": " ",
            "?": " ",
            "！": " ",
            "!": " ",
            "、": " ",
        }
    )
    text = text.translate(translation)
    return re.sub(r"\s+", " ", text).strip()


def _number_to_chinese(text: str) -> str:
    if text.startswith("-"):
        return "负" + _number_to_chinese(text[1:])

    if "." in text:
        integer, decimal = text.split(".", 1)
        decimal_text = "".join(_DIGITS[int(char)] for char in decimal)
        return f"{_integer_to_chinese(int(integer or '0'))}点{decimal_text}"

    return _integer_to_chinese(int(text))


def _integer_to_chinese(value: int) -> str:
    if value == 0:
        return "零"
    if value < 0:
        return "负" + _integer_to_chinese(-value)
    if value < 10:
        return _DIGITS[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        prefix = "" if tens == 1 else _DIGITS[tens]
        suffix = "" if ones == 0 else _DIGITS[ones]
        return f"{prefix}十{suffix}"
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        if rest == 0:
            return f"{_DIGITS[hundreds]}百"
        connector = "" if rest >= 10 else "零"
        return f"{_DIGITS[hundreds]}百{connector}{_integer_to_chinese(rest)}"
    if value < 10000:
        thousands, rest = divmod(value, 1000)
        if rest == 0:
            return f"{_DIGITS[thousands]}千"
        connector = "" if rest >= 100 else "零"
        return f"{_DIGITS[thousands]}千{connector}{_integer_to_chinese(rest)}"

    ten_thousands, rest = divmod(value, 10000)
    if rest == 0:
        return f"{_integer_to_chinese(ten_thousands)}万"
    connector = "" if rest >= 1000 else "零"
    return f"{_integer_to_chinese(ten_thousands)}万{connector}{_integer_to_chinese(rest)}"


_DIGITS = "零一二三四五六七八九"
