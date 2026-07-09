from __future__ import annotations

from collections.abc import Iterable
import urllib.error
import urllib.request

from voice_llm.config import AppConfig


def missing_llm_model_files(config: AppConfig) -> list[str]:
    return [] if config.llm_gguf_model.is_file() else [config.llm_gguf_model.as_posix()]


def missing_llama_runtime_paths(config: AppConfig) -> list[str]:
    missing: list[str] = []
    if not config.llama_cli.is_file():
        missing.append(config.llama_cli.as_posix())
    llama_server = config.llama_cli.with_name("llama-server")
    if not llama_server.is_file():
        missing.append(llama_server.as_posix())
    if not config.llama_lib_dir.is_dir():
        missing.append(config.llama_lib_dir.as_posix())
    return missing


def missing_local_model_files(config: AppConfig) -> list[str]:
    required = [
        config.asr_model,
        config.asr_tokens,
        config.tts_model,
        config.tts_tokens,
        config.tts_lexicon,
        config.vad_model,
    ]
    return [str(path) for path in required if not path.is_file()]


def missing_packages(packages: Iterable[str]) -> list[str]:
    missing = []
    for package in packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    return missing


def is_llama_server_reachable(config: AppConfig, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"{config.llama_server_url.rstrip('/')}/health", timeout=timeout):
            return True
    except (OSError, urllib.error.URLError):
        return False


def print_llama_server_start_command(config: AppConfig) -> None:
    llama_server = config.llama_cli.with_name("llama-server")
    print("请先启动 llama-server，例如：")
    print(f"export LD_LIBRARY_PATH={config.llama_lib_dir.as_posix()}")
    print(f"{llama_server.as_posix()} \\")
    print(f"  --host 127.0.0.1 --port 9090 \\")
    print(f"  -m {config.llm_gguf_model.as_posix()} \\")
    print(f"  --threads {config.llama_threads} -c {config.llama_ctx_size} \\")
    print(f"  -n {config.llm_max_tokens} --temp {config.llm_temperature} --no-warmup")


def main() -> int:
    config = AppConfig()

    print("检查 Python 包导入...")
    packages = missing_packages(("sherpa_onnx", "sounddevice", "soundfile", "numpy"))
    if packages:
        print("缺少 Python 包：" + ", ".join(packages))
        print("请运行：python -m pip install -e .")
        return 1

    print("检查 llama.cpp 运行时...")
    runtime_missing = missing_llama_runtime_paths(config)
    if runtime_missing:
        print("缺少 llama.cpp 运行时路径：")
        for path in runtime_missing:
            print(f"- {path}")
        return 1

    llm_missing = missing_llm_model_files(config)
    if llm_missing:
        print("缺少 LLM GGUF 模型文件：")
        for path in llm_missing:
            print(f"- {path}")
        return 1

    print("检查 llama-server...")
    if not is_llama_server_reachable(config):
        print(f"无法连接 llama-server：{config.llama_server_url}")
        print_llama_server_start_command(config)
        return 1

    print("检查语音模型...")
    speech_missing = missing_local_model_files(config)
    if speech_missing:
        print("缺少本地语音模型文件：")
        for path in speech_missing:
            print(f"- {path}")
        return 1

    print("K1 MUSE Pi Pro 语音助手运行环境已就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
