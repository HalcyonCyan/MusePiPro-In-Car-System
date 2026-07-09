from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

from voice_llm.config import AppConfig
from voice_llm.llm import LlamaServerClient


PROMPTS = [
    "打开空调，温度调到二十四度。",
    "我现在准备停车休息，帮我切换驻车模式。",
    "车外有人靠近时你会怎么提醒我？",
]


class BenchClient(Protocol):
    def chat(self, prompt: str) -> str:
        pass

    def stream_chat(self, prompt: str) -> Iterator[str]:
        pass


@dataclass(frozen=True)
class BenchmarkResult:
    backend: str
    model: str
    prompt: str
    reply: str
    first_token_seconds: float
    total_seconds: float
    tokens_per_second: float
    reply_chars: int


def benchmark_client(
    backend: str,
    model: str,
    client: BenchClient,
    prompt: str,
    clock=time.perf_counter,
) -> BenchmarkResult:
    started_at = clock()
    chunks: list[str] = []
    first_token_seconds: float | None = None
    stream_chat = getattr(client, "stream_chat", None)
    if callable(stream_chat):
        for chunk in stream_chat(prompt):
            if chunk and first_token_seconds is None:
                first_token_seconds = max(clock() - started_at, 0.0)
            chunks.append(chunk)
        reply = "".join(chunks).strip()
    else:
        reply = client.chat(prompt)

    total_seconds = max(clock() - started_at, 1e-9)
    if first_token_seconds is None:
        first_token_seconds = total_seconds
    reply_chars = len(reply)
    approx_tokens = max(reply_chars / 1.5, 1.0)
    return BenchmarkResult(
        backend=backend,
        model=model,
        prompt=prompt,
        reply=reply,
        first_token_seconds=first_token_seconds,
        total_seconds=total_seconds,
        tokens_per_second=approx_tokens / total_seconds,
        reply_chars=reply_chars,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare voice assistant LLM backend latency.")
    parser.add_argument("--llama-server-url", default=AppConfig.llama_server_url)
    parser.add_argument("--llm-gguf-model", type=Path, default=AppConfig.llm_gguf_model)
    parser.add_argument("--llm-max-tokens", type=int, default=AppConfig.llm_max_tokens)
    parser.add_argument("--llm-temperature", type=float, default=AppConfig.llm_temperature)
    args = parser.parse_args()

    clients: list[tuple[str, str, BenchClient]] = [
        (
            "llama-server",
            args.llm_gguf_model.name,
            LlamaServerClient(
                base_url=args.llama_server_url,
                max_tokens=args.llm_max_tokens,
                temperature=args.llm_temperature,
            ),
        ),
    ]

    print("backend\tmodel\tfirst_token_s\ttotal_s\ttokens/s\tchars\tprompt")
    for backend, model, client in clients:
        for prompt in PROMPTS:
            try:
                result = benchmark_client(backend, model, client, prompt)
            except Exception as exc:
                print(f"{backend}\t{model}\tERROR\tERROR\tERROR\t0\t{prompt} ({exc})")
                continue
            print(
                f"{result.backend}\t{result.model}\t"
                f"{result.first_token_seconds:.3f}\t"
                f"{result.total_seconds:.3f}\t{result.tokens_per_second:.2f}\t"
                f"{result.reply_chars}\t{result.prompt}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
