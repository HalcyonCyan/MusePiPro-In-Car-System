from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Protocol

from voice_llm.config import AppConfig


class ChatClient(Protocol):
    def chat(self, text: str) -> str:
        pass

    def stream_chat(self, text: str) -> Iterator[str]:
        pass


class LlmError(RuntimeError):
    pass


@dataclass
class LlamaServerClient:
    base_url: str = AppConfig.llama_server_url
    system_prompt: str = AppConfig.system_prompt
    max_tokens: int = AppConfig.llm_max_tokens
    temperature: float = AppConfig.llm_temperature
    timeout: int = 120

    def chat(self, text: str) -> str:
        return self.chat_with_options(text)

    def chat_with_options(
        self,
        text: str,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> str:
        payload = {
            "stream": False,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self.system_prompt if system_prompt is None else system_prompt},
                {"role": "user", "content": text.strip()},
            ],
        }
        data = self._post_json("/v1/chat/completions", payload)
        choices = data.get("choices", [])
        reply = choices[0].get("message", {}).get("content", "") if choices else ""
        reply = clean_llm_reply(reply)
        if not reply:
            raise LlmError("llama-server 返回空回复")
        return reply

    def stream_chat(self, text: str) -> Iterator[str]:
        yield self.chat(text)

    def _post_json(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LlmError(f"llama-server 返回错误 {exc.code}：{detail}") from exc
        except urllib.error.URLError as exc:
            raise LlmError(f"无法连接 llama-server：{exc.reason}") from exc
        except TimeoutError as exc:
            raise LlmError(f"llama-server 调用超时：{exc}") from exc

        try:
            return json.loads(raw)
        except ValueError as exc:
            raise LlmError("llama-server 返回了无法解析的 JSON") from exc


def create_llm_client(config: AppConfig) -> ChatClient:
    return LlamaServerClient(
        base_url=config.llama_server_url,
        max_tokens=config.llm_max_tokens,
        temperature=config.llm_temperature,
        system_prompt=config.system_prompt,
    )


def clean_llm_reply(text: str) -> str:
    reply = text.strip()
    for marker in ("\n用户：", "\n用户:", "\n助手：", "\n助手:", "<|im_end|>", "<|endoftext|>"):
        if marker in reply:
            reply = reply.split(marker, 1)[0]
    return reply.strip()
