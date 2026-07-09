import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import tests._path  # noqa: F401
from voice_llm.config import AppConfig
from voice_llm.llm import LlamaCliClient, LlmError, create_llm_client


class LlamaCliClientTests(unittest.TestCase):
    def test_chat_runs_llama_cli_with_board_defaults(self):
        completed = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=" 可以。\n",
            stderr="",
        )

        with patch("voice_llm.llm.subprocess.run", return_value=completed) as run:
            client = LlamaCliClient(
                executable=Path("/opt/llama/bin/llama-cli"),
                model=Path("/models/qwen.gguf"),
                lib_dir=Path("/opt/llama/lib"),
                threads=4,
                ctx_size=1024,
                max_tokens=64,
                temperature=0.1,
                system_prompt="系统提示",
                timeout=30,
            )

            reply = client.chat("打开空调")

        self.assertEqual(reply, "可以。")
        args = run.call_args.args[0]
        env = run.call_args.kwargs["env"]
        self.assertEqual(args[:2], ["/opt/llama/bin/llama-cli", "-m"])
        self.assertIn("/models/qwen.gguf", args)
        self.assertIn("--threads", args)
        self.assertIn("4", args)
        self.assertIn("-c", args)
        self.assertIn("1024", args)
        self.assertIn("-n", args)
        self.assertIn("64", args)
        self.assertIn("--temp", args)
        self.assertIn("0.1", args)
        self.assertIn("--no-display-prompt", args)
        self.assertIn("--simple-io", args)
        prompt = args[args.index("-p") + 1]
        self.assertIn("系统提示", prompt)
        self.assertIn("用户：打开空调", prompt)
        self.assertIn("助手：", prompt)
        self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/llama/lib")

    def test_chat_preserves_existing_ld_library_path(self):
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="好的", stderr="")

        with patch.dict("os.environ", {"LD_LIBRARY_PATH": "/usr/lib"}, clear=False):
            with patch("voice_llm.llm.subprocess.run", return_value=completed) as run:
                LlamaCliClient(lib_dir=Path("/opt/llama/lib")).chat("你好")

        self.assertEqual(run.call_args.kwargs["env"]["LD_LIBRARY_PATH"], "/opt/llama/lib:/usr/lib")

    def test_nonzero_exit_is_reported(self):
        completed = subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="bad model")

        with patch("voice_llm.llm.subprocess.run", return_value=completed):
            with self.assertRaisesRegex(LlmError, "llama-cli 执行失败"):
                LlamaCliClient().chat("你好")

    def test_empty_reply_is_reported(self):
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="   ", stderr="")

        with patch("voice_llm.llm.subprocess.run", return_value=completed):
            with self.assertRaisesRegex(LlmError, "空回复"):
                LlamaCliClient().chat("你好")

    def test_timeout_is_reported(self):
        with patch("voice_llm.llm.subprocess.run", side_effect=subprocess.TimeoutExpired("llama-cli", 1)):
            with self.assertRaisesRegex(LlmError, "超时"):
                LlamaCliClient(timeout=1).chat("你好")

    def test_factory_returns_llama_cli_client(self):
        client = create_llm_client(AppConfig(llama_threads=3))

        self.assertIsInstance(client, LlamaCliClient)
        self.assertEqual(client.threads, 3)


if __name__ == "__main__":
    unittest.main()
