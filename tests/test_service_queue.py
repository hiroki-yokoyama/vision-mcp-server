from __future__ import annotations

import threading
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, patch

from vision_mcp.config import GeneratorConfig, ModelConfig
from vision_mcp.io_adapter import CropBox
from vision_mcp.service import InferenceParams, ModelArtifacts, VisionService


class DummyChatHandler:
    def __init__(self, clip_model_path: str, verbose: bool) -> None:
        self.clip_model_path = clip_model_path
        self.verbose = verbose


class DummyLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.lock = threading.Lock()
        self.calls: list[dict[str, object]] = []

    def create_chat_completion(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}


class VisionServiceTests(TestCase):
    def setUp(self) -> None:
        self.model_config = ModelConfig(
            repo_id="dummy/repo",
            model_file="model.gguf",
            mmproj_file="model.mmproj",
            chat_format="qwen2.5-vl",
            download_dir=Path("artifacts"),
        )
        self.generator_config = GeneratorConfig(max_tokens=32, temperature=0.2, top_p=0.95)

    @patch("vision_mcp.service.ensure_artifacts")
    @patch("vision_mcp.service.Llama", DummyLlama)
    def test_submit_processes_request(self, ensure_mock: MagicMock) -> None:
        ensure_mock.return_value = ModelArtifacts(Path("model.gguf"), Path("model.mmproj"))
        with patch(
            "vision_mcp.service._resolve_multimodal_handler",
            return_value=DummyChatHandler,
        ):
            service = VisionService(
                model_config=self.model_config,
                generator_config=self.generator_config,
                queue_maxsize=1,
            )
            params = InferenceParams(
                prompt="Hello",
                system_prompt="System",
                image_path=None,
                crop_box=None,
                max_tokens=16,
                temperature=0.2,
                top_p=0.9,
            )

            try:
                future = service.submit(params)
                result = future.result(timeout=2)
                self.assertEqual(result, "ok")
            finally:
                service.shutdown()

    @patch("vision_mcp.service.ensure_artifacts")
    @patch("vision_mcp.service.Llama", DummyLlama)
    def test_shutdown_consumes_pending_items(self, ensure_mock: MagicMock) -> None:
        ensure_mock.return_value = ModelArtifacts(Path("model.gguf"), Path("model.mmproj"))
        with patch(
            "vision_mcp.service._resolve_multimodal_handler",
            return_value=DummyChatHandler,
        ):
            service = VisionService(
                model_config=self.model_config,
                generator_config=self.generator_config,
                queue_maxsize=1,
            )

            try:
                future = service.submit(
                    InferenceParams(
                        prompt="Test",
                        system_prompt="System",
                        image_path=None,
                        crop_box=CropBox(0, 0, 1, 1),
                    )
                )
                future.result(timeout=2)
            finally:
                service.shutdown()

            self.assertTrue(future.done())