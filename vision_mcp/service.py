from __future__ import annotations

"""Core inference service for the vision MCP server."""

from dataclasses import dataclass
from pathlib import Path
import os
import queue
import threading
from concurrent.futures import Future
from typing import Any, Optional, Tuple, Union, cast

from llama_cpp import Llama

from .artifacts import ModelArtifacts, ensure_artifacts
from .config import GeneratorConfig, ModelConfig
from .io_adapter import CropBox, build_user_content, flatten_multimodal_response


@dataclass
class InferenceParams:
    prompt: str
    system_prompt: str
    image_path: Path | None
    crop_box: CropBox | None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_image_size: Optional[int] = None


class VisionService:
    """Serialises inference requests through an internal worker queue."""

    def __init__(
        self,
        *,
        model_config: ModelConfig,
        generator_config: GeneratorConfig,
        queue_maxsize: int,
    ) -> None:
        self._model_config = model_config
        self._generator_config = generator_config
        self._queue: queue.Queue[_QueueItem] = queue.Queue(maxsize=queue_maxsize)
        self._stop_event = threading.Event()
        self._artifacts = self._ensure_artifacts()
        self._llm: Llama | None = self._build_llama(self._artifacts)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def submit(self, params: InferenceParams) -> Future[str]:
        future: Future[str] = Future()
        self._queue.put((params, future))
        return future

    def shutdown(self) -> None:
        self._stop_event.set()
        sentinel_future: Future[str] = Future()
        try:
            self._queue.put_nowait((_STOP_REQUEST, sentinel_future))
        except queue.Full:  # pragma: no cover - shutdown under load
            # Fall back to blocking put if queue is saturated
            self._queue.put((_STOP_REQUEST, sentinel_future))
        self._worker.join(timeout=5)
        self._llm = None  # type: ignore[assignment]

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                params, future = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if isinstance(params, _StopRequest):
                if not future.done():
                    future.set_result("")
                self._queue.task_done()
                break

            inference_params = cast(InferenceParams, params)

            if future.cancelled():
                self._queue.task_done()
                continue

            try:
                result = self._run_inference(inference_params)
            except Exception as exc:  # pragma: no cover - passthrough for caller
                future.set_exception(exc)
            else:
                future.set_result(result)
            finally:
                self._queue.task_done()

    def _run_inference(self, params: InferenceParams) -> str:
        llm = self._llm
        if llm is None:
            raise RuntimeError("Service has been shut down")

        user_content = build_user_content(
            params.prompt,
            params.image_path,
            params.crop_box,
            params.max_image_size,
        )

        messages = [
            {"role": "system", "content": params.system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = llm.create_chat_completion(
            messages=messages,  # type: ignore[arg-type]
            temperature=params.temperature or self._generator_config.temperature,
            top_p=params.top_p or self._generator_config.top_p,
            max_tokens=params.max_tokens or self._generator_config.max_tokens,
        )

        response_dict = cast(dict[str, Any], response)
        message = response_dict["choices"][0]["message"]["content"]
        if isinstance(message, list):
            return flatten_multimodal_response(message)
        if message is None:
            return ""
        return str(message)

    def _ensure_artifacts(self) -> ModelArtifacts:
        artifacts = ensure_artifacts(
            repo_id=self._model_config.repo_id,
            model_file=self._model_config.model_file,
            mmproj_file=self._model_config.mmproj_file,
            download_dir=self._model_config.download_dir,
        )
        return artifacts

    def _build_llama(self, artifacts: ModelArtifacts) -> Llama:
        llama_kwargs: dict[str, Any] = {
            "model_path": str(artifacts.model_path),
            "n_ctx": 4096,
            "n_threads": os.cpu_count() or 1,
            "verbose": False,
        }

        chat_format = self._model_config.chat_format
        if chat_format and chat_format in _MULTIMODAL_HANDLER_NAMES:
            handler_cls = _resolve_multimodal_handler(chat_format)
            if artifacts.mmproj_path is None:
                raise ValueError(f"{chat_format} requires an MM projection file but none was found")
            llama_kwargs["chat_handler"] = handler_cls(
                clip_model_path=str(artifacts.mmproj_path),
                verbose=False,
            )
        else:
            if artifacts.mmproj_path is not None:
                llama_kwargs["mmproj_path"] = str(artifacts.mmproj_path)
            if chat_format:
                llama_kwargs["chat_format"] = chat_format

        return Llama(**llama_kwargs)


class _StopRequest:
    pass


_STOP_REQUEST = _StopRequest()


_QueueItem = Tuple[Union[InferenceParams, _StopRequest], Future[str]]


_MULTIMODAL_HANDLER_NAMES: dict[str, str] = {
    "qwen2.5-vl": "Qwen25VLChatHandler",
    "llama-3-vision-alpha": "Llama3VisionAlphaChatHandler",
    "moondream": "MoondreamChatHandler",
    "moondream2": "MoondreamChatHandler",
    "moondream-2": "MoondreamChatHandler",
    "llava-1-5": "Llava15ChatHandler",
    "nano-llava": "NanoLlavaChatHandler",
}


def _resolve_multimodal_handler(chat_format: str) -> type[Any]:
    try:
        handler_name = _MULTIMODAL_HANDLER_NAMES[chat_format]
    except KeyError as exc:  # pragma: no cover - defensive guard
        raise ValueError(f"Unsupported multimodal chat format: {chat_format}") from exc

    module = __import__("llama_cpp.llama_chat_format", fromlist=[handler_name])
    handler = getattr(module, handler_name, None)
    if handler is None:  # pragma: no cover - depends on package version
        raise ImportError(
            f"{chat_format} chat handler is not available in this llama-cpp-python build."
        )
    return handler
