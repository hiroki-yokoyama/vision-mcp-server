from __future__ import annotations

"""Configuration loader for the vision MCP server."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - fallback for <3.11
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass(frozen=True)
class ModelConfig:
    repo_id: str
    model_file: str
    mmproj_file: str
    chat_format: str
    download_dir: Path


@dataclass(frozen=True)
class GeneratorConfig:
    max_tokens: int
    temperature: float
    top_p: float


@dataclass(frozen=True)
class ServerConfig:
    port: int
    queue_maxsize: int
    model: ModelConfig
    generator: GeneratorConfig


def load_config(path: Path) -> ServerConfig:
    data = _read_toml(path)

    server_section = data.get("server") or {}
    model_section = data.get("model") or {}
    generator_section = data.get("generator") or {}

    download_dir = Path(model_section.get("download_dir", "artifacts")).expanduser()

    model = ModelConfig(
        repo_id=model_section.get("repo_id", ""),
        model_file=model_section.get("model_file", ""),
        mmproj_file=model_section.get("mmproj_file", ""),
        chat_format=model_section.get("chat_format", ""),
        download_dir=download_dir,
    )

    generator = GeneratorConfig(
        max_tokens=int(generator_section.get("max_tokens", 256)),
        temperature=float(generator_section.get("temperature", 0.1)),
        top_p=float(generator_section.get("top_p", 0.95)),
    )

    config = ServerConfig(
        port=int(server_section.get("port", 8745)),
        queue_maxsize=int(server_section.get("queue_maxsize", 4)),
        model=model,
        generator=generator,
    )
    return config


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("rb") as fp:
        return tomllib.load(fp)
