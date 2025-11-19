from __future__ import annotations

"""Entry point for the Vision MCP server."""

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Optional

from mcp.server import FastMCP

from .config import load_config
from .io_adapter import CropBox, parse_crop
from .service import InferenceParams, VisionService

_DEFAULT_SYSTEM_PROMPT = "You are a helpful vision-language assistant."


async def _run_tool(
    service: VisionService,
    *,
    prompt: str,
    system_prompt: Optional[str],
    image_path: Optional[str],
    crop: Optional[list[float]],
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
) -> str:
    crop_box: CropBox | None = parse_crop(crop) if crop else None
    path_obj = Path(image_path) if image_path else None
    params = InferenceParams(
        prompt=prompt,
        system_prompt=system_prompt or _DEFAULT_SYSTEM_PROMPT,
        image_path=path_obj,
        crop_box=crop_box,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    future = service.submit(params)
    loop = asyncio.get_running_loop()
    return await asyncio.wrap_future(future)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vision MCP server")
    parser.add_argument("--config", type=Path, default=Path("config/server.toml"))
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="streamable-http")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    args = parser.parse_args(argv)

    config = load_config(args.config)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    logging.getLogger("mcp.server").setLevel(logging.DEBUG if args.verbose else logging.INFO)

    service = VisionService(
        model_config=config.model,
        generator_config=config.generator,
        queue_maxsize=config.queue_maxsize,
    )

    server = FastMCP(
        name="vision-mcp-server",
        host="127.0.0.1",
        port=config.port,
        debug=args.verbose,
    )

    @server.tool(
        name="analyze_image",
        title="Analyze Vision Prompt",
        description="Describe or answer questions about supplied visuals using the multimodal llama.cpp backend.",
    )
    async def analyze_image(
        prompt: str,
        image_path: Optional[str] = None,
        crop: Optional[list[float]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        return await _run_tool(
            service,
            prompt=prompt,
            system_prompt=system_prompt,
            image_path=image_path,
            crop=crop,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    try:
        server.run(transport=args.transport)
    finally:
        service.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
