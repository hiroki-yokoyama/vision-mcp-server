from __future__ import annotations

"""Entry point for the Vision MCP server."""

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Annotated, Optional

from mcp.server import FastMCP
from pydantic import Field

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
    max_image_size: Optional[int],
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
        max_image_size=max_image_size,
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
        description="Describe or answer questions about visuals; supports optional cropping and resized uploads before inference.",
    )
    async def analyze_image(
        prompt: Annotated[str, Field(description="User question or instruction for the image analysis.")],
        image_path: Annotated[
            Optional[str],
            Field(description="Filesystem path to the image to analyze. Leave empty to run text-only prompts."),
        ] = None,
        crop: Annotated[
            Optional[list[float]],
            Field(description="Optional crop as [left, top, right, bottom] in normalized 0-1 coordinates."),
        ] = None,
        system_prompt: Annotated[
            Optional[str],
            Field(description="Override the default vision system prompt when needed."),
        ] = None,
        max_tokens: Annotated[
            Optional[int],
            Field(description="Maximum number of new tokens to generate. Uses config default when omitted."),
        ] = None,
        temperature: Annotated[
            Optional[float],
            Field(description="Sampling temperature for creativity control. Falls back to config default."),
        ] = None,
        top_p: Annotated[
            Optional[float],
            Field(description="Top-p nucleus sampling cutoff. Falls back to config default."),
        ] = None,
        max_image_size: Annotated[
            Optional[int],
            Field(description="Resize the cropped image so neither width nor height exceeds this many pixels."),
        ] = None,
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
            max_image_size=max_image_size,
        )

    try:
        server.run(transport=args.transport)
    finally:
        service.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
