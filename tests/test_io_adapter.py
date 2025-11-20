from __future__ import annotations

from pathlib import Path
import base64
import io
from PIL import Image
from unittest import TestCase

from vision_mcp.io_adapter import CropBox, build_user_content, parse_crop


class ParseCropTests(TestCase):
    def test_parse_crop_valid(self) -> None:
        crop = parse_crop([0.0, 0.1, 0.9, 1.0])
        assert crop is not None
        self.assertIsInstance(crop, CropBox)
        self.assertAlmostEqual(crop.left, 0.0)
        self.assertAlmostEqual(crop.bottom, 1.0)

    def test_parse_crop_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            parse_crop([-0.1, 0.0, 1.0, 1.0])

    def test_parse_crop_invalid_order(self) -> None:
        with self.assertRaises(ValueError):
            parse_crop([0.6, 0.2, 0.4, 0.8])


class BuildUserContentTests(TestCase):
    def test_text_only_prompt(self) -> None:
        result = build_user_content("hello", None, None)
        self.assertEqual(result, "hello")

    def test_missing_image(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_user_content("test", Path("missing.png"), None)

    def test_image_resized_when_exceeding_max(self) -> None:
        tmp_dir = Path(self._get_tmp_dir())
        image_path = tmp_dir / "input.png"

        image = Image.new("RGB", (800, 600), color="red")
        image.save(image_path)

        content = build_user_content(
            "describe",
            image_path,
            None,
            max_image_size=400,
        )

        self.assertIsInstance(content, list)
        image_block = next(item for item in content if item["type"] == "image_url")
        data_url = image_block["image_url"]["url"]
        _, encoded = data_url.split(",", 1)
        data = base64.b64decode(encoded)
        with Image.open(io.BytesIO(data)) as processed:
            self.assertLessEqual(max(processed.size), 400)

    def _get_tmp_dir(self) -> str:
        from tempfile import mkdtemp

        return mkdtemp()
