from __future__ import annotations

from pathlib import Path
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
