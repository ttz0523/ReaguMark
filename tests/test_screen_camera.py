import json
import random
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from reagumark.checkpoint import load_weights
from reagumark.config import load_json
from reagumark.models import EncoderDecoder
from reagumark.noise import NoisePipeline
from reagumark.screen_camera import style_moments

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "datasets_mini"


def mini_noise():
    options = load_json(ROOT / "configs/evaluate_mini.json")["noise"]
    for key in ("style_source", "moire_dir"):
        options[key] = ROOT / options[key]
    return options


class ScreenCameraTests(unittest.TestCase):
    def test_seeded_rectangular_batch_and_gradients(self):
        layer = NoisePipeline(mini_noise())
        image = torch.rand(2, 3, 43, 61, requires_grad=True)

        def apply_with_seed():
            random.seed(17)
            torch.manual_seed(17)
            return layer([image, torch.zeros_like(image)])

        output = apply_with_seed()
        self.assertEqual(image.shape, output.shape)
        self.assertFalse(torch.equal(image, output))
        torch.testing.assert_close(output, apply_with_seed(), rtol=0, atol=0)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertGreater(image.grad.abs().sum().item(), 0)

    def test_reference_image_matches_cached_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "reference.png"
            Image.new("RGB", (4, 7), (150, 100, 25)).save(source)
            mean, std = style_moments(source, torch.device("cpu"))
            cache = folder / "stats.json"
            cache.write_text(json.dumps([[mean.item(), std.item()]]), encoding="utf-8")
            image = torch.rand(2, 3, 65, 48)
            outputs = []
            for path in (folder, cache):
                options = mini_noise()
                options["style_source"] = path
                layer = NoisePipeline(options)
                random.seed(12)
                torch.manual_seed(12)
                outputs.append(layer(image))
            torch.testing.assert_close(*outputs, rtol=0, atol=0)

    def test_missing_assets_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            for key in ("style_source", "moire_dir"):
                with self.subTest(key=key):
                    options = mini_noise()
                    options[key] = temp
                    with self.assertRaisesRegex(ValueError, "No supported images"):
                        NoisePipeline(options)
            cache = Path(temp) / "empty.json"
            cache.write_text("[]", encoding="utf-8")
            options = mini_noise()
            options["style_source"] = cache
            with self.assertRaisesRegex(ValueError, "non-empty"):
                NoisePipeline(options)

    def test_checkpoint_and_decoder_gradient_reaches_encoder(self):
        model = EncoderDecoder(noise=mini_noise()).eval()
        load_weights(model, ROOT / "pretrained/EC.pth", strict=True)
        low = torch.rand(1, 3, 128, 128)
        high = torch.rand(1, 3, 96, 128)
        message = torch.randint(0, 2, (1, 30)).float()
        _, _, noised, decoded = model(low, high, message)
        self.assertEqual(noised.shape, high.shape)
        self.assertEqual(decoded.shape, message.shape)
        gradient = torch.autograd.grad(
            decoded.square().mean(), model.encoder.final_conv.parameters()
        )
        self.assertTrue(all(torch.isfinite(t).all() for t in gradient))
        self.assertGreater(sum(t.abs().sum().item() for t in gradient), 0)


if __name__ == "__main__":
    unittest.main()
