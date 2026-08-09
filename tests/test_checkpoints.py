import unittest
from pathlib import Path

from reagumark.checkpoint import load_weights
from reagumark.models import Discriminator, EncoderDecoder


ROOT = Path(__file__).resolve().parents[1]


class ReleasedCheckpointTests(unittest.TestCase):
    def test_encoder_decoder_checkpoint_is_strictly_compatible(self):
        model = EncoderDecoder(image_height=128, image_width=128, message_length=30)
        load_weights(model, ROOT / "pretrained" / "EC.pth", strict=True)

    def test_discriminator_checkpoint_is_strictly_compatible(self):
        model = Discriminator()
        load_weights(model, ROOT / "pretrained" / "D.pth", strict=True)


if __name__ == "__main__":
    unittest.main()
