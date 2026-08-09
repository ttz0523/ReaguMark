import unittest

import torch

from reagumark.noise import Identity, NoisePipeline


class IdentityNoiseTests(unittest.TestCase):
    def test_identity_returns_encoded_image(self):
        encoded = torch.rand(2, 3, 16, 16)
        cover = torch.rand_like(encoded)
        output = Identity()([encoded, cover])
        self.assertIs(output, encoded)

    def test_pipeline_rejects_unreleased_noise(self):
        with self.assertRaises(ValueError):
            NoisePipeline("jpeg")


if __name__ == "__main__":
    unittest.main()
