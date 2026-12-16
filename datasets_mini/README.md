# ReaguMark mini dataset

These fixtures exercise the complete training, validation and evaluation paths. They are small
enough to ship in a regular Git clone or ZIP. The splits are disjoint. The examples demonstrate
the software and do not estimate real-world screen-camera robustness.

## Cover images

The eight files are unmodified samples from
[scikit-image 0.19.3](https://github.com/scikit-image/scikit-image/tree/v0.19.3/skimage/data).
The image names below link to the individual credits and reuse terms in the data documentation.

| Split | File | Source and terms |
| --- | --- | --- |
| Train | [astronaut.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) | NASA, public domain |
| Train | [brick.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.brick) | CC0Textures, CC0 |
| Train | [camera.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera) | Lav Varshney, CC0 |
| Train | [grass.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.grass) | DeviantArt texture, CC0 |
| Validation | [gravel.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.gravel) | CC0Textures, CC0 |
| Validation | [rocket.jpg](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket) | SpaceX, public domain |
| Test | [chelsea.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) | Stefan van der Walt, CC0 |
| Test | [coffee.png](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) | Rachel Michetti, CC0 |

## Noise inputs

- `style_stats.json` contains 16 pairs of luminance statistics from the first 16 sorted
  `*_moire.jpg` files in the [UHDM training split](https://github.com/CVMI-Lab/UHDM).
  Each row contains the mean and the square root of the population variance plus 1e-5,
  computed on Y = 0.299 R + 0.587 G + 0.114 B with RGB in [0, 1]. The layer samples one
  row per batch. No UHDM photographs are redistributed.
- `moire/` contains eight synthetic 384 × 384 RGB textures, generated from spatially varying
  waves. Each image gets its own texture, crop and blending weight. The full training
  configuration accepts an external texture library through `model.noise.moire_dir`.

The files are ready to use. To regenerate the textures or rebuild the statistics with a local
copy of UHDM, run the corresponding command from the repository root.

```bash
python datasets_mini/make_textures.py
python -m reagumark.prepare_styles path/to/UHDM/train datasets_mini/style_stats.json --pattern "*_moire.jpg" --limit 16
```
