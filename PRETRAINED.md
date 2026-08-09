# Released checkpoints

Only the model parameters from the selected ReaguMark run are included. Generated images,
cross-device photographs, logs, metrics, and the private distortion implementation are excluded.

| File | Purpose | Size | SHA-256 |
| --- | --- | ---: | --- |
| `pretrained/EC.pth` | Encoder, LIIF module, and decoder | 8,133,187 bytes | `fb24c212ac8186049e987e13385bc47dd2b7e1bd4202e7348713f28fa25eba81` |
| `pretrained/D.pth` | Training discriminator | 463,307 bytes | `dbb4f7edfad3f26ffa0d377b453cbadf78a2e5f1e867781dbfd9a846004294e2` |

The released encoder-decoder checkpoint uses a 128 × 128 base resolution and a 30-bit message.
Evaluation may use arbitrary output resolutions through chunked LIIF queries. `EC.pth` is sufficient
for inference; `D.pth` is provided for training continuation.

The checkpoint files contain plain PyTorch state dictionaries and are loaded with
`weights_only=True` on supported PyTorch versions.
