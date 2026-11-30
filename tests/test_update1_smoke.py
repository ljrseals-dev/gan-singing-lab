"""CPU smoke tests for the baseline trainer and experimental F0 helper."""
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from baseline import Generator, Discriminator, WaveDataset
from losses import F0ContourDiscriminator, soft_f0_contour


def test_baseline_shapes_and_small_dataset_batch():
    generator = Generator(z_dim=16, channels=8, segment_samples=512)
    discriminator = Discriminator(channels=4)
    fake = generator(torch.randn(2, 16))
    assert fake.shape == (2, 1, 512)
    assert torch.isfinite(fake).all()
    assert discriminator(fake).shape == (2,)

    with tempfile.TemporaryDirectory() as td:
        wav = np.zeros(320, dtype=np.float32)
        sf.write(Path(td) / "short.wav", wav, 16000)
        dataset = WaveDataset(td, sr=16000, seconds=0.02)
        loader = torch.utils.data.DataLoader(dataset, batch_size=8, drop_last=False)
        batch = next(iter(loader))
        assert batch.shape == (1, 1, 320)


def test_soft_f0_contour_gradient_and_discriminator():
    logits = torch.randn(2, 64, 360, requires_grad=True)
    posterior = torch.softmax(logits, dim=-1)
    cents, voiced = soft_f0_contour(posterior)
    assert cents.shape == voiced.shape == (2, 64)
    assert torch.isfinite(cents).all() and torch.isfinite(voiced).all()
    assert (voiced >= 0).all() and (voiced <= 1).all()
    d = F0ContourDiscriminator(ch=8)
    output = d(cents, voiced)
    loss = output[0].mean()
    loss.backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0


if __name__ == "__main__":
    test_baseline_shapes_and_small_dataset_batch()
    test_soft_f0_contour_gradient_and_discriminator()
    print("update/1 smoke tests passed")
