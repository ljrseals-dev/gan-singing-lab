"""Small experimental waveform GAN baseline. Not a singing-quality model.
Requires torch, numpy, and soundfile. Inputs are mono WAV files; samples are
resampled to configured SR only when librosa is installed.
"""
from pathlib import Path
import argparse
import random
import numpy as np
import soundfile as sf
import torch
from torch import nn


def load_audio(path, sample_rate, segment_samples):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError(f"non-finite samples in {path}")
    if sr != sample_rate:
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError("librosa required for resampling when source SR differs") from exc
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
    if len(audio) < segment_samples:
        audio = np.pad(audio, (0, segment_samples - len(audio)))
    start = random.randint(0, len(audio) - segment_samples)
    return audio[start:start + segment_samples]


class WaveDataset(torch.utils.data.Dataset):
    def __init__(self, root, sr=16000, seconds=1.0):
        self.files = sorted(Path(root).rglob("*.wav"))
        if not self.files:
            raise ValueError(f"No WAV files found under {root}")
        self.sr, self.length = sr, int(sr * seconds)
        if self.length < 1:
            raise ValueError("segment length must be at least one sample")
    def __len__(self):
        return len(self.files)
    def __getitem__(self, index):
        x = load_audio(self.files[index], self.sr, self.length)
        return torch.from_numpy(x.copy()).float().unsqueeze(0)


class Generator(nn.Module):
    def __init__(self, z_dim=128, channels=64, segment_samples=16000):
        super().__init__()
        self.length = segment_samples
        self.channels = channels
        self.fc = nn.Linear(z_dim, channels * 4 * 256)
        self.net = nn.Sequential(
            nn.Conv1d(channels * 4, channels * 2, 9, padding=4), nn.LeakyReLU(.2),
            nn.Conv1d(channels * 2, channels, 9, padding=4), nn.LeakyReLU(.2),
            nn.Conv1d(channels, 1, 7, padding=3), nn.Tanh(),
        )
    def forward(self, z):
        x = self.fc(z).view(z.shape[0], self.channels * 4, 256)
        x = nn.functional.interpolate(x, size=self.length, mode="linear", align_corners=False)
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, 15, 4, 7), nn.LeakyReLU(.2),
            nn.Conv1d(channels, channels * 2, 15, 4, 7), nn.LeakyReLU(.2),
            nn.Conv1d(channels * 2, channels * 4, 15, 4, 7), nn.LeakyReLU(.2),
            nn.Conv1d(channels * 4, channels * 8, 15, 4, 7), nn.LeakyReLU(.2),
            nn.Conv1d(channels * 8, 1, 3, 1, 1),
        )
    def forward(self, x):
        return self.net(x).mean(dim=(1, 2))


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = WaveDataset(args.data, args.sr, args.seconds)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                         drop_last=False, num_workers=0)
    g = Generator(segment_samples=int(args.sr * args.seconds)).to(device)
    d = Discriminator().to(device)
    opt_g = torch.optim.Adam(g.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=args.lr, betas=(0.5, 0.999))
    for epoch in range(args.epochs):
        for real in loader:
            real = real.to(device)
            z = torch.randn(real.size(0), args.z_dim, device=device)
            fake = g(z)
            opt_d.zero_grad(set_to_none=True)
            loss_d = torch.relu(1 - d(real)).mean() + torch.relu(1 + d(fake.detach())).mean()
            loss_d.backward(); opt_d.step()
            opt_g.zero_grad(set_to_none=True)
            loss_g = -d(g(z)).mean()
            loss_g.backward(); opt_g.step()
        print(f"epoch={epoch + 1}/{args.epochs} loss_d={loss_d.item():.4f} loss_g={loss_g.item():.4f}")
        if (epoch + 1) % args.checkpoint_every == 0:
            Path(args.output).mkdir(parents=True, exist_ok=True)
            torch.save({"epoch": epoch + 1, "generator": g.state_dict(),
                        "discriminator": d.state_dict(), "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(), "seed": args.seed,
                        "sr": args.sr, "segment_samples": int(args.sr * args.seconds)},
                       Path(args.output) / f"checkpoint-{epoch + 1}.pt")
    return g


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder of licensed/consented WAV files")
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if (args.sr <= 0 or args.seconds <= 0 or args.epochs <= 0 or args.batch_size < 1
            or args.checkpoint_every < 1 or args.z_dim < 1):
        parser.error("sr/seconds/epochs/z-dim/checkpoint-every must be positive and batch-size >= 1")
    train(args)


if __name__ == "__main__":
    main()
