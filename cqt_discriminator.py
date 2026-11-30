"""H1 starting point (UNTESTED here: torch/nnAudio were not installable in the
build sandbox). Validate shapes and training stability before trusting results.
pip install torch nnAudio"""
import torch, torch.nn as nn, torch.nn.functional as F
from nnAudio.features import CQT

class _Band(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(1,  ch, (3, 9), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
        ])
        self.out = nn.Conv2d(ch, 1, (3, 3), padding=(1, 1))
    def forward(self, x):
        feats = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1); feats.append(x)
        return self.out(x), feats

class SubBandCQTDiscriminator(nn.Module):
    def __init__(self, sr=24000, fmin=32.7, n_bins=96, bins_per_octave=12, hop=256, n_sub=3, ch=32):
        super().__init__()
        assert n_bins % n_sub == 0, "n_bins must divide evenly into sub-bands"
        self.cqt = CQT(sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins,
                       bins_per_octave=bins_per_octave, output_format="Magnitude", verbose=False)
        self.n_sub = n_sub
        self.bands = nn.ModuleList([_Band(ch) for _ in range(n_sub)])
    def forward(self, wav):                       # (B, T)
        x = torch.log1p(self.cqt(wav)).unsqueeze(1)   # (B,1,F,T)
        logits, feats = [], []
        for band, c in zip(self.bands, torch.chunk(x, self.n_sub, dim=2)):
            l, f = band(c); logits.append(l); feats.append(f)
        return logits, feats
